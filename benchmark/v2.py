import asyncio
import json
import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm.asyncio import tqdm as atqdm

from benchmark.base import BenchmarkBase, format_judge_usage_stats
from benchmark.cycle_detection import GENERATION_CYCLE_ERROR, detect_bpe_cycles
from benchmark.judge_v2 import V2Judge, build_empty_mistakes_count
from benchmark.judges import JudgeProfile, resolve_judge_profile
from benchmark.providers import load_test_provider
from benchmark.storage import (
    build_evaluation_id,
    build_generation_id,
    dataset_stem,
    normalize_variant_label,
    save_evaluation_file,
    save_generation_file,
)
from benchmark.transport import (
    GenerateRequest,
    Transport,
    create_transport,
    create_transport_from_config,
    parse_optional_float_env,
)
from benchmark.utils import count_tokens, load_dataset, remove_think_tags, split_into_numbered_sentences

logger = logging.getLogger(__name__)


V2_JUDGE_RESULT_FIELDS = {
    "mistakes",
    "mistakes_count",
    "raw_judge_response_text",
    "rendered_user_prompt",
    "judge_passes_meta",
    "judge_error",
}

DEFAULT_ADAPTIVE_RUN = "2-3"
DEFAULT_ADAPTIVE_REL_SE = 0.05
DEFAULT_ADAPTIVE_ABS_SE = 0.15


def parse_adaptive_run(spec: Optional[str]) -> Optional[Tuple[int, int]]:
    """Парсит спецификацию --adaptive-run FROM-TO (или off/none/0 -> None)."""
    if spec is None:
        return None
    cleaned = spec.strip().lower()
    if not cleaned or cleaned in ("off", "none", "false", "0"):
        return None
    parts = [p.strip() for p in cleaned.split("-")]
    if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
        raise ValueError(
            f"Некорректный формат --adaptive-run='{spec}'. Ожидается FROM-TO (например: 2-3 или 2-10) или off"
        )
    from_runs, to_runs = int(parts[0]), int(parts[1])
    if from_runs < 1 or to_runs < 1:
        raise ValueError("--adaptive-run: FROM и TO должны быть положительными целыми числами")
    if to_runs < from_runs:
        raise ValueError(f"--adaptive-run='{spec}': TO ({to_runs}) не может быть меньше FROM ({from_runs})")
    if to_runs > from_runs and from_runs < 2:
        raise ValueError(
            f"--adaptive-run='{spec}': FROM должен быть не меньше 2 (для расчёта SE нужно минимум 2 прогона)"
        )
    return (from_runs, to_runs)


def extract_weighted_per_1k(summary: Dict[str, Any]) -> Optional[float]:
    """Возвращает Взвеш./1K (2*L3 + L2 + 0.5*L1 на 1000 токенов) из summary прогона."""
    total_tokens = summary.get("total_tokens")
    if isinstance(total_tokens, (int, float)) and total_tokens > 0:
        l3 = summary.get("total_critical_mistakes")
        l2 = summary.get("total_mistakes")
        l1 = summary.get("total_additional_mistakes")
        if all(isinstance(v, (int, float)) for v in (l3, l2, l1)):
            return (l3 * 2.0 + l2 + l1 * 0.5) / total_tokens * 1000.0
    if isinstance(summary.get("weighted_mistakes_per_1000_tokens"), (int, float)):
        return float(summary["weighted_mistakes_per_1000_tokens"])
    c = summary.get("critical_mistakes_per_1000_tokens")
    m = summary.get("mistakes_per_1000_tokens")
    a = summary.get("additional_mistakes_per_1000_tokens")
    if all(isinstance(v, (int, float)) for v in (c, m, a)):
        return float(c) * 2.0 + float(m) + float(a) * 0.5
    return None


def evaluate_adaptive_run(
    summaries: List[Dict[str, Any]],
    *,
    min_rel_se: float = DEFAULT_ADAPTIVE_REL_SE,
    min_abs_se: float = DEFAULT_ADAPTIVE_ABS_SE,
    min_runs: int = 2,
    max_runs: Optional[int] = None,
) -> Dict[str, Any]:
    """Решает, нужен ли следующий адаптивный прогон по разбросу Взвеш./1K среди выполненных прогонов (k >= 2)."""
    if min_rel_se < 0 or min_abs_se < 0:
        raise ValueError("Пороги адаптивных прогонов должны быть неотрицательными")
    if len(summaries) < max(2, min_runs):
        return {
            "should_run": False,
            "metric": "weighted_per_1k",
            "num_runs": len(summaries),
            "min_runs": min_runs,
            "max_runs": max_runs,
            "reason": "insufficient_runs",
            "min_rel_se": min_rel_se,
            "min_abs_se": min_abs_se,
        }
    if max_runs is not None and len(summaries) >= max_runs:
        return {
            "should_run": False,
            "metric": "weighted_per_1k",
            "num_runs": len(summaries),
            "min_runs": min_runs,
            "max_runs": max_runs,
            "reason": "max_runs_reached",
            "min_rel_se": min_rel_se,
            "min_abs_se": min_abs_se,
        }

    vals: List[float] = []
    for s in summaries:
        w = extract_weighted_per_1k(s)
        if w is None:
            return {
                "should_run": False,
                "metric": "weighted_per_1k",
                "num_runs": len(summaries),
                "min_runs": min_runs,
                "max_runs": max_runs,
                "reason": "insufficient_valid_data",
                "min_rel_se": min_rel_se,
                "min_abs_se": min_abs_se,
            }
        vals.append(w)

    n = len(vals)
    mean_val = sum(vals) / n
    sample_var = sum((v - mean_val) ** 2 for v in vals) / (n - 1)
    std_val = math.sqrt(sample_var)
    se_val = std_val / math.sqrt(n)
    rel_se = (se_val / mean_val) if mean_val > 0 else 0.0
    should_run = (rel_se >= min_rel_se) and (se_val >= min_abs_se)
    result: Dict[str, Any] = {
        "should_run": should_run,
        "metric": "weighted_per_1k",
        "num_runs": n,
        "min_runs": min_runs,
        "values": [round(v, 4) for v in vals],
        "mean": round(mean_val, 4),
        "std": round(std_val, 4),
        "se": round(se_val, 4),
        "rel_se": round(rel_se, 4),
        "min_rel_se": min_rel_se,
        "min_abs_se": min_abs_se,
        "reason": "spread_above_threshold" if should_run else "within_threshold",
    }
    if max_runs is not None:
        result["max_runs"] = max_runs
    return result


evaluate_adaptive_third_run = evaluate_adaptive_run


def patch_eval_files_total_runs(eval_files: List[Path], new_total_runs: int) -> None:
    """Обновляет config.total_runs в ранее сохранённых файлах серии после адаптивного прогона."""
    for path in eval_files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            cfg = data.get("config")
            if isinstance(cfg, dict):
                cfg["total_runs"] = new_total_runs
                path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            logger.warning("Не удалось обновить total_runs в %s: %s", path.as_posix(), e)


def resolve_v2_judge_options(
    judge_mode: Optional[str] = None,
    judge_temperature: Optional[float] = None,
    verifier_temperature: Optional[float] = None,
    judge_max_workers: Optional[int] = None,
    save_reasoning_dir: Optional[Path] = None,
    profile: Optional[JudgeProfile] = None,
) -> Dict[str, Any]:
    """Разрешает параметры V2Judge: явный CLI > профиль судьи > переменные окружения > дефолт."""
    resolved_mode = (
        judge_mode
        or (profile.judge_mode if profile else None)
        or os.getenv("JUDGE_MODE")
        or "single"
    ).strip().lower()

    if judge_temperature is not None:
        resolved_temp: Optional[float] = float(judge_temperature)
    elif profile is not None and profile.temperature is not None:
        resolved_temp = float(profile.temperature)
    else:
        resolved_temp = parse_optional_float_env("JUDGE_TEMPERATURE")

    if verifier_temperature is not None:
        resolved_verifier_temp: Optional[float] = float(verifier_temperature)
    elif profile is not None and profile.verifier_temperature is not None:
        resolved_verifier_temp = float(profile.verifier_temperature)
    else:
        resolved_verifier_temp = parse_optional_float_env("JUDGE_VERIFIER_TEMPERATURE")

    if judge_max_workers is not None:
        resolved_workers = int(judge_max_workers)
    elif profile is not None and profile.max_workers is not None:
        resolved_workers = int(profile.max_workers)
    else:
        resolved_workers = int(os.getenv("JUDGE_MODEL_MAX_WORKERS", "10"))

    if save_reasoning_dir is not None:
        resolved_reasoning_dir: Optional[Path] = Path(save_reasoning_dir)
    else:
        env_rdir = os.getenv("JUDGE_SAVE_REASONING_DIR")
        resolved_reasoning_dir = Path(env_rdir) if env_rdir else None

    return {
        "judge_mode": resolved_mode,
        "judge_temperature": resolved_temp,
        "verifier_temperature": resolved_verifier_temp,
        "judge_max_workers": resolved_workers,
        "save_reasoning_dir": resolved_reasoning_dir,
    }


def strip_v2_judge_fields(result: Dict[str, Any], fallback_dialog_id: int) -> Dict[str, Any]:
    """Возвращает результат генерации без старых полей оценки judge."""
    cleaned = {
        key: value
        for key, value in result.items()
        if key not in V2_JUDGE_RESULT_FIELDS
    }
    cleaned.setdefault("dialog_id", fallback_dialog_id)
    cleaned.setdefault("dialog", [])
    cleaned.setdefault("answer", None)
    cleaned.setdefault("tokens", 0)
    cleaned.setdefault("error", None)
    return cleaned


def order_answers_longest_first(answer_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Сортирует ответы от длинных к коротким (LPT) перед постановкой в очередь оценки.

    Уменьшает «хвост» ожидания в конце прогона, не давая самым длинным ответам стартовать
    в последней волне. Итоговый список результатов после оценки всё равно сортируется по dialog_id.
    """
    def _sort_key(item: Dict[str, Any]) -> tuple[int, int, int]:
        is_valid = 1 if (item.get("error") is None and item.get("answer") is not None) else 0
        tokens = int(item.get("tokens") or 0)
        if tokens <= 0 and isinstance(item.get("answer"), str):
            tokens = len(item["answer"])
        return (-is_valid, -tokens, int(item.get("dialog_id", 0)))

    return sorted(answer_results, key=_sort_key)


async def judge_v2_answer_result(
    v2_judge: V2Judge,
    debug_logs: int,
    answer_result: Dict[str, Any],
    semaphore: asyncio.Semaphore,
    trace_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Оценивает готовый ответ диалога через V2 judge."""
    if answer_result["error"] is not None or answer_result["answer"] is None:
        return {
            **answer_result,
            "mistakes": [],
            "mistakes_count": build_empty_mistakes_count(),
            "splitted_answer": "",
        }

    dialog_id = answer_result.get("dialog_id", 0)
    trace_label = f"{trace_prefix}__d{dialog_id:03d}" if trace_prefix else f"d{dialog_id:03d}"

    try:
        judge_result = await v2_judge.evaluate(
            answer_result["dialog"],
            answer_result["answer"],
            semaphore,
            trace_label=trace_label,
            splitted_answer=answer_result.get("splitted_answer"),
        )
        judge_result_dict = judge_result.to_dict()

        result = {
            **answer_result,
            "mistakes": judge_result_dict["mistakes"],
            "mistakes_count": judge_result_dict["mistakes_count"],
            "splitted_answer": judge_result_dict["splitted_answer"],
        }

        if "judge_passes_meta" in judge_result_dict:
            result["judge_passes_meta"] = judge_result_dict["judge_passes_meta"]

        if debug_logs >= 1:
            result["raw_judge_response_text"] = judge_result_dict["raw_judge_response_text"]

        if debug_logs >= 2:
            result["rendered_user_prompt"] = judge_result_dict["rendered_user_prompt"]

        return result
    except Exception as e:
        logger.error(f"Ошибка при оценке диалога v2 {answer_result['dialog_id']}: {e}", exc_info=True)
        return {
            **answer_result,
            "mistakes": [],
            "mistakes_count": build_empty_mistakes_count(),
            "splitted_answer": "",
            "judge_error": str(e),
        }


def calculate_v2_summary(results: List[Dict[str, Any]], dataset_len: int) -> Dict[str, Any]:
    """Вычисляет статистику по результатам V2."""
    valid_results = [
        r for r in results
        if r["error"] is None and r.get("judge_error") is None
    ]
    judge_failed_results = [
        r for r in results
        if r["error"] is None and r.get("judge_error") is not None
    ]
    cycle_results = [r for r in results if r.get("error") == GENERATION_CYCLE_ERROR]
    non_cycle_failed_results = [
        r for r in results if r["error"] is not None and r.get("error") != GENERATION_CYCLE_ERROR
    ]

    total_critical_mistakes = sum(r["mistakes_count"]["3"] for r in valid_results)
    total_mistakes = sum(r["mistakes_count"]["2"] for r in valid_results)
    total_additional_mistakes = sum(r["mistakes_count"]["1"] for r in valid_results)

    total_all_mistakes = total_critical_mistakes + total_mistakes + total_additional_mistakes
    total_tokens = sum(r["tokens"] for r in valid_results)

    critical_mistakes_per_1000 = (total_critical_mistakes / total_tokens * 1000) if total_tokens > 0 else 0
    mistakes_per_1000 = (total_mistakes / total_tokens * 1000) if total_tokens > 0 else 0
    additional_mistakes_per_1000 = (total_additional_mistakes / total_tokens * 1000) if total_tokens > 0 else 0
    all_mistakes_per_1000 = (total_all_mistakes / total_tokens * 1000) if total_tokens > 0 else 0
    weighted_mistakes_per_1000 = (
        (total_critical_mistakes * 2.0 + total_mistakes + total_additional_mistakes * 0.5) / total_tokens * 1000
        if total_tokens > 0
        else 0
    )

    return {
        "total_critical_mistakes": total_critical_mistakes,
        "total_mistakes": total_mistakes,
        "total_additional_mistakes": total_additional_mistakes,
        "total_all_mistakes": total_all_mistakes,
        "total_tokens": total_tokens,
        "critical_mistakes_per_1000_tokens": round(critical_mistakes_per_1000, 2),
        "mistakes_per_1000_tokens": round(mistakes_per_1000, 2),
        "additional_mistakes_per_1000_tokens": round(additional_mistakes_per_1000, 2),
        "all_mistakes_per_1000_tokens": round(all_mistakes_per_1000, 2),
        "weighted_mistakes_per_1000_tokens": round(weighted_mistakes_per_1000, 2),
        "total_dialogs": dataset_len,
        "successful_dialogs": len(valid_results),
        "failed_dialogs": dataset_len - len(valid_results),
        "judge_failed_dialogs": len(judge_failed_results),
        "generation_cycles_detected": len(cycle_results),
        "generation_failures_excluding_cycles": len(non_cycle_failed_results),
        "skipped_due_to_generation_cycle": len(cycle_results),
    }


def apply_v2_postprocessing(answer_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Применяет детектор циклов и предрасчёт splitted_answer к сгенерированным ответам."""
    for answer_result in answer_results:
        if answer_result.get("error") is not None or answer_result.get("answer") is None:
            answer_result["splitted_answer"] = None
            continue

        cycle_detection_result = detect_bpe_cycles(answer_result["answer"])
        answer_result["generation_metadata"] = {
            "cycle_detection": cycle_detection_result.to_dict()
        }

        if cycle_detection_result.is_generation_cycle:
            answer_result["error"] = GENERATION_CYCLE_ERROR
            answer_result["splitted_answer"] = None
            logger.warning(
                "Диалог %s исключен из оценки: найден цикл генерации (ratio=%s, tail=%s)",
                answer_result["dialog_id"],
                cycle_detection_result.compression_ratio,
                cycle_detection_result.best_tail_tokens,
            )
        else:
            existing = answer_result.get("splitted_answer")
            if not (isinstance(existing, str) and existing):
                answer_result["splitted_answer"] = split_into_numbered_sentences(answer_result["answer"])

    return answer_results


def build_v2_evaluation_config(
    gen_config: Dict[str, Any],
    *,
    judge_model_name: str,
    judge_mode: str,
    judge_max_workers: int,
    judge_transport_type: str,
    eval_timestamp: str,
    run_number: int,
    total_runs: int,
    no_regenerate: bool,
    judge_profile: Optional[str] = None,
    judges_file: Optional[str] = None,
    judge_temperature: Optional[float] = None,
    judge_verifier_temperature: Optional[float] = None,
    judge_extra_body: Optional[Dict[str, Any]] = None,
    verbose_name: Optional[str] = None,
    variant: Optional[str] = None,
    is_primary_variant: Optional[bool] = None,
    reasoning_trace_prefix: Optional[str] = None,
    adaptive_run_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Формирует единый config для файла оценки logs_v2/evaluations/<eval_id>.json."""
    config: Dict[str, Any] = {
        "dataset": gen_config.get("dataset", ""),
        "model": gen_config.get("model", ""),
        "judge_model": judge_model_name,
        "judge_mode": judge_mode,
        "judge_max_workers": judge_max_workers,
        "judge_transport": judge_transport_type,
        "timestamp": eval_timestamp,
        "run_number": run_number,
        "total_runs": total_runs,
        "no_regenerate": no_regenerate,
    }
    effective_verbose = verbose_name or gen_config.get("verbose_name")
    if effective_verbose:
        config["verbose_name"] = effective_verbose
    effective_variant = normalize_variant_label(variant) or normalize_variant_label(gen_config.get("variant"))
    if effective_variant:
        config["variant"] = effective_variant
    if is_primary_variant is not None:
        config["is_primary_variant"] = bool(is_primary_variant)
    elif gen_config.get("is_primary_variant") is not None:
        config["is_primary_variant"] = bool(gen_config["is_primary_variant"])
    for key in ("test_provider", "providers_file", "test_transport", "test_temperature"):
        if gen_config.get(key) is not None:
            config[key] = gen_config[key]
    if judge_profile:
        config["judge_profile"] = judge_profile
    if judges_file:
        config["judges_file"] = judges_file
    if judge_temperature is not None:
        config["judge_temperature"] = judge_temperature
    if judge_verifier_temperature is not None:
        config["judge_verifier_temperature"] = judge_verifier_temperature
    if judge_extra_body:
        config["judge_extra_body"] = judge_extra_body
    if reasoning_trace_prefix:
        config["reasoning_trace_prefix"] = reasoning_trace_prefix
    if adaptive_run_meta is not None:
        config["adaptive_run"] = adaptive_run_meta
    return config


class BenchmarkV2Generator:
    """Генерирует и сохраняет ответы тестируемой модели в logs_v2/generations/ без инициализации судьи."""

    def __init__(
        self,
        dataset_path: str,
        model_name: str,
        test_provider: str,
        providers_file: Optional[Path] = None,
        extra_body: Optional[dict] = None,
        verbose_name: Optional[str] = None,
        variant: Optional[str] = None,
        is_primary_variant: bool = False,
        test_temperature: Optional[float] = None,
        logs_dir: Optional[Path] = None,
    ):
        if not model_name:
            raise ValueError("Нужно явно указать --model")
        if not test_provider:
            raise ValueError("Нужно явно указать --test-provider")

        provider = load_test_provider(test_provider, providers_file)
        resolved_model_name = provider.resolve_model_name(model_name)
        transport_cfg = provider.to_transport_config(resolved_model_name, temperature=test_temperature)
        if extra_body:
            if transport_cfg.extra_body:
                transport_cfg.extra_body.update(extra_body)
            else:
                transport_cfg.extra_body = dict(extra_body)

        self.dataset_name = dataset_path
        self.model_name = resolved_model_name
        self.verbose_name = verbose_name
        self.variant = normalize_variant_label(variant)
        self.is_primary_variant = bool(is_primary_variant)
        self.extra_body = extra_body
        self.test_provider = provider.name
        self.providers_file = provider.source_file.as_posix()
        self.test_transport_type = provider.transport
        self.test_transport = create_transport_from_config(transport_cfg, provider.transport)
        self.test_temperature = transport_cfg.temperature
        self.test_max_workers = int(os.getenv("TEST_MODEL_MAX_WORKERS", "10"))
        self.test_max_tokens = transport_cfg.max_tokens
        self.logs_dir = logs_dir or Path("logs_v2")

    def build_generation_config(self, timestamp: str, gen_number: int, total_gens: int) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {
            "dataset": self.dataset_name,
            "dataset_name": dataset_stem(self.dataset_name),
            "model": self.model_name,
            "test_provider": self.test_provider,
            "providers_file": self.providers_file,
            "test_transport": self.test_transport_type,
            "test_max_workers": self.test_max_workers,
            "test_max_tokens": self.test_max_tokens,
            "timestamp": timestamp,
            "gen_number": gen_number,
            "total_gens": total_gens,
        }
        if self.verbose_name:
            cfg["verbose_name"] = self.verbose_name
        if self.variant:
            cfg["variant"] = self.variant
        if self.is_primary_variant:
            cfg["is_primary_variant"] = True
        if self.test_temperature is not None:
            cfg["test_temperature"] = self.test_temperature
        if self.test_transport.config.extra_body:
            cfg["extra_body"] = dict(self.test_transport.config.extra_body)
        return cfg

    async def generate_one(
        self,
        dataset: List[List[Dict[str, str]]],
        *,
        timestamp: str,
        gen_number: int,
        total_gens: int,
    ) -> Tuple[str, Path, Dict[str, Any], List[Dict[str, Any]]]:
        temp_display = self.test_temperature if self.test_temperature is not None else "provider_default"
        logger.info(
            f"Генерация {gen_number}/{total_gens}: {self.model_name} "
            f"(provider={self.test_provider}, transport={self.test_transport_type}, "
            f"max_workers={self.test_max_workers}, temperature={temp_display})"
        )
        if self.test_transport.config.extra_body:
            logger.info(f"Test extra body: {self.test_transport.config.extra_body}")
        logger.info(f"Датасет: {self.dataset_name} ({len(dataset)} диалогов)")
        if self.test_transport.is_batch_native:
            logger.info("Используется нативный Batch API")

        requests = [
            GenerateRequest(
                id=i,
                messages=dialog,
                temperature=self.test_temperature,
                max_tokens=self.test_max_tokens,
            )
            for i, dialog in enumerate(dataset)
        ]
        pbar = atqdm(total=len(requests), desc="Генерация ответов")
        responses = await self.test_transport.generate_batch(requests, lambda: pbar.update(1))
        pbar.close()

        exclude_think = os.getenv("TEST_MODEL_EXCLUDE_THINK", "").lower() in ("true", "1", "yes")
        answer_results: List[Dict[str, Any]] = []
        for resp in responses:
            content = resp.content
            if content and exclude_think:
                content = remove_think_tags(content)
            answer_results.append({
                "dialog_id": resp.id,
                "dialog": dataset[resp.id],
                "answer": content,
                "tokens": count_tokens(content) if content else 0,
                "error": resp.error,
            })
        answer_results.sort(key=lambda x: x["dialog_id"])
        apply_v2_postprocessing(answer_results)

        gen_id = build_generation_id(
            model_name=self.model_name,
            timestamp=timestamp,
            gen_number=gen_number,
            dataset_path=self.dataset_name,
            verbose_name=self.verbose_name,
            variant=self.variant,
        )
        gen_config = self.build_generation_config(timestamp, gen_number, total_gens)
        gen_path = save_generation_file(
            self.logs_dir,
            gen_id,
            gen_config,
            answer_results,
            total_dialogs=len(dataset),
        )
        logger.info(f"Генерация {gen_number}/{total_gens} сохранена в {gen_path.as_posix()}")
        return gen_id, gen_path, gen_config, answer_results

    async def generate_multiple(self, num_gens: int = 1) -> List[Path]:
        if num_gens < 1:
            raise ValueError("--num-runs должен быть не меньше 1")
        dataset = load_dataset(self.dataset_name)
        base_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        saved: List[Path] = []
        for idx in range(1, num_gens + 1):
            _, gen_path, _, _ = await self.generate_one(
                dataset,
                timestamp=base_timestamp,
                gen_number=idx,
                total_gens=num_gens,
            )
            saved.append(gen_path)
        return saved


class BenchmarkV2Reevaluator:
    def __init__(
        self,
        judge_model_name: Optional[str] = None,
        debug_logs: int = 0,
        judge_profile: Optional[str] = None,
        judges_file: Optional[Path] = None,
        judge_mode: Optional[str] = None,
        judge_temperature: Optional[float] = None,
        verifier_temperature: Optional[float] = None,
        judge_max_workers: Optional[int] = None,
        save_reasoning_dir: Optional[Path] = None,
    ):
        resolved_profile = resolve_judge_profile(
            judge_profile=judge_profile,
            judges_file=judges_file,
            judge_model_name=judge_model_name,
        )
        opts = resolve_v2_judge_options(
            judge_mode=judge_mode,
            judge_temperature=judge_temperature,
            verifier_temperature=verifier_temperature,
            judge_max_workers=judge_max_workers,
            save_reasoning_dir=save_reasoning_dir,
            profile=resolved_profile,
        )
        self.debug_logs = debug_logs
        self.logs_dir = Path("logs_v2")
        self.judge_profile = resolved_profile.name if resolved_profile else None
        self.judges_file = resolved_profile.source_file.as_posix() if resolved_profile else None
        if resolved_profile is not None:
            self.judge_transport_type = resolved_profile.transport
            self.judge_transport = create_transport_from_config(
                resolved_profile.to_transport_config(model_override=judge_model_name),
                resolved_profile.transport,
            )
        else:
            self.judge_transport_type = os.getenv("JUDGE_MODEL_TRANSPORT", "litellm")
            self.judge_transport = create_transport("JUDGE_MODEL")
            if judge_model_name:
                self.judge_transport.config.model = judge_model_name
        self.judge_model_name = self.judge_transport.config.model
        self.judge_max_workers = opts["judge_max_workers"]
        self.judge_mode = opts["judge_mode"]
        self.judge_temperature = opts["judge_temperature"]
        self.judge_verifier_temperature = opts["verifier_temperature"]
        self.save_reasoning_dir = opts["save_reasoning_dir"]
        self.judge_extra_body = self.judge_transport.config.extra_body
        self.v2_judge = V2Judge(
            self.judge_transport,
            debug_logs=debug_logs,
            judge_mode=self.judge_mode,
            temperature=self.judge_temperature,
            verifier_temperature=self.judge_verifier_temperature,
            save_reasoning_dir=self.save_reasoning_dir,
        )

    async def reevaluate_results(
        self,
        source_results: List[Dict[str, Any]],
        run_number: Optional[int] = None,
        trace_prefix: Optional[str] = None,
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Повторно оценивает готовые результаты генерации без обращения к тестируемой модели."""
        run_prefix = f"Прогон {run_number}: " if run_number is not None else ""
        answer_results = [
            strip_v2_judge_fields(result, index)
            for index, result in enumerate(source_results)
        ]
        actual_judge_workers = min(self.judge_max_workers, len(answer_results)) if answer_results else 1
        judge_semaphore = asyncio.Semaphore(actual_judge_workers)

        logger.info(f"{run_prefix}Используются готовые ответы ({len(answer_results)} шт.)")
        profile_info = f"profile={self.judge_profile}, " if self.judge_profile else ""
        logger.info(
            f"{run_prefix}Модель-оценщик: {self.judge_model_name} "
            f"({profile_info}mode={self.judge_mode}, temp={self.judge_temperature}, "
            f"verifier_temp={self.judge_verifier_temperature}, transport={self.judge_transport_type}, "
            f"max_workers={self.judge_max_workers})"
        )
        if self.judge_extra_body:
            logger.info(f"{run_prefix}Judge extra body: {self.judge_extra_body}")
        logger.info(f"{run_prefix}Этап: повторная оценка ответов судьей")
        self.v2_judge.transport.reset_usage_stats()

        effective_prefix = trace_prefix
        if effective_prefix is None and run_number is not None:
            effective_prefix = f"run{run_number}"

        ordered_answers = order_answers_longest_first(answer_results)
        judging_tasks = [
            judge_v2_answer_result(
                self.v2_judge,
                self.debug_logs,
                answer_result,
                judge_semaphore,
                trace_prefix=effective_prefix,
            )
            for answer_result in ordered_answers
        ]

        results = []
        for coro in atqdm.as_completed(judging_tasks, desc="Оценка ответов", total=len(judging_tasks)):
            result = await coro
            results.append(result)

        results.sort(key=lambda x: x["dialog_id"])
        summary = calculate_v2_summary(results, len(answer_results))
        judge_usage_stats = self.v2_judge.transport.get_usage_stats()
        if judge_usage_stats is not None:
            summary["judge_usage"] = judge_usage_stats
            logger.info(f"{run_prefix}Расходы судьи за оценку: {format_judge_usage_stats(judge_usage_stats)}")
        return results, summary


class BenchmarkV2(BenchmarkBase):
    def __init__(
        self,
        dataset_path: str,
        model_name: Optional[str] = None,
        judge_model_name: Optional[str] = None,
        extra_body: Optional[dict] = None,
        verbose_name: Optional[str] = None,
        debug_logs: int = 0,
        test_provider: Optional[str] = None,
        providers_file: Optional[Path] = None,
        test_temperature: Optional[float] = None,
        judge_profile: Optional[str] = None,
        judges_file: Optional[Path] = None,
        judge_mode: Optional[str] = None,
        judge_temperature: Optional[float] = None,
        verifier_temperature: Optional[float] = None,
        judge_max_workers: Optional[int] = None,
        save_reasoning_dir: Optional[Path] = None,
        variant: Optional[str] = None,
        is_primary_variant: bool = False,
    ):
        if not model_name:
            raise ValueError("Для v2 нужно явно указать --model")
        if not test_provider:
            raise ValueError("Для v2 нужно явно указать --test-provider")

        resolved_profile = resolve_judge_profile(
            judge_profile=judge_profile,
            judges_file=judges_file,
            judge_model_name=judge_model_name,
        )
        opts = resolve_v2_judge_options(
            judge_mode=judge_mode,
            judge_temperature=judge_temperature,
            verifier_temperature=verifier_temperature,
            judge_max_workers=judge_max_workers,
            save_reasoning_dir=save_reasoning_dir,
            profile=resolved_profile,
        )
        provider = load_test_provider(test_provider, providers_file)
        resolved_model_name = provider.resolve_model_name(model_name)
        test_transport = create_transport_from_config(
            provider.to_transport_config(resolved_model_name, temperature=test_temperature),
            provider.transport,
        )
        if resolved_profile is not None:
            judge_transport: Optional[Transport] = create_transport_from_config(
                resolved_profile.to_transport_config(model_override=judge_model_name),
                resolved_profile.transport,
            )
            resolved_judge_model_name: Optional[str] = judge_transport.config.model
            resolved_judge_transport_type: Optional[str] = resolved_profile.transport
        else:
            judge_transport = None
            resolved_judge_model_name = judge_model_name
            resolved_judge_transport_type = None

        super().__init__(
            dataset_path,
            resolved_model_name,
            resolved_judge_model_name,
            extra_body,
            verbose_name,
            test_transport=test_transport,
            test_transport_type=provider.transport,
            test_provider=provider.name,
            providers_file=provider.source_file.as_posix(),
            test_temperature=test_temperature,
            judge_transport=judge_transport,
            judge_transport_type=resolved_judge_transport_type,
            judge_profile=resolved_profile.name if resolved_profile else None,
            judges_file=resolved_profile.source_file.as_posix() if resolved_profile else None,
        )
        self.debug_logs = debug_logs
        self.variant = normalize_variant_label(variant)
        self.is_primary_variant = bool(is_primary_variant)
        self.logs_dir = Path("logs_v2")
        self.judge_max_workers = opts["judge_max_workers"]
        self.judge_mode = opts["judge_mode"]
        self.judge_temperature = opts["judge_temperature"]
        self.judge_verifier_temperature = opts["verifier_temperature"]
        self.save_reasoning_dir = opts["save_reasoning_dir"]
        self._current_run_number: Optional[int] = None
        self.v2_judge = V2Judge(
            self.judge_transport,
            debug_logs=debug_logs,
            judge_mode=self.judge_mode,
            temperature=self.judge_temperature,
            verifier_temperature=self.judge_verifier_temperature,
            save_reasoning_dir=self.save_reasoning_dir,
        )

    async def generate_answers_batch(self, dataset: List[List[Dict[str, str]]]) -> List[Dict[str, Any]]:
        answer_results = await super().generate_answers_batch(dataset)
        return apply_v2_postprocessing(answer_results)

    def _build_generation_config(self, timestamp: str, gen_number: int, total_gens: int) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {
            "dataset": self.dataset_name,
            "dataset_name": dataset_stem(self.dataset_name),
            "model": self.model_name,
            "test_provider": self.test_provider,
            "providers_file": self.providers_file,
            "test_transport": self.test_transport_type,
            "test_max_workers": self.test_max_workers,
            "test_max_tokens": self.test_max_tokens,
            "timestamp": timestamp,
            "gen_number": gen_number,
            "total_gens": total_gens,
        }
        if self.verbose_name:
            cfg["verbose_name"] = self.verbose_name
        if self.variant:
            cfg["variant"] = self.variant
        if self.is_primary_variant:
            cfg["is_primary_variant"] = True
        if self.test_temperature is not None:
            cfg["test_temperature"] = self.test_temperature
        if self.test_transport.config.extra_body:
            cfg["extra_body"] = dict(self.test_transport.config.extra_body)
        return cfg

    def _judge_slug_label(self) -> str:
        return self.judge_profile or self.judge_model_name or "judge"

    async def _evaluate_answer_results(
        self,
        answer_results: List[Dict[str, Any]],
        *,
        run_number: int,
        trace_prefix: str,
        dataset_len: int,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        run_prefix = f"Прогон {run_number}: "
        profile_info = f"profile={self.judge_profile}, " if self.judge_profile else ""
        logger.info(
            f"{run_prefix}Модель-оценщик: {self.judge_model_name} "
            f"({profile_info}mode={self.judge_mode}, "
            f"temp={self.judge_temperature}, verifier_temp={self.judge_verifier_temperature}, "
            f"transport={self.judge_transport_type}, max_workers={self.judge_max_workers})"
        )
        if self.judge_extra_body:
            logger.info(f"{run_prefix}Judge extra body: {self.judge_extra_body}")
        logger.info(f"{run_prefix}Этап 2: Оценка ответов судьей")

        self.reset_judge_usage_stats()
        actual_judge_workers = min(self.judge_max_workers, len(answer_results)) if answer_results else 1
        judge_semaphore = asyncio.Semaphore(actual_judge_workers)
        ordered_answers = order_answers_longest_first(answer_results)
        judging_tasks = [
            judge_v2_answer_result(
                self.v2_judge,
                self.debug_logs,
                answer_result,
                judge_semaphore,
                trace_prefix=trace_prefix,
            )
            for answer_result in ordered_answers
        ]
        results = []
        for coro in atqdm.as_completed(judging_tasks, desc="Оценка ответов", total=len(judging_tasks)):
            results.append(await coro)

        results.sort(key=lambda x: x["dialog_id"])
        summary = calculate_v2_summary(results, dataset_len)
        judge_usage_stats = self.get_judge_usage_stats()
        if judge_usage_stats is not None:
            summary["judge_usage"] = judge_usage_stats
            logger.info(f"{run_prefix}Расходы судьи за оценку: {format_judge_usage_stats(judge_usage_stats)}")
        return results, summary

    async def _run_and_save_single_iteration(
        self,
        *,
        dataset: List[List[Dict[str, str]]],
        base_timestamp: str,
        run_num: int,
        total_runs: int,
        no_regenerate: bool,
        shared_gen: Optional[Tuple[str, Path, Dict[str, Any], List[Dict[str, Any]]]],
        adaptive_run_meta: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Path]:
        self._current_run_number = run_num
        logger.info("")
        logger.info("=" * 70)
        logger.info(f"ПРОГОН {run_num}/{total_runs}")
        logger.info("=" * 70)

        if shared_gen is not None:
            gen_id, gen_path, gen_cfg, current_answers = shared_gen
        else:
            temp_display = self.test_temperature if self.test_temperature is not None else "provider_default"
            logger.info(
                f"Прогон {run_num}: Тестируемая модель: {self.model_name} "
                f"(transport={self.test_transport_type}, max_workers={self.test_max_workers}, temperature={temp_display})"
            )
            logger.info(f"Прогон {run_num}: Этап 1: Генерация ответов")
            current_answers = await self.generate_answers_batch(dataset)
            gen_id = build_generation_id(
                self.model_name,
                base_timestamp,
                run_num,
                self.dataset_name,
                verbose_name=self.verbose_name,
                variant=self.variant,
            )
            gen_cfg = self._build_generation_config(base_timestamp, run_num, total_runs)
            gen_path = save_generation_file(
                self.logs_dir, gen_id, gen_cfg, current_answers, total_dialogs=len(dataset)
            )
            logger.info(f"Прогон {run_num}: Генерация сохранена в {gen_path.as_posix()}")

        eval_id = build_evaluation_id(gen_id, self._judge_slug_label(), base_timestamp, run_num)
        results, summary = await self._evaluate_answer_results(
            current_answers,
            run_number=run_num,
            trace_prefix=eval_id,
            dataset_len=len(dataset),
        )
        eval_config = build_v2_evaluation_config(
            gen_cfg,
            judge_model_name=self.judge_model_name,
            judge_mode=self.judge_mode,
            judge_max_workers=self.judge_max_workers,
            judge_transport_type=self.judge_transport_type,
            eval_timestamp=base_timestamp,
            run_number=run_num,
            total_runs=total_runs,
            no_regenerate=no_regenerate,
            judge_profile=self.judge_profile,
            judges_file=self.judges_file,
            judge_temperature=self.judge_temperature,
            judge_verifier_temperature=self.judge_verifier_temperature,
            judge_extra_body=self.judge_extra_body,
            verbose_name=self.verbose_name,
            variant=self.variant,
            is_primary_variant=True if self.is_primary_variant else None,
            reasoning_trace_prefix=eval_id if self.save_reasoning_dir else None,
            adaptive_run_meta=adaptive_run_meta,
        )
        eval_path = save_evaluation_file(
            self.logs_dir,
            eval_id,
            gen_path,
            gen_id,
            eval_config,
            summary,
            results,
        )
        logger.info(
            f"Прогон {run_num}: Обработано {summary['successful_dialogs']}/{summary['total_dialogs']} диалогов"
        )
        logger.info(f"Прогон {run_num}: Оценка сохранена в {eval_path.as_posix()}")
        return summary, eval_path

    async def run_multiple_benchmarks(
        self,
        num_runs: int,
        continue_timestamp: Optional[str] = None,
        start_run_number: int = 0,
        no_regenerate: bool = False,
        existing_answer_results: Optional[List[Dict[str, Any]]] = None,
        existing_generation_id: Optional[str] = None,
        existing_generation_file: Optional[Path] = None,
        existing_generation_config: Optional[Dict[str, Any]] = None,
        adaptive_range: Optional[Tuple[int, int]] = None,
        adaptive_rel_se: float = DEFAULT_ADAPTIVE_REL_SE,
        adaptive_abs_se: float = DEFAULT_ADAPTIVE_ABS_SE,
    ) -> List[Path]:
        """Запускает V2-бенчмарк с раздельным сохранением в logs_v2/generations/ и logs_v2/evaluations/."""
        if num_runs < 1:
            raise ValueError("--num-runs должен быть не меньше 1")
        if adaptive_rel_se < 0 or adaptive_abs_se < 0:
            raise ValueError("Пороги адаптивных прогонов должны быть неотрицательными")

        adaptive_min = adaptive_max = None
        if adaptive_range is not None:
            adaptive_min, adaptive_max = adaptive_range
            if adaptive_min < 1 or adaptive_max < adaptive_min:
                raise ValueError(f"Некорректный диапазон adaptive_range={adaptive_range}")
            if adaptive_max > adaptive_min and adaptive_min < 2:
                raise ValueError("adaptive_range: FROM должен быть не меньше 2 (для расчёта SE нужно минимум 2 прогона)")

        self.logs_dir.mkdir(parents=True, exist_ok=True)

        adaptive_active = bool(
            adaptive_range is not None
            and adaptive_min is not None
            and adaptive_max is not None
            and adaptive_max > adaptive_min
            and continue_timestamp is None
            and start_run_number == 0
        )

        if continue_timestamp:
            base_timestamp = continue_timestamp
            start_num = start_run_number + 1
            end_num = start_run_number + num_runs
        else:
            base_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            start_num = 1
            end_num = adaptive_min if adaptive_active and adaptive_min is not None else num_runs

        logger.info("=" * 70)
        if continue_timestamp:
            logger.info(f"ПРОДОЛЖЕНИЕ ПРОГОНОВ V2 (добавление {num_runs} прогонов к существующим)")
            logger.info(f"Timestamp: {continue_timestamp}")
        else:
            if adaptive_active:
                logger.info(
                    f"ЗАПУСК ПРОГОНОВ V2 (адаптивно {adaptive_min}-{adaptive_max} при "
                    f"SE >= {adaptive_rel_se * 100:.1f}% и >= {adaptive_abs_se:.2f} Взвеш./1K)"
                )
            else:
                logger.info(f"ЗАПУСК ПРОГОНОВ V2 (N={end_num})")
        if no_regenerate:
            logger.info(f"РЕЖИМ: --no-regenerate (1 генерация, оценка судьей {end_num} раз)")
        logger.info("=" * 70)

        dataset = load_dataset(self.dataset_name)
        shared_gen: Optional[Tuple[str, Path, Dict[str, Any], List[Dict[str, Any]]]] = None

        if no_regenerate:
            if existing_answer_results is not None and existing_generation_file is not None and existing_generation_id is not None:
                logger.info(f"Используется существующая генерация: {existing_generation_file.as_posix()}")
                shared_gen = (
                    existing_generation_id,
                    existing_generation_file,
                    existing_generation_config or self._build_generation_config(base_timestamp, 1, 1),
                    existing_answer_results,
                )
            else:
                logger.info("Этап 1: Генерация ответов (один раз для всех прогонов)")
                temp_display = self.test_temperature if self.test_temperature is not None else "provider_default"
                logger.info(
                    f"Тестируемая модель: {self.model_name} "
                    f"(transport={self.test_transport_type}, max_workers={self.test_max_workers}, temperature={temp_display})"
                )
                ans = await self.generate_answers_batch(dataset)
                gen_id = build_generation_id(
                    self.model_name,
                    base_timestamp,
                    1,
                    self.dataset_name,
                    verbose_name=self.verbose_name,
                    variant=self.variant,
                )
                gen_cfg = self._build_generation_config(base_timestamp, 1, 1)
                gen_path = save_generation_file(self.logs_dir, gen_id, gen_cfg, ans, total_dialogs=len(dataset))
                logger.info(f"Генерация сохранена в {gen_path.as_posix()}")
                shared_gen = (gen_id, gen_path, gen_cfg, ans)

        all_summaries: List[Dict[str, Any]] = []
        eval_files: List[Path] = []

        for run_num in range(start_num, end_num + 1):
            summary, eval_path = await self._run_and_save_single_iteration(
                dataset=dataset,
                base_timestamp=base_timestamp,
                run_num=run_num,
                total_runs=end_num,
                no_regenerate=no_regenerate,
                shared_gen=shared_gen,
            )
            all_summaries.append(summary)
            eval_files.append(eval_path)

        if adaptive_active and adaptive_min is not None and adaptive_max is not None:
            while len(all_summaries) < adaptive_max:
                decision = evaluate_adaptive_run(
                    all_summaries,
                    min_rel_se=adaptive_rel_se,
                    min_abs_se=adaptive_abs_se,
                    min_runs=adaptive_min,
                    max_runs=adaptive_max,
                )
                vals = decision.get("values")
                if vals:
                    runs_str = ", ".join(f"run{i + 1}={v:.2f}" for i, v in enumerate(vals))
                    stats_str = (
                        f"{runs_str}, mean={decision['mean']:.2f} ± {decision['se']:.2f} "
                        f"({decision['rel_se'] * 100:.1f}%), "
                        f"пороги: rel>={adaptive_rel_se * 100:.1f}% и abs>={adaptive_abs_se:.2f}"
                    )
                else:
                    stats_str = f"причина={decision['reason']}"

                if decision["should_run"]:
                    next_run = len(all_summaries) + 1
                    logger.info("")
                    logger.info(
                        f"АДАПТИВНЫЙ ПРОГОН {next_run} (диапазон {adaptive_min}-{adaptive_max}): "
                        f"разброс Взвеш./1K выше порога ({stats_str}) — запускаю прогон {next_run}/{next_run}"
                    )
                    patch_eval_files_total_runs(eval_files, next_run)
                    summary_next, eval_path_next = await self._run_and_save_single_iteration(
                        dataset=dataset,
                        base_timestamp=base_timestamp,
                        run_num=next_run,
                        total_runs=next_run,
                        no_regenerate=no_regenerate,
                        shared_gen=shared_gen,
                        adaptive_run_meta=decision,
                    )
                    all_summaries.append(summary_next)
                    eval_files.append(eval_path_next)
                else:
                    logger.info("")
                    logger.info(
                        f"АДАПТИВНЫЕ ПРОГОНЫ ({adaptive_min}-{adaptive_max}): "
                        f"доп. прогон не требуется ({stats_str}) — останавливаемся на {len(all_summaries)} прогонах"
                    )
                    break

        if len(all_summaries) > 1:
            self.print_aggregated_stats(all_summaries, len(all_summaries))
        return eval_files

    async def judge_dialog_answer(self, answer_result: Dict[str, Any], semaphore: asyncio.Semaphore) -> Dict[str, Any]:
        """Оценивает готовый ответ диалога (V2)"""
        prefix = f"run{self._current_run_number}" if self._current_run_number is not None else None
        return await judge_v2_answer_result(
            self.v2_judge,
            self.debug_logs,
            answer_result,
            semaphore,
            trace_prefix=prefix,
        )

    def get_judge_usage_transport(self) -> Optional[Transport]:
        """Возвращает клонированный транспорт, которым V2Judge выполняет оценку."""
        return self.v2_judge.transport

    async def run_single_benchmark(
        self,
        run_number: Optional[int] = None,
        existing_answer_results: Optional[List[Dict[str, Any]]] = None,
    ):
        self._current_run_number = run_number
        results, summary, config = await super().run_single_benchmark(
            run_number=run_number,
            existing_answer_results=existing_answer_results,
        )
        config["judge_mode"] = self.judge_mode
        if self.judge_temperature is not None:
            config["judge_temperature"] = self.judge_temperature
        if self.judge_verifier_temperature is not None:
            config["judge_verifier_temperature"] = self.judge_verifier_temperature
        return results, summary, config

    def calculate_summary(self, results: List[Dict[str, Any]], dataset_len: int) -> Dict[str, Any]:
        return calculate_v2_summary(results, dataset_len)
