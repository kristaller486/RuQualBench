"""Раздельное хранение данных RuQualBench v2:
- logs_v2/generations/<generation_id>.json  — ответы тестируемой модели (без дублирования промптов)
- logs_v2/evaluations/<evaluation_id>.json  — оценки судьи (без дублирования ответов и промптов)
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from benchmark.cycle_detection import GENERATION_CYCLE_ERROR
from benchmark.utils import count_tokens, load_dataset, split_into_numbered_sentences

SCHEMA_VERSION = 2
GENERATIONS_SUBDIR = "generations"
EVALUATIONS_SUBDIR = "evaluations"

GENERATION_KEEP_FIELDS = (
    "dialog_id",
    "answer",
    "splitted_answer",
    "tokens",
    "error",
    "generation_metadata",
)


def dataset_stem(dataset_path: str) -> str:
    """Возвращает короткое имя датасета без пути и расширения .json."""
    p = Path(dataset_path)
    return p.stem if p.suffix.lower() == ".json" else dataset_path


def slugify_identifier(name: str, max_len: int = 40) -> str:
    """Преобразует имя модели/профиля в безопасный короткий slug для имени файла."""
    cleaned = (name or "unknown").strip()
    for prefix in ("litellm_proxy/", "openrouter/", "openai/", "anthropic/", "google/"):
        if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
            cleaned = cleaned[len(prefix):]
    # Берём последнюю часть, если есть vendor/model и длина велика
    if "/" in cleaned and len(cleaned) > max_len:
        cleaned = cleaned.split("/")[-1]
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", cleaned).strip(".-_").lower()
    if not slug:
        slug = "unknown"
    return slug[:max_len].rstrip(".-_") or "unknown"


def normalize_variant_label(variant: Optional[str]) -> Optional[str]:
    """Нормализует метку варианта замера (пустая строка -> None)."""
    if variant is None:
        return None
    cleaned = str(variant).strip()
    return cleaned or None


def build_generation_id(
    model_name: str,
    timestamp: str,
    gen_number: int,
    dataset_path: str,
    verbose_name: Optional[str] = None,
    variant: Optional[str] = None,
) -> str:
    model_slug = slugify_identifier(verbose_name or model_name, max_len=40)
    ds_slug = slugify_identifier(dataset_stem(dataset_path), max_len=24)
    norm_variant = normalize_variant_label(variant)
    if norm_variant:
        var_slug = slugify_identifier(norm_variant, max_len=28)
        return f"{model_slug}__{var_slug}__{timestamp}_gen_{gen_number}_{ds_slug}"
    return f"{model_slug}__{timestamp}_gen_{gen_number}_{ds_slug}"


def build_evaluation_id(
    generation_id: str,
    judge_label: str,
    eval_timestamp: str,
    run_number: int,
) -> str:
    judge_slug = slugify_identifier(judge_label, max_len=28)
    return f"{generation_id}__{judge_slug}__{eval_timestamp}_run_{run_number}"


def generations_dir(logs_dir: Path) -> Path:
    return logs_dir / GENERATIONS_SUBDIR


def evaluations_dir(logs_dir: Path) -> Path:
    return logs_dir / EVALUATIONS_SUBDIR


def relative_posix(path: Path, base_dir: Path) -> str:
    """Возвращает относительный POSIX-путь (или исходный POSIX-путь, если файл вне base_dir)."""
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def ensure_splitted_answer(entry: Dict[str, Any]) -> Optional[str]:
    """Возвращает существующий splitted_answer или строит его для валидного ответа."""
    if entry.get("error") is not None or not entry.get("answer"):
        return None
    existing = entry.get("splitted_answer")
    if isinstance(existing, str) and existing:
        return existing
    return split_into_numbered_sentences(entry["answer"])


def normalize_generation_entry(entry: Dict[str, Any], fallback_dialog_id: int) -> Dict[str, Any]:
    """Оставляет только поля генерации модели (без дублирования dialog и полей судьи)."""
    did = int(entry.get("dialog_id", fallback_dialog_id))
    answer = entry.get("answer")
    error = entry.get("error")
    tokens = entry.get("tokens")
    if tokens is None:
        tokens = count_tokens(answer) if answer else 0

    cleaned: Dict[str, Any] = {
        "dialog_id": did,
        "answer": answer,
        "splitted_answer": ensure_splitted_answer(entry),
        "tokens": int(tokens),
        "error": error,
    }
    if entry.get("generation_metadata") is not None:
        cleaned["generation_metadata"] = entry["generation_metadata"]
    return cleaned


def calculate_generation_summary(results: List[Dict[str, Any]], total_dialogs: Optional[int] = None) -> Dict[str, Any]:
    """Считает сводку по файлу генерации ответов модели."""
    total = total_dialogs if total_dialogs is not None else len(results)
    valid = [r for r in results if r.get("error") is None and r.get("answer") is not None]
    cycles = [r for r in results if r.get("error") == GENERATION_CYCLE_ERROR]
    non_cycle_failed = [
        r for r in results
        if (r.get("error") is not None or r.get("answer") is None) and r.get("error") != GENERATION_CYCLE_ERROR
    ]
    total_tokens = sum(int(r.get("tokens") or 0) for r in valid)
    return {
        "total_dialogs": total,
        "successful_generations": len(valid),
        "failed_generations": total - len(valid),
        "generation_cycles_detected": len(cycles),
        "generation_failures_excluding_cycles": len(non_cycle_failed),
        "total_tokens": total_tokens,
    }


def save_generation_file(
    logs_dir: Path,
    generation_id: str,
    config: Dict[str, Any],
    results: List[Dict[str, Any]],
    total_dialogs: Optional[int] = None,
) -> Path:
    """Сохраняет файл генерации модели в logs_v2/generations/<generation_id>.json."""
    out_dir = generations_dir(logs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{generation_id}.json"

    normalized_results = [
        normalize_generation_entry(entry, idx)
        for idx, entry in enumerate(results)
    ]
    normalized_results.sort(key=lambda r: r["dialog_id"])

    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "generation",
        "generation_id": generation_id,
        "config": dict(config),
        "summary": calculate_generation_summary(normalized_results, total_dialogs=total_dialogs),
        "results": normalized_results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def normalize_evaluation_entry(entry: Dict[str, Any], fallback_dialog_id: int) -> Dict[str, Any]:
    """Оставляет только поля оценки судьи (без дублирования dialog, answer и splitted_answer)."""
    did = int(entry.get("dialog_id", fallback_dialog_id))
    cleaned: Dict[str, Any] = {
        "dialog_id": did,
        "mistakes": entry.get("mistakes", []),
        "mistakes_count": entry.get("mistakes_count", {"1": 0, "2": 0, "3": 0}),
        "judge_error": entry.get("judge_error"),
    }
    if entry.get("judge_passes_meta") is not None:
        cleaned["judge_passes_meta"] = entry["judge_passes_meta"]
    if entry.get("raw_judge_response_text") is not None:
        cleaned["raw_judge_response_text"] = entry["raw_judge_response_text"]
    if entry.get("rendered_user_prompt") is not None:
        cleaned["rendered_user_prompt"] = entry["rendered_user_prompt"]
    return cleaned


def save_evaluation_file(
    logs_dir: Path,
    evaluation_id: str,
    generation_file: Path,
    generation_id: str,
    config: Dict[str, Any],
    summary: Dict[str, Any],
    results: List[Dict[str, Any]],
) -> Path:
    """Сохраняет лёгкий файл оценки судьи в logs_v2/evaluations/<evaluation_id>.json."""
    out_dir = evaluations_dir(logs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{evaluation_id}.json"

    if out_path.exists():
        raise FileExistsError(f"Файл оценки уже существует: {out_path.as_posix()}")

    normalized_results = [
        normalize_evaluation_entry(entry, idx)
        for idx, entry in enumerate(results)
    ]
    normalized_results.sort(key=lambda r: r["dialog_id"])

    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "evaluation",
        "evaluation_id": evaluation_id,
        "generation_id": generation_id,
        "generation_file": relative_posix(generation_file, logs_dir),
        "config": dict(config),
        "summary": dict(summary),
        "results": normalized_results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_path


def _resolve_generation_path(gen_ref: str, eval_file: Path, logs_dir: Path) -> Path:
    ref_path = Path(gen_ref)
    candidates = [ref_path] if ref_path.is_absolute() else [
        logs_dir / ref_path,
        eval_file.parent.parent / ref_path,
        generations_dir(logs_dir) / ref_path.name,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Не найден файл генерации '{gen_ref}', на который ссылается {eval_file.as_posix()}"
    )


def hydrate_generation_dialogs(
    gen_config: Dict[str, Any],
    raw_results: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Подгружает dialog из датасета по dialog_id для передачи в судью (если dialog не встроен в запись)."""
    needs_dataset = any(not r.get("dialog") for r in raw_results)
    dataset: Optional[List[List[Dict[str, str]]]] = None
    if needs_dataset:
        dataset_name = gen_config.get("dataset") or gen_config.get("dataset_name")
        if not dataset_name:
            raise ValueError("В файле генерации отсутствует поле config.dataset для восстановления промптов")
        if not str(dataset_name).lower().endswith(".json"):
            dataset_name = f"{dataset_name}.json"
        dataset = load_dataset(str(dataset_name))

    hydrated: List[Dict[str, Any]] = []
    for idx, entry in enumerate(raw_results):
        did = int(entry.get("dialog_id", idx))
        dialog = entry.get("dialog")
        if not dialog:
            if dataset is None or did < 0 or did >= len(dataset):
                raise ValueError(f"dialog_id={did} выходит за пределы датасета (len={len(dataset or [])})")
            dialog = dataset[did]
        item: Dict[str, Any] = {
            "dialog_id": did,
            "dialog": dialog,
            "answer": entry.get("answer"),
            "splitted_answer": ensure_splitted_answer(entry),
            "tokens": int(entry.get("tokens") if entry.get("tokens") is not None else (count_tokens(entry["answer"]) if entry.get("answer") else 0)),
            "error": entry.get("error"),
        }
        if entry.get("generation_metadata") is not None:
            item["generation_metadata"] = entry["generation_metadata"]
        hydrated.append(item)

    hydrated.sort(key=lambda r: r["dialog_id"])
    return hydrated


def load_generation_for_evaluation(
    source_file: Path,
    logs_dir: Path,
    materialize_legacy: bool = True,
) -> Tuple[str, Path, Dict[str, Any], List[Dict[str, Any]]]:
    """Загружает генерацию для оценки судьёй.

    Принимает:
    - файл генерации (`kind == "generation"`)
    - файл оценки (`kind == "evaluation"`) — автоматически переходит к его `generation_file`
    - старый монолитный JSON-лог — извлекает ответы (и при `materialize_legacy=True` сохраняет
      нормализованный файл генерации в `logs_v2/generations/`, чтобы ссылка всегда была валидной).

    Возвращает: `(generation_id, generation_path, gen_config, hydrated_answer_results)`.
    """
    data = json.loads(source_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError(f"Файл {source_file.as_posix()} не является валидным JSON-логом RuQualBench v2")

    kind = data.get("kind")
    if kind == "evaluation":
        gen_ref = data.get("generation_file")
        if not gen_ref:
            raise ValueError(f"В файле оценки {source_file.as_posix()} отсутствует generation_file")
        gen_path = _resolve_generation_path(gen_ref, source_file, logs_dir)
        return load_generation_for_evaluation(gen_path, logs_dir, materialize_legacy=materialize_legacy)

    if kind == "generation":
        gen_id = data.get("generation_id") or source_file.stem
        gen_config = dict(data.get("config") or {})
        hydrated = hydrate_generation_dialogs(gen_config, data["results"])
        return gen_id, source_file, gen_config, hydrated

    # Legacy monolithic log fallback (например, файлы из exp/)
    src_cfg = dict(data.get("config") or {})
    dataset_ref = src_cfg.get("dataset") or "datasets/v2_lite.json"
    model_name = src_cfg.get("model") or source_file.stem
    ts = src_cfg.get("timestamp") or "imported"
    gen_num = int(src_cfg.get("run_number") or 1)
    gen_id = build_generation_id(
        model_name=model_name,
        timestamp=ts,
        gen_number=gen_num,
        dataset_path=dataset_ref,
        verbose_name=src_cfg.get("verbose_name"),
    )
    gen_config: Dict[str, Any] = {
        "dataset": dataset_ref,
        "dataset_name": dataset_stem(dataset_ref),
        "model": model_name,
        "timestamp": ts,
        "gen_number": gen_num,
        "total_gens": int(src_cfg.get("total_runs") or 1),
        "imported_from": source_file.as_posix(),
    }
    for opt_key in ("verbose_name", "test_provider", "providers_file", "test_transport", "test_max_workers", "test_max_tokens", "test_temperature", "extra_body", "sampling"):
        if src_cfg.get(opt_key) is not None:
            gen_config[opt_key] = src_cfg[opt_key]

    raw_results = data["results"]
    if materialize_legacy:
        target_path = generations_dir(logs_dir) / f"{gen_id}.json"
        if not target_path.exists():
            gen_path = save_generation_file(logs_dir, gen_id, gen_config, raw_results)
        else:
            gen_path = target_path
    else:
        gen_path = source_file

    hydrated = hydrate_generation_dialogs(gen_config, raw_results)
    return gen_id, gen_path, gen_config, hydrated


def resolve_input_files(raw_items: Iterable[str], logs_dir: Path) -> List[Path]:
    """Разбирает аргументы файлов/глобов/списков через запятую (включая короткие имена в logs_v2/generations)."""
    tokens: List[str] = []
    for item in raw_items:
        for part in item.split(","):
            stripped = part.strip()
            if stripped:
                tokens.append(stripped)

    if not tokens:
        raise ValueError("Нужно указать хотя бы один файл генерации или оценки")

    resolved: List[Path] = []
    seen: set[Path] = set()
    for token in tokens:
        if any(ch in token for ch in ("*", "?", "[")):
            matches = sorted(Path(m) for m in glob.glob(token) if Path(m).is_file())
            if not matches:
                matches = sorted(generations_dir(logs_dir).glob(token))
            if not matches:
                raise FileNotFoundError(f"По шаблону '{token}' файлы не найдены")
            for m in matches:
                rm = m.resolve()
                if rm not in seen:
                    seen.add(rm)
                    resolved.append(m)
            continue

        req = Path(token)
        candidates = [req] if req.is_absolute() else [
            req,
            generations_dir(logs_dir) / req,
            evaluations_dir(logs_dir) / req,
            logs_dir / req,
        ]
        for cand in candidates:
            if cand.exists() and cand.is_file():
                rc = cand.resolve()
                if rc not in seen:
                    seen.add(rc)
                    resolved.append(cand)
                break
        else:
            raise FileNotFoundError(f"Файл не найден: {token}")

    return resolved


def find_max_eval_run_for_timestamp(timestamp: str, logs_dir: Path) -> int:
    """Находит максимальный run_number в logs_v2/evaluations/ для заданного timestamp оценки."""
    ev_dir = evaluations_dir(logs_dir)
    if not ev_dir.exists():
        raise ValueError(f"Не найдено оценок с timestamp {timestamp}")
    pattern = re.compile(rf"__{re.escape(timestamp)}_run_(\d+)\.json$")
    run_numbers: List[int] = []
    for f in ev_dir.glob(f"*__{timestamp}_run_*.json"):
        m = pattern.search(f.name)
        if m:
            run_numbers.append(int(m.group(1)))
    if not run_numbers:
        raise ValueError(f"Не найдено оценок с timestamp {timestamp}")
    return max(run_numbers)


def find_existing_series(timestamp: str, logs_dir: Path) -> Tuple[int, Dict[str, Any], Optional[Path]]:
    """Находит существующую серию прогонов в logs_v2/evaluations/ по timestamp для --continue."""
    ev_dir = evaluations_dir(logs_dir)
    pattern = re.compile(rf"__{re.escape(timestamp)}_run_(\d+)\.json$")
    matched: List[Tuple[int, Path]] = []
    if ev_dir.exists():
        for f in ev_dir.glob(f"*__{timestamp}_run_*.json"):
            m = pattern.search(f.name)
            if m:
                matched.append((int(m.group(1)), f))

    if not matched:
        raise ValueError(f"Не найдено оценок с timestamp {timestamp} в {ev_dir.as_posix()}")

    matched.sort(key=lambda pair: pair[0])
    max_run = matched[-1][0]
    first_file = matched[0][1]
    first_data = json.loads(first_file.read_text(encoding="utf-8"))
    cfg = dict(first_data.get("config") or {})
    gen_ref = first_data.get("generation_file")
    gen_path = _resolve_generation_path(gen_ref, first_file, logs_dir) if gen_ref else None
    return max_run, cfg, gen_path
