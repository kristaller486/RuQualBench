import hashlib
import json
import logging
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_PRIMARY_VARIANT_PRIORITY = {
    "bf16": 0,
    "fp16": 1,
    "f16": 2,
    "fp32": 3,
    "default": 4,
}


def _normalize_variant(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    return cleaned or None


def _slugify_variant(label: Optional[str]) -> str:
    if not label:
        return "default"
    slug = re.sub(r"[^\w.-]+", "-", label.strip(), flags=re.UNICODE).strip(".-_").lower()
    return slug or "variant"

# Типы ошибок V2
ERROR_TYPES = [
    "incorrect_agreement",
    "other_language_insert",
    "syntax",
    "calque",
    "made_up_words",
    "lexical",
    "spelling",
    "punctuation",
    "wrong_capitalization",
    "tautology",
    "grammatical_gender_change",
    "other",
]


def _model_id(config: Dict[str, Any]) -> str:
    """Генерирует стабильный ID модели из конфига."""
    key = config.get("verbose_name") or config.get("model", "unknown")
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _display_name(config: Dict[str, Any]) -> str:
    return config.get("verbose_name") or config.get("model", "Unknown")


def _calc_se(values: List[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    return statistics.stdev(values) / (len(values) ** 0.5)


def _get_mistakes_list(result: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Извлекает список ошибок из результата V2."""
    mistakes = result.get("mistakes", [])
    if isinstance(mistakes, list):
        return mistakes
    return []


def _count_errors_by_type(results: List[Dict[str, Any]]) -> Dict[str, int]:
    """Подсчитывает количество ошибок каждого типа по всем результатам."""
    counts: Dict[str, int] = {t: 0 for t in ERROR_TYPES}
    for r in results:
        for m in _get_mistakes_list(r):
            err_type = m.get("type", "other")
            if err_type in counts:
                counts[err_type] += 1
            else:
                counts["other"] += 1
    return counts


def _count_errors_by_type_and_level(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """Подсчитывает ошибки по типам и уровням."""
    counts: Dict[str, Dict[str, int]] = {}
    for t in ERROR_TYPES:
        counts[t] = {"1": 0, "2": 0, "3": 0}
    for r in results:
        for m in _get_mistakes_list(r):
            err_type = m.get("type", "other")
            level = str(m.get("level", 1))
            if err_type not in counts:
                err_type = "other"
            if level in counts[err_type]:
                counts[err_type][level] += 1
    return counts


def _is_v2_log(results: List[Dict[str, Any]]) -> bool:
    """Проверяет, что лог в V2-формате (mistakes — список объектов с position/level/type)."""
    for r in results:
        m = r.get("mistakes")
        if isinstance(m, list) and len(m) > 0:
            return isinstance(m[0], dict) and "position" in m[0]
        if isinstance(m, int):
            return False
    return True


def _resolve_dataset_dialogs(
    dataset_ref: str,
    logs_dir: Optional[Path],
    repo_path: Optional[Path],
    cache: Dict[str, Optional[List[Any]]],
) -> Optional[List[Any]]:
    """Загружает и кэширует диалоги датасета по ссылке из config.dataset."""
    if not dataset_ref:
        return None
    ref_str = str(dataset_ref)
    if not ref_str.lower().endswith(".json"):
        ref_str = f"{ref_str}.json"
    if ref_str in cache:
        return cache[ref_str]

    ref_path = Path(ref_str)
    fname = ref_path.name
    candidates: List[Path] = []
    if ref_path.is_absolute():
        candidates.append(ref_path)
    else:
        if repo_path is not None:
            candidates.extend([repo_path / ref_path, repo_path / "datasets" / fname])
        if logs_dir is not None:
            parent = logs_dir.parent
            candidates.extend([parent / ref_path, parent / "datasets" / fname])
        candidates.extend([ref_path, Path("datasets") / fname])

    loaded: Optional[List[Any]] = None
    for cand in candidates:
        if cand.exists() and cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    loaded = raw
                    break
            except Exception as exc:
                logger.warning("Не удалось прочитать датасет %s: %s", cand, exc)

    cache[ref_str] = loaded
    return loaded


def _load_generation_cached(
    gen_ref: str,
    eval_file: Path,
    logs_dir: Optional[Path],
    cache: Dict[str, Optional[Dict[str, Any]]],
) -> Optional[Dict[str, Any]]:
    """Загружает и кэширует файл генерации, на который ссылается оценка."""
    ref_path = Path(gen_ref)
    candidates: List[Path] = []
    if ref_path.is_absolute():
        candidates.append(ref_path)
    else:
        if logs_dir is not None:
            candidates.extend([logs_dir / ref_path, logs_dir / "generations" / ref_path.name])
        candidates.extend([
            eval_file.parent.parent / ref_path,
            eval_file.parent.parent / "generations" / ref_path.name,
        ])

    resolved: Optional[Path] = None
    for cand in candidates:
        if cand.exists() and cand.is_file():
            resolved = cand.resolve()
            break

    if resolved is None:
        logger.warning("Не найден файл генерации '%s' для оценки %s", gen_ref, eval_file.name)
        return None

    cache_key = str(resolved)
    if cache_key in cache:
        return cache[cache_key]

    try:
        gen_data = json.loads(resolved.read_text(encoding="utf-8"))
        by_did: Dict[int, Dict[str, Any]] = {}
        for idx, entry in enumerate(gen_data.get("results", [])):
            did = int(entry.get("dialog_id", idx))
            by_did[did] = entry
        parsed_gen: Optional[Dict[str, Any]] = {
            "generation_id": gen_data.get("generation_id") or resolved.stem,
            "config": dict(gen_data.get("config") or {}),
            "by_dialog_id": by_did,
        }
    except Exception as exc:
        logger.warning("Ошибка чтения генерации %s: %s", resolved, exc)
        parsed_gen = None

    cache[cache_key] = parsed_gen
    return parsed_gen


def _hydrate_split_evaluation(
    data: Dict[str, Any],
    filepath: Path,
    logs_dir: Optional[Path],
    repo_path: Optional[Path],
    gen_cache: Dict[str, Optional[Dict[str, Any]]],
    dataset_cache: Dict[str, Optional[List[Any]]],
) -> Optional[tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    """Объединяет evaluation + generation + dataset dialogs в единый список results для API."""
    gen_ref = data.get("generation_file")
    if not gen_ref:
        logger.warning("В файле оценки %s отсутствует generation_file", filepath.name)
        return None

    gen_bundle = _load_generation_cached(gen_ref, filepath, logs_dir, gen_cache)
    if gen_bundle is None:
        return None

    merged_config = dict(gen_bundle["config"])
    merged_config.update(data.get("config") or {})

    dataset_dialogs = _resolve_dataset_dialogs(
        merged_config.get("dataset") or merged_config.get("dataset_name") or "",
        logs_dir=logs_dir,
        repo_path=repo_path,
        cache=dataset_cache,
    )

    by_did = gen_bundle["by_dialog_id"]
    joined_results: List[Dict[str, Any]] = []
    for idx, ev_entry in enumerate(data.get("results", [])):
        did = int(ev_entry.get("dialog_id", idx))
        gen_entry = by_did.get(did, {})
        dialog = gen_entry.get("dialog") or ev_entry.get("dialog")
        if not dialog and dataset_dialogs is not None and 0 <= did < len(dataset_dialogs):
            dialog = dataset_dialogs[did]

        item: Dict[str, Any] = {
            "dialog_id": did,
            "dialog": dialog or [],
            "answer": gen_entry.get("answer") or "",
            "splitted_answer": gen_entry.get("splitted_answer") or ev_entry.get("splitted_answer") or "",
            "tokens": int(gen_entry.get("tokens") or 0),
            "error": gen_entry.get("error"),
            "mistakes": ev_entry.get("mistakes", []),
            "mistakes_count": ev_entry.get("mistakes_count", {"1": 0, "2": 0, "3": 0}),
            "judge_error": ev_entry.get("judge_error"),
        }
        if gen_entry.get("generation_metadata") is not None:
            item["generation_metadata"] = gen_entry["generation_metadata"]
        if ev_entry.get("judge_passes_meta") is not None:
            item["judge_passes_meta"] = ev_entry["judge_passes_meta"]
        joined_results.append(item)

    joined_results.sort(key=lambda r: r["dialog_id"])
    return merged_config, joined_results


def parse_single_log(
    filepath: Path,
    *,
    logs_dir: Optional[Path] = None,
    repo_path: Optional[Path] = None,
    gen_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    dataset_cache: Optional[Dict[str, Optional[List[Any]]]] = None,
) -> Optional[Dict[str, Any]]:
    """Парсит один JSON-файл оценки V2 (поддерживает раздельный формат schema v2 и legacy-монолит)."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None

    if not isinstance(data, dict):
        return None

    kind = data.get("kind")
    if kind == "generation":
        # Файл генерации без оценки судьи не является прогоном лидерборда
        return None

    summary = data.get("summary", {})
    if kind == "evaluation":
        hydrated = _hydrate_split_evaluation(
            data,
            filepath,
            logs_dir=logs_dir,
            repo_path=repo_path,
            gen_cache=gen_cache if gen_cache is not None else {},
            dataset_cache=dataset_cache if dataset_cache is not None else {},
        )
        if hydrated is None:
            return None
        config, results = hydrated
        rel_file = f"evaluations/{filepath.name}" if filepath.parent.name == "evaluations" else filepath.name
    else:
        config = data.get("config", {})
        results = data.get("results", [])
        rel_file = filepath.name

    if not config or not results:
        return None

    if not _is_v2_log(results):
        return None

    valid_results = [
        r for r in results
        if r.get("error") is None and r.get("judge_error") is None
    ]

    total_tokens = summary.get("total_tokens", 0)
    if total_tokens == 0:
        total_tokens = sum(r.get("tokens", 0) for r in valid_results)

    level_3 = sum(r.get("mistakes_count", {}).get("3", 0) for r in valid_results)
    level_2 = sum(r.get("mistakes_count", {}).get("2", 0) for r in valid_results)
    level_1 = sum(r.get("mistakes_count", {}).get("1", 0) for r in valid_results)

    l3_per_1k = (level_3 / total_tokens * 1000) if total_tokens > 0 else 0
    l2_per_1k = (level_2 / total_tokens * 1000) if total_tokens > 0 else 0
    l1_per_1k = (level_1 / total_tokens * 1000) if total_tokens > 0 else 0
    weighted_per_1k = l3_per_1k * 2 + l2_per_1k + l1_per_1k * 0.5

    avg_tokens = total_tokens / len(valid_results) if valid_results else 0
    weighted_per_avg = weighted_per_1k * avg_tokens / 1000

    error_types = _count_errors_by_type(valid_results)
    error_types_by_level = _count_errors_by_type_and_level(valid_results)

    variant = _normalize_variant(config.get("variant"))
    is_primary_variant = bool(config.get("is_primary_variant", False))

    return {
        "model_id": _model_id(config),
        "display_name": _display_name(config),
        "original_model": config.get("model", ""),
        "variant": variant,
        "variant_id": _slugify_variant(variant),
        "variant_label": variant or "default",
        "is_primary_variant": is_primary_variant,
        "judge_model": config.get("judge_model", ""),
        "judge_profile": config.get("judge_profile"),
        "judge_mode": config.get("judge_mode"),
        "judge_temperature": config.get("judge_temperature"),
        "test_provider": config.get("test_provider"),
        "test_temperature": config.get("test_temperature"),
        "dataset": config.get("dataset", ""),
        "timestamp": config.get("timestamp", ""),
        "run_number": config.get("run_number", 1),
        "total_runs": config.get("total_runs", 1),
        "file": rel_file,
        "evaluation_id": data.get("evaluation_id"),
        "generation_id": data.get("generation_id"),
        "generation_file": data.get("generation_file"),
        "reasoning_trace_prefix": config.get("reasoning_trace_prefix"),
        "total_tokens": total_tokens,
        "avg_tokens": round(avg_tokens, 1),
        "total_dialogs": len(results),
        "successful_dialogs": len(valid_results),
        "level_3": level_3,
        "level_2": level_2,
        "level_1": level_1,
        "l3_per_1k": round(l3_per_1k, 4),
        "l2_per_1k": round(l2_per_1k, 4),
        "l1_per_1k": round(l1_per_1k, 4),
        "weighted_per_1k": round(weighted_per_1k, 4),
        "weighted_per_avg": round(weighted_per_avg, 4),
        "error_types": error_types,
        "error_types_by_level": error_types_by_level,
        "results": results,
    }


def aggregate_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Агрегирует несколько прогонов одной модели."""
    if len(runs) == 1:
        r = runs[0]
        return {
            "model_id": r["model_id"],
            "display_name": r["display_name"],
            "original_model": r["original_model"],
            "judge_model": r["judge_model"],
            "dataset": r["dataset"],
            "num_runs": 1,
            "l3_per_1k": r["l3_per_1k"],
            "l3_per_1k_se": None,
            "l2_per_1k": r["l2_per_1k"],
            "l2_per_1k_se": None,
            "l1_per_1k": r["l1_per_1k"],
            "l1_per_1k_se": None,
            "weighted_per_1k": r["weighted_per_1k"],
            "weighted_per_1k_se": None,
            "weighted_per_avg": r["weighted_per_avg"],
            "weighted_per_avg_se": None,
            "avg_tokens": r["avg_tokens"],
            "total_tokens": r["total_tokens"],
            "error_types": r["error_types"],
            "error_types_by_level": r["error_types_by_level"],
            "files": [r["file"]],
        }

    return {
        "model_id": runs[0]["model_id"],
        "display_name": runs[0]["display_name"],
        "original_model": runs[0]["original_model"],
        "judge_model": runs[0]["judge_model"],
        "dataset": runs[0]["dataset"],
        "num_runs": len(runs),
        "l3_per_1k": round(statistics.mean([r["l3_per_1k"] for r in runs]), 4),
        "l3_per_1k_se": round(_calc_se([r["l3_per_1k"] for r in runs]) or 0, 4),
        "l2_per_1k": round(statistics.mean([r["l2_per_1k"] for r in runs]), 4),
        "l2_per_1k_se": round(_calc_se([r["l2_per_1k"] for r in runs]) or 0, 4),
        "l1_per_1k": round(statistics.mean([r["l1_per_1k"] for r in runs]), 4),
        "l1_per_1k_se": round(_calc_se([r["l1_per_1k"] for r in runs]) or 0, 4),
        "weighted_per_1k": round(statistics.mean([r["weighted_per_1k"] for r in runs]), 4),
        "weighted_per_1k_se": round(_calc_se([r["weighted_per_1k"] for r in runs]) or 0, 4),
        "weighted_per_avg": round(statistics.mean([r["weighted_per_avg"] for r in runs]), 4),
        "weighted_per_avg_se": round(_calc_se([r["weighted_per_avg"] for r in runs]) or 0, 4),
        "avg_tokens": round(statistics.mean([r["avg_tokens"] for r in runs]), 1),
        "total_tokens": sum(r["total_tokens"] for r in runs),
        "error_types": _merge_error_types([r["error_types"] for r in runs]),
        "error_types_by_level": _merge_error_types_by_level([r["error_types_by_level"] for r in runs]),
        "files": [r["file"] for r in runs],
    }


def _merge_error_types(type_dicts: List[Dict[str, int]]) -> Dict[str, int]:
    """Суммирует ошибки по типам из нескольких прогонов."""
    merged: Dict[str, int] = {t: 0 for t in ERROR_TYPES}
    for d in type_dicts:
        for k, v in d.items():
            merged[k] = merged.get(k, 0) + v
    return merged


def _merge_error_types_by_level(dicts: List[Dict[str, Dict[str, int]]]) -> Dict[str, Dict[str, int]]:
    """Суммирует ошибки по типам и уровням."""
    merged: Dict[str, Dict[str, int]] = {}
    for t in ERROR_TYPES:
        merged[t] = {"1": 0, "2": 0, "3": 0}
    for d in dicts:
        for t, levels in d.items():
            if t not in merged:
                t = "other"
            for level, count in levels.items():
                merged[t][level] = merged[t].get(level, 0) + count
    return merged


def _select_primary_variant_id(grouped: List[Tuple[str, Optional[str], List[Dict[str, Any]]]]) -> str:
    """Выбирает базовый вариант модели для основной строки лидерборда."""
    # 1. Явный флаг is_primary_variant=True (при нескольких — самый свежий timestamp)
    explicit = [
        (max((str(r.get("timestamp") or "") for r in v_runs), default=""), idx, vid)
        for idx, (vid, _, v_runs) in enumerate(grouped)
        if any(bool(r.get("is_primary_variant")) for r in v_runs)
    ]
    if explicit:
        explicit.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        return explicit[0][2]

    # 2. Известные базовые имена (bf16 / fp16 / f16 / fp32 / default)
    heuristic = []
    for idx, (vid, raw_label, _) in enumerate(grouped):
        key = (raw_label or "default").strip().lower()
        if key in _PRIMARY_VARIANT_PRIORITY:
            heuristic.append((_PRIMARY_VARIANT_PRIORITY[key], idx, vid))
    if heuristic:
        heuristic.sort()
        return heuristic[0][2]

    # 3. Первый доступный вариант
    return grouped[0][0]


def aggregate_model_variants(runs: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Группирует прогоны одной модели по вариантам и агрегирует каждый вариант отдельно.

    Разные варианты (например, bf16 и unsloth Q4) никогда не смешиваются в одно среднее.
    Возвращает (entry_для_лидерборда, список_VariantSummary) и выставляет variant_id/variant_label
    на переданных словарях прогонов (гарантируя уникальность variant_id в рамках модели).
    """
    buckets: Dict[Optional[str], List[Dict[str, Any]]] = {}
    for run in runs:
        raw_variant = _normalize_variant(run.get("variant"))
        buckets.setdefault(raw_variant, []).append(run)

    used_ids: Dict[str, int] = {}
    grouped: List[Tuple[str, Optional[str], List[Dict[str, Any]]]] = []
    for raw_variant, v_runs in buckets.items():
        base_id = _slugify_variant(raw_variant)
        count = used_ids.get(base_id, 0) + 1
        used_ids[base_id] = count
        vid = base_id if count == 1 else f"{base_id}-{count}"
        label = raw_variant or "default"
        for r in v_runs:
            r["variant_id"] = vid
            r["variant_label"] = label
        grouped.append((vid, raw_variant, v_runs))

    primary_id = _select_primary_variant_id(grouped)

    variants: List[Dict[str, Any]] = []
    primary_agg: Optional[Dict[str, Any]] = None
    primary_label = "default"

    for vid, raw_variant, v_runs in grouped:
        agg = aggregate_runs(v_runs)
        label = raw_variant or "default"
        is_primary = vid == primary_id
        latest = max(v_runs, key=lambda r: str(r.get("timestamp") or ""))
        summary = {
            "variant_id": vid,
            "label": label,
            "is_primary": is_primary,
            "original_model": agg["original_model"],
            "judge_model": agg["judge_model"],
            "dataset": agg["dataset"],
            "num_runs": agg["num_runs"],
            "l3_per_1k": agg["l3_per_1k"],
            "l3_per_1k_se": agg["l3_per_1k_se"],
            "l2_per_1k": agg["l2_per_1k"],
            "l2_per_1k_se": agg["l2_per_1k_se"],
            "l1_per_1k": agg["l1_per_1k"],
            "l1_per_1k_se": agg["l1_per_1k_se"],
            "weighted_per_1k": agg["weighted_per_1k"],
            "weighted_per_1k_se": agg["weighted_per_1k_se"],
            "weighted_per_avg": agg["weighted_per_avg"],
            "weighted_per_avg_se": agg["weighted_per_avg_se"],
            "avg_tokens": agg["avg_tokens"],
            "total_tokens": agg["total_tokens"],
            "error_types": agg["error_types"],
            "error_types_by_level": agg["error_types_by_level"],
            "files": agg["files"],
            "test_provider": latest.get("test_provider"),
            "test_temperature": latest.get("test_temperature"),
        }
        variants.append(summary)
        if is_primary:
            primary_agg = agg
            primary_label = label

    variants.sort(key=lambda v: (not v["is_primary"], v["weighted_per_1k"], v["label"].lower()))

    assert primary_agg is not None
    entry = {
        **primary_agg,
        "primary_variant_id": primary_id,
        "primary_variant_label": primary_label,
        "variants": variants,
    }
    return entry, variants


class LogStore:
    """Хранилище распарсенных логов V2 (logs_v2/evaluations/*.json + совместимость с logs_v2/*.json)."""

    def __init__(self, logs_dir: Path, repo_path: Optional[Path] = None):
        self.logs_dir = logs_dir
        self.repo_path = repo_path
        self._runs: Dict[str, List[Dict[str, Any]]] = {}
        self._leaderboard: List[Dict[str, Any]] = []
        self._entries_by_model: Dict[str, Dict[str, Any]] = {}
        self._model_names: Dict[str, str] = {}

    def reload(self):
        """Перечитывает все оценки из logs_v2/evaluations/ (и опционально legacy logs_v2/*.json)."""
        runs_by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        model_names: Dict[str, str] = {}
        gen_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        dataset_cache: Dict[str, Optional[List[Any]]] = {}

        candidate_files: List[Path] = []
        eval_dir = self.logs_dir / "evaluations"
        if eval_dir.exists() and eval_dir.is_dir():
            candidate_files.extend(sorted(eval_dir.glob("*.json")))
        if self.logs_dir.exists() and self.logs_dir.is_dir():
            candidate_files.extend(sorted(self.logs_dir.glob("*.json")))

        for filepath in candidate_files:
            parsed = parse_single_log(
                filepath,
                logs_dir=self.logs_dir,
                repo_path=self.repo_path,
                gen_cache=gen_cache,
                dataset_cache=dataset_cache,
            )
            if parsed:
                mid = parsed["model_id"]
                runs_by_model[mid].append(parsed)
                model_names[mid] = parsed["display_name"]

        self._runs = dict(runs_by_model)
        self._model_names = model_names

        entries_by_model: Dict[str, Dict[str, Any]] = {}
        leaderboard: List[Dict[str, Any]] = []
        for mid, runs in self._runs.items():
            entry, _ = aggregate_model_variants(runs)
            entries_by_model[mid] = entry
            leaderboard.append(entry)

        leaderboard.sort(key=lambda x: x["weighted_per_1k"])
        self._entries_by_model = entries_by_model
        self._leaderboard = leaderboard

    def get_leaderboard(self) -> List[Dict[str, Any]]:
        return self._leaderboard

    def get_model_entry(self, model_id: str) -> Optional[Dict[str, Any]]:
        return self._entries_by_model.get(model_id)

    def get_model_ids(self) -> List[str]:
        return list(self._runs.keys())

    def get_model_runs(self, model_id: str) -> List[Dict[str, Any]]:
        return self._runs.get(model_id, [])

    def get_model_name(self, model_id: str) -> str:
        return self._model_names.get(model_id, "Unknown")
