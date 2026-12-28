import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Request, HTTPException

router = APIRouter(prefix="/api/results", tags=["results"])

_PASS_ORDER = {
    "single": (0, "Single"),
    "pass1": (1, "Pass 1a"),
    "pass1b_taut_agree": (2, "Pass 1b"),
    "pass1b_proofreader": (2, "Pass 1b (Proofreader)"),
    "pass1c_editor": (3, "Pass 1c (Editor)"),
    "verifier": (4, "Verifier"),
}


def _get_reasoning_dir(request: Request) -> Optional[Path]:
    settings = getattr(request.app.state, "settings", None)
    rdir = getattr(settings, "reasoning_dir", None)
    if not rdir:
        return None
    try:
        base = Path(rdir).resolve()
    except OSError:
        return None
    return base if base.is_dir() else None


def _safe_trace_prefix(run: Dict[str, Any]) -> Optional[str]:
    raw = run.get("reasoning_trace_prefix") or run.get("evaluation_id")
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace("/", "_").replace("\\", "_")
    if not cleaned or ".." in cleaned:
        return None
    return cleaned


def _run_has_reasoning(reasoning_dir: Optional[Path], run: Dict[str, Any]) -> bool:
    if reasoning_dir is None:
        return False
    prefix = _safe_trace_prefix(run)
    if not prefix:
        return False
    pattern = f"{glob.escape(prefix)}__d*.txt"
    for cand in reasoning_dir.glob(pattern):
        try:
            resolved = cand.resolve()
            if resolved.is_file() and resolved.is_relative_to(reasoning_dir):
                return True
        except OSError:
            continue
    return False


def _find_dialog_reasoning_files(
    reasoning_dir: Path,
    run: Dict[str, Any],
    dialog_id: int,
) -> List[Tuple[str, str, Path]]:
    prefix = _safe_trace_prefix(run)
    if not prefix:
        return []

    label_candidates = [f"{prefix}__d{dialog_id:03d}__"]
    plain_label = f"{prefix}__d{dialog_id}__"
    if plain_label not in label_candidates:
        label_candidates.append(plain_label)

    found: Dict[str, Path] = {}
    for file_prefix in label_candidates:
        pattern = f"{glob.escape(file_prefix)}*.txt"
        for cand in reasoning_dir.glob(pattern):
            try:
                resolved = cand.resolve()
            except OSError:
                continue
            if not resolved.is_file() or not resolved.is_relative_to(reasoning_dir):
                continue
            name = resolved.name
            if not name.startswith(file_prefix) or not name.endswith(".txt"):
                continue
            pass_key = name[len(file_prefix):-4]
            if pass_key and pass_key not in found:
                found[pass_key] = resolved

    items: List[Tuple[int, str, str, Path]] = []
    for pass_key, path in found.items():
        order, label = _PASS_ORDER.get(pass_key, (99, pass_key))
        items.append((order, pass_key, label, path))
    items.sort(key=lambda x: (x[0], x[1]))
    return [(k, lbl, p) for _, k, lbl, p in items]


@router.get("/{model_id}")
async def get_model_results(model_id: str, request: Request) -> Dict[str, Any]:
    """Возвращает полные данные модели: метаданные + все прогоны с результатами."""
    log_store = request.app.state.log_store
    db = request.app.state.db

    runs = log_store.get_model_runs(model_id)
    if not runs:
        raise HTTPException(status_code=404, detail="Модель не найдена")

    tags = await db.get_model_tags(model_id)
    reasoning_dir = _get_reasoning_dir(request)

    from web.backend.services.log_parser import aggregate_model_variants
    aggregated, variants = aggregate_model_variants(runs)

    # Формируем ответ без вложенных results (чтобы не грузить всё сразу)
    runs_summary = []
    for i, run in enumerate(runs):
        runs_summary.append({
            "run_index": i,
            "file": run["file"],
            "timestamp": run["timestamp"],
            "run_number": run["run_number"],
            "dataset": run["dataset"],
            "variant_id": run.get("variant_id", "default"),
            "variant_label": run.get("variant_label", "default"),
            "is_primary_variant": bool(run.get("is_primary_variant", False)),
            "judge_model": run["judge_model"],
            "judge_profile": run.get("judge_profile"),
            "judge_mode": run.get("judge_mode"),
            "judge_temperature": run.get("judge_temperature"),
            "test_provider": run.get("test_provider"),
            "test_temperature": run.get("test_temperature"),
            "generation_id": run.get("generation_id"),
            "evaluation_id": run.get("evaluation_id"),
            "has_reasoning": _run_has_reasoning(reasoning_dir, run),
            "total_tokens": run["total_tokens"],
            "avg_tokens": run["avg_tokens"],
            "total_dialogs": run["total_dialogs"],
            "successful_dialogs": run["successful_dialogs"],
            "level_3": run["level_3"],
            "level_2": run["level_2"],
            "level_1": run["level_1"],
            "l3_per_1k": run["l3_per_1k"],
            "l2_per_1k": run["l2_per_1k"],
            "l1_per_1k": run["l1_per_1k"],
            "weighted_per_1k": run["weighted_per_1k"],
            "weighted_per_avg": run["weighted_per_avg"],
            "error_types": run["error_types"],
            "error_types_by_level": run["error_types_by_level"],
        })

    return {
        "model_id": model_id,
        "display_name": log_store.get_model_name(model_id),
        "tags": tags,
        "primary_variant_id": aggregated["primary_variant_id"],
        "primary_variant_label": aggregated["primary_variant_label"],
        "variants": variants,
        "aggregated": aggregated,
        "runs": runs_summary,
    }


@router.get("/{model_id}/run/{run_index}")
async def get_run_results(model_id: str, run_index: int, request: Request) -> Dict[str, Any]:
    """Возвращает полные результаты одного прогона (включая все ответы)."""
    log_store = request.app.state.log_store

    runs = log_store.get_model_runs(model_id)
    if not runs:
        raise HTTPException(status_code=404, detail="Модель не найдена")

    if run_index < 0 or run_index >= len(runs):
        raise HTTPException(status_code=404, detail="Прогон не найден")

    run = runs[run_index]
    reasoning_dir = _get_reasoning_dir(request)

    results = []
    for r in run["results"]:
        results.append({
            "dialog_id": r.get("dialog_id"),
            "dialog": r.get("dialog", []),
            "answer": r.get("answer", ""),
            "tokens": r.get("tokens", 0),
            "error": r.get("error"),
            "judge_error": r.get("judge_error"),
            "generation_metadata": r.get("generation_metadata"),
            "mistakes": r.get("mistakes", []),
            "mistakes_count": r.get("mistakes_count", {}),
            "splitted_answer": r.get("splitted_answer", ""),
            "judge_passes_meta": r.get("judge_passes_meta"),
        })

    return {
        "model_id": model_id,
        "display_name": log_store.get_model_name(model_id),
        "run_index": run_index,
        "file": run["file"],
        "evaluation_id": run.get("evaluation_id"),
        "generation_id": run.get("generation_id"),
        "generation_file": run.get("generation_file"),
        "timestamp": run["timestamp"],
        "dataset": run["dataset"],
        "variant_id": run.get("variant_id", "default"),
        "variant_label": run.get("variant_label", "default"),
        "is_primary_variant": bool(run.get("is_primary_variant", False)),
        "judge_model": run["judge_model"],
        "judge_profile": run.get("judge_profile"),
        "judge_mode": run.get("judge_mode"),
        "has_reasoning": _run_has_reasoning(reasoning_dir, run),
        "results": results,
    }


@router.get("/{model_id}/run/{run_index}/reasoning/{dialog_id}")
async def get_dialog_reasoning(
    model_id: str,
    run_index: int,
    dialog_id: int,
    request: Request,
) -> Dict[str, Any]:
    """Возвращает сохранённые рассуждения судьи (<think>) для одного диалога, если настроена REASONING_DIR."""
    if dialog_id < 0:
        raise HTTPException(status_code=400, detail="Некорректный dialog_id")

    reasoning_dir = _get_reasoning_dir(request)
    if reasoning_dir is None:
        raise HTTPException(status_code=404, detail="Рассуждения судьи недоступны")

    log_store = request.app.state.log_store
    runs = log_store.get_model_runs(model_id)
    if not runs:
        raise HTTPException(status_code=404, detail="Модель не найдена")
    if run_index < 0 or run_index >= len(runs):
        raise HTTPException(status_code=404, detail="Прогон не найден")

    run = runs[run_index]
    files = _find_dialog_reasoning_files(reasoning_dir, run, dialog_id)
    if not files:
        raise HTTPException(status_code=404, detail="Файлы рассуждений не найдены")

    meta_by_pass: Dict[str, Dict[str, Any]] = {}
    for entry in run.get("results", []):
        if entry.get("dialog_id") == dialog_id:
            for item in entry.get("judge_passes_meta") or []:
                if isinstance(item, dict) and item.get("pass"):
                    meta_by_pass[str(item["pass"])] = item
            break

    passes = []
    for pass_key, label, path in files:
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        passes.append({
            "key": pass_key,
            "label": label,
            "content": content,
            "meta": meta_by_pass.get(pass_key),
        })

    if not passes:
        raise HTTPException(status_code=404, detail="Файлы рассуждений не найдены")

    return {
        "dialog_id": dialog_id,
        "passes": passes,
    }


@router.get("/{model_id}/combined")
async def get_combined_results(model_id: str, request: Request) -> Dict[str, Any]:
    """Возвращает объединённые результаты по всем прогонам (для каждого dialog_id — все прогоны)."""
    log_store = request.app.state.log_store

    runs = log_store.get_model_runs(model_id)
    if not runs:
        raise HTTPException(status_code=404, detail="Модель не найдена")

    reasoning_dir = _get_reasoning_dir(request)

    # Группируем по dialog_id
    combined: Dict[int, List[Dict[str, Any]]] = {}
    for run_idx, run in enumerate(runs):
        has_reasoning = _run_has_reasoning(reasoning_dir, run)
        for r in run["results"]:
            did = r.get("dialog_id", 0)
            if did not in combined:
                combined[did] = []
            combined[did].append({
                "run_index": run_idx,
                "variant_id": run.get("variant_id", "default"),
                "variant_label": run.get("variant_label", "default"),
                "is_primary_variant": bool(run.get("is_primary_variant", False)),
                "generation_id": run.get("generation_id"),
                "evaluation_id": run.get("evaluation_id"),
                "judge_model": run.get("judge_model"),
                "judge_profile": run.get("judge_profile"),
                "has_reasoning": has_reasoning,
                "answer": r.get("answer", ""),
                "tokens": r.get("tokens", 0),
                "error": r.get("error"),
                "judge_error": r.get("judge_error"),
                "generation_metadata": r.get("generation_metadata"),
                "mistakes": r.get("mistakes", []),
                "mistakes_count": r.get("mistakes_count", {}),
                "splitted_answer": r.get("splitted_answer", ""),
                "judge_passes_meta": r.get("judge_passes_meta"),
            })

    # Промпты берём из первого прогона
    dialogs = {}
    for r in runs[0]["results"]:
        dialogs[r.get("dialog_id", 0)] = r.get("dialog", [])

    results = []
    for did in sorted(combined.keys()):
        results.append({
            "dialog_id": did,
            "dialog": dialogs.get(did, []),
            "runs": combined[did],
        })

    return {
        "model_id": model_id,
        "display_name": log_store.get_model_name(model_id),
        "num_runs": len(runs),
        "results": results,
    }
