"""Export static leaderboard and lazy per-model trace bundles for Hugging Face Static Space + Dataset.

Outputs:
  1. Space data dir (tiny, ~300 KB total -> goes into HF Space `data/`):
       - leaderboard.json  (ranked summary table with tags from models_meta.json)
       - dataset.json      (shared dataset dialogs keyed by dataset stem, e.g. "v2_lite")
  2. Results dataset dir (~32 MB gzipped -> goes into HF Dataset `results/`):
       - results/<model_id>/summary.json        (ModelResults metadata + runs summary)
       - results/<model_id>/run_<idx>.json.gz   (deterministic gzip, mtime=0, deduped answers + error traces)
       - results/manifest.json                  (model/run inventory for diagnostics)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.backend.services.log_parser import LogStore, aggregate_model_variants


def _load_meta(meta_path: Path) -> Dict[str, Any]:
    if not meta_path.exists():
        return {"default_enabled": True, "judge_display_map": {}, "tag_types": [], "models": {}}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _map_judge(value: Optional[str], judge_map: Dict[str, str]) -> Optional[str]:
    if not value:
        return value
    cleaned = str(value).strip()
    return judge_map.get(cleaned, cleaned)


def _normalize_entry_display(
    entry: Dict[str, Any],
    model_meta: Dict[str, Any],
    judge_map: Dict[str, str],
) -> Dict[str, Any]:
    out = dict(entry)
    orig_override = model_meta.get("display_original_model")
    if orig_override:
        out["original_model"] = orig_override
    out["judge_model"] = _map_judge(out.get("judge_model"), judge_map) or out.get("judge_model")

    variants = []
    for v in out.get("variants") or []:
        vc = dict(v)
        if orig_override:
            vc["original_model"] = orig_override
        vc["judge_model"] = _map_judge(vc.get("judge_model"), judge_map) or vc.get("judge_model")
        variants.append(vc)
    if variants:
        out["variants"] = variants
    return out


def _dump_compact_json(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _dump_deterministic_gz(obj: Any) -> bytes:
    raw = _dump_compact_json(obj)
    return gzip.compress(raw, compresslevel=9, mtime=0)


def _dataset_key(dataset_ref: str) -> str:
    p = Path(str(dataset_ref or "v2_lite"))
    return p.stem if p.suffix.lower() == ".json" else p.name


def export_static(
    *,
    logs_dir: Path,
    meta_path: Path,
    space_data_dir: Path,
    results_dir: Path,
    clean: bool = True,
) -> Dict[str, Any]:
    meta = _load_meta(meta_path)
    default_enabled = bool(meta.get("default_enabled", True))
    judge_map: Dict[str, str] = dict(meta.get("judge_display_map") or {})
    models_meta: Dict[str, Dict[str, Any]] = dict(meta.get("models") or {})

    store = LogStore(logs_dir, repo_path=ROOT)
    store.reload()

    raw_leaderboard = store.get_leaderboard()

    if clean:
        if space_data_dir.exists():
            shutil.rmtree(space_data_dir)
        if results_dir.exists():
            shutil.rmtree(results_dir)
    space_data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    leaderboard_out: List[Dict[str, Any]] = []
    datasets_out: Dict[str, List[Any]] = {}
    manifest_models: Dict[str, Any] = {}
    total_runs_exported = 0
    total_results_bytes = 0

    rank = 0
    for entry in raw_leaderboard:
        mid = entry["model_id"]
        dname = entry["display_name"]
        m_meta = models_meta.get(dname) or models_meta.get(mid) or {}
        enabled = bool(m_meta.get("enabled", default_enabled))
        if not enabled:
            continue

        tags = {
            str(k): str(v)
            for k, v in (m_meta.get("tags") or {}).items()
            if v is not None and str(v).strip() != ""
        }

        rank += 1
        norm_entry = _normalize_entry_display(entry, m_meta, judge_map)
        norm_entry["rank"] = rank
        norm_entry["tags"] = tags
        leaderboard_out.append(norm_entry)

        # Export per-model summary + gzipped per-run traces
        runs = store.get_model_runs(mid)
        if not runs:
            continue

        orig_override = m_meta.get("display_original_model")
        model_dir = results_dir / mid
        model_dir.mkdir(parents=True, exist_ok=True)

        # Normalize run judge labels so ViewerPage groups runs of the same judge cleanly
        norm_runs = []
        for run in runs:
            rc = dict(run)
            if orig_override:
                rc["original_model"] = orig_override
            rc["judge_model"] = _map_judge(rc.get("judge_model"), judge_map) or rc.get("judge_model")
            if rc.get("judge_profile"):
                rc["judge_profile"] = _map_judge(rc.get("judge_profile"), judge_map)
            norm_runs.append(rc)

        aggregated, variants = aggregate_model_variants(norm_runs)
        if orig_override:
            aggregated["original_model"] = orig_override
            for v in variants:
                v["original_model"] = orig_override

        runs_summary: List[Dict[str, Any]] = []
        run_hashes: List[str] = []

        for i, run in enumerate(norm_runs):
            ds_key = _dataset_key(run.get("dataset", "v2_lite"))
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
                "has_reasoning": False,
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

            # Collect shared dataset dialogs once per dataset key
            if ds_key not in datasets_out:
                ds_dialogs: Dict[int, Any] = {}
                for item in run["results"]:
                    did = int(item.get("dialog_id", 0))
                    dlg = item.get("dialog") or []
                    if dlg:
                        ds_dialogs[did] = dlg
                if ds_dialogs:
                    max_did = max(ds_dialogs.keys())
                    datasets_out[ds_key] = [ds_dialogs.get(k, []) for k in range(max_did + 1)]

            compact_results: List[Dict[str, Any]] = []
            for item in run["results"]:
                splitted = item.get("splitted_answer") or ""
                norm_mistakes = []
                for m in item.get("mistakes") or []:
                    if not isinstance(m, dict):
                        continue
                    mc = dict(m)
                    pos = mc.get("position")
                    if isinstance(pos, int):
                        mc["position"] = [pos]
                    elif isinstance(pos, list):
                        mc["position"] = [int(x) for x in pos if isinstance(x, (int, float)) or (isinstance(x, str) and x.isdigit())]
                    else:
                        mc["position"] = []
                    norm_mistakes.append(mc)
                rec: Dict[str, Any] = {
                    "dialog_id": item.get("dialog_id"),
                    "tokens": item.get("tokens", 0),
                    "error": item.get("error"),
                    "mistakes": norm_mistakes,
                    "mistakes_count": item.get("mistakes_count", {}),
                    "splitted_answer": splitted,
                }
                # Only keep raw `answer` when splitted_answer is empty (e.g. failed/cycle dialogs)
                if not splitted and item.get("answer"):
                    rec["answer"] = item["answer"]
                if item.get("judge_error"):
                    rec["judge_error"] = item["judge_error"]
                if item.get("generation_metadata") is not None:
                    rec["generation_metadata"] = item["generation_metadata"]
                if item.get("judge_passes_meta") is not None:
                    rec["judge_passes_meta"] = item["judge_passes_meta"]
                compact_results.append(rec)

            run_payload = {
                "model_id": mid,
                "display_name": dname,
                "run_index": i,
                "file": run["file"],
                "evaluation_id": run.get("evaluation_id"),
                "generation_id": run.get("generation_id"),
                "generation_file": run.get("generation_file"),
                "timestamp": run["timestamp"],
                "dataset": run["dataset"],
                "dataset_key": ds_key,
                "variant_id": run.get("variant_id", "default"),
                "variant_label": run.get("variant_label", "default"),
                "is_primary_variant": bool(run.get("is_primary_variant", False)),
                "judge_model": run["judge_model"],
                "judge_profile": run.get("judge_profile"),
                "judge_mode": run.get("judge_mode"),
                "has_reasoning": False,
                "results": compact_results,
            }
            gz_bytes = _dump_deterministic_gz(run_payload)
            run_path = model_dir / f"run_{i}.json.gz"
            run_path.write_bytes(gz_bytes)
            total_results_bytes += len(gz_bytes)
            total_runs_exported += 1
            run_hashes.append(hashlib.sha256(gz_bytes).hexdigest()[:12])

        summary_payload = {
            "model_id": mid,
            "display_name": dname,
            "tags": tags,
            "primary_variant_id": aggregated["primary_variant_id"],
            "primary_variant_label": aggregated["primary_variant_label"],
            "variants": variants,
            "aggregated": aggregated,
            "runs": runs_summary,
        }
        summary_bytes = _dump_compact_json(summary_payload)
        (model_dir / "summary.json").write_bytes(summary_bytes)
        total_results_bytes += len(summary_bytes)

        manifest_models[mid] = {
            "display_name": dname,
            "num_runs": len(norm_runs),
            "run_hashes": run_hashes,
        }

    # Fallback: ensure v2_lite.json is present if datasets_out was empty
    if not datasets_out:
        v2_lite = ROOT / "datasets" / "v2_lite.json"
        if v2_lite.exists():
            datasets_out["v2_lite"] = json.loads(v2_lite.read_text(encoding="utf-8"))

    lb_bytes = _dump_compact_json(leaderboard_out)
    ds_payload = {"default": "v2_lite" if "v2_lite" in datasets_out else next(iter(datasets_out), ""), "datasets": datasets_out}
    ds_bytes = _dump_compact_json(ds_payload)

    (space_data_dir / "leaderboard.json").write_bytes(lb_bytes)
    (space_data_dir / "dataset.json").write_bytes(ds_bytes)

    manifest_payload = {
        "models_count": len(leaderboard_out),
        "runs_count": total_runs_exported,
        "models": manifest_models,
    }
    (results_dir / "manifest.json").write_bytes(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2).encode("utf-8")
    )

    stats = {
        "models_exported": len(leaderboard_out),
        "runs_exported": total_runs_exported,
        "leaderboard_kb": round(len(lb_bytes) / 1024, 1),
        "dataset_kb": round(len(ds_bytes) / 1024, 1),
        "results_mb": round(total_results_bytes / (1024 * 1024), 2),
        "space_data_dir": str(space_data_dir),
        "results_dir": str(results_dir),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RuQualBench V2 static leaderboard + gzipped traces")
    parser.add_argument("--logs-dir", type=Path, default=ROOT / "logs_v2")
    parser.add_argument("--meta", type=Path, default=ROOT / "models_meta.json")
    parser.add_argument("--space-data-dir", type=Path, default=ROOT / "dist_static" / "space" / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "dist_static" / "dataset" / "results")
    parser.add_argument("--no-clean", action="store_true", help="Do not wipe output directories before writing")
    args = parser.parse_args()

    stats = export_static(
        logs_dir=args.logs_dir,
        meta_path=args.meta,
        space_data_dir=args.space_data_dir,
        results_dir=args.results_dir,
        clean=not args.no_clean,
    )
    print(
        f"[export] Exported {stats['models_exported']} models / {stats['runs_exported']} runs | "
        f"space: leaderboard={stats['leaderboard_kb']} KB, dataset={stats['dataset_kb']} KB | "
        f"dataset: results={stats['results_mb']} MB"
    )


if __name__ == "__main__":
    main()
