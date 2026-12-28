"""Build and publish RuQualBench V2 Static Space + Results Dataset to Hugging Face.

Architecture:
  - HF Space (sdk: static, < 1 MB):
      index.html + assets/* + data/leaderboard.json + data/dataset.json
  - HF Dataset (private by default on creation, 100+ GB free):
      results/<model_id>/summary.json + run_<idx>.json.gz
      raw/logs_v2/{generations,evaluations}/*.json  (when --with-raw-logs is passed)

Examples:
  # Preview export locally without uploading anything:
  uv run python scripts/publish_hf.py --dry-run

  # Upload ONLY results + raw logs to private HF Dataset (does not touch live Space):
  uv run python scripts/publish_hf.py --dataset-only --with-raw-logs

  # Fast leaderboard update after adding new models (no Vite rebuild):
  uv run python scripts/publish_hf.py --data-only --with-raw-logs

  # Full release (build React UI + upload Dataset + upload Space):
  uv run python scripts/publish_hf.py --with-raw-logs
"""
from __future__ import annotations

import argparse
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.export_static import export_static

DEFAULT_SPACE_REPO = "kristaller486/RuQualBench"
DEFAULT_DATASET_REPO = "kristaller486/RuQualBench-results"

SPACE_README_TEMPLATE = """---
title: RuQualBench
emoji: 🐸
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: RuQualBench V2 — Russian language quality benchmark for LLMs
---

# RuQualBench V2 Leaderboard 🐸

Static leaderboard UI for [RuQualBench](https://github.com/kristaller486/RuQualBench).
Per-model evaluation traces are served lazily from `{dataset_repo}`.
"""

DATASET_README_TEMPLATE = """---
license: mit
pretty_name: RuQualBench V2 Results
tags:
  - russian
  - llm-evaluation
  - benchmark
---

# RuQualBench V2 Results

Per-model evaluation traces (`results/`) and raw V2 benchmark logs (`raw/logs_v2/`)
for [RuQualBench](https://github.com/kristaller486/RuQualBench).
"""


def _prepare_raw_logs_gz(logs_dir: Path, staging_dir: Path) -> dict[str, tuple[int, float]]:
    """Compress logs_v2/{generations,evaluations}/*.json deterministically (mtime=0) into staging_dir.

    HF Datasets automatically track *.gz via Xet/LFS, avoiding single-POST Git commit size limits
    while reducing raw log storage ~5x and keeping incremental syncs idempotent.
    """
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    stats: dict[str, tuple[int, float]] = {}
    for sub in ("generations", "evaluations"):
        src_dir = logs_dir / sub
        if not src_dir.exists():
            continue
        dst_dir = staging_dir / sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        total_bytes = 0
        for p in sorted(src_dir.glob("*.json")):
            gz_bytes = gzip.compress(p.read_bytes(), compresslevel=6, mtime=0)
            (dst_dir / f"{p.name}.gz").write_bytes(gz_bytes)
            count += 1
            total_bytes += len(gz_bytes)
        stats[sub] = (count, round(total_bytes / (1024 * 1024), 2))
    return stats


def _build_frontend(
    *,
    results_base_url: str,
    space_data_dir: Path,
    space_out_dir: Path,
    dataset_repo: str,
) -> None:
    frontend_dir = ROOT / "web" / "frontend"
    env = os.environ.copy()
    env["VITE_STATIC_MODE"] = "true"
    env["VITE_RESULTS_BASE_URL"] = results_base_url

    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    if not (frontend_dir / "node_modules").exists():
        print("[build] Installing frontend dependencies (npm ci)...", flush=True)
        subprocess.run([npm_cmd, "ci"], cwd=str(frontend_dir), env=env, check=True)

    print(f"[build] Building static frontend (VITE_RESULTS_BASE_URL={results_base_url})...", flush=True)
    subprocess.run([npm_cmd, "run", "build"], cwd=str(frontend_dir), env=env, check=True)

    dist_dir = frontend_dir / "dist"
    if not dist_dir.exists():
        raise RuntimeError(f"Expected frontend dist at {dist_dir}")

    if space_out_dir.exists():
        shutil.rmtree(space_out_dir)
    shutil.copytree(dist_dir, space_out_dir)

    target_data = space_out_dir / "data"
    if target_data.exists():
        shutil.rmtree(target_data)
    shutil.copytree(space_data_dir, target_data)

    (space_out_dir / "README.md").write_text(
        SPACE_README_TEMPLATE.format(dataset_repo=dataset_repo),
        encoding="utf-8",
    )
    print(f"[build] Assembled static Space bundle in {space_out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and publish RuQualBench V2 to Hugging Face")
    parser.add_argument("--space-repo", default=DEFAULT_SPACE_REPO, help="Target HF Static Space repo_id")
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO, help="Target HF Dataset repo_id for results/")
    parser.add_argument("--logs-dir", type=Path, default=ROOT / "logs_v2")
    parser.add_argument("--meta", type=Path, default=ROOT / "models_meta.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist_static")
    parser.add_argument(
        "--private-dataset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Create dataset repo as private if it does not exist yet (default: True)",
    )
    parser.add_argument("--dataset-only", action="store_true", help="Only upload results (and optional raw logs) to HF Dataset")
    parser.add_argument("--space-only", action="store_true", help="Only build and upload Space (skip Dataset upload)")
    parser.add_argument("--data-only", action="store_true", help="Update Dataset results/ and Space data/ without rebuilding Vite")
    parser.add_argument("--with-raw-logs", action="store_true", help="Also sync raw logs_v2/{generations,evaluations} to Dataset raw/logs_v2/")
    parser.add_argument("--dry-run", action="store_true", help="Export and build locally without uploading to HF")
    parser.add_argument("--commit-message", default="Update RuQualBench V2 leaderboard data")
    args = parser.parse_args()

    if args.dataset_only and args.space_only:
        parser.error("Cannot combine --dataset-only and --space-only")

    space_data_dir = args.out_dir / "space_data"
    space_bundle_dir = args.out_dir / "space_bundle"
    results_dir = args.out_dir / "dataset_results"

    stats = export_static(
        logs_dir=args.logs_dir,
        meta_path=args.meta,
        space_data_dir=space_data_dir,
        results_dir=results_dir,
        clean=True,
    )
    print(
        f"[export] {stats['models_exported']} models / {stats['runs_exported']} runs | "
        f"leaderboard={stats['leaderboard_kb']} KB, dataset={stats['dataset_kb']} KB, "
        f"results={stats['results_mb']} MB",
        flush=True,
    )

    results_base_url = f"https://huggingface.co/datasets/{args.dataset_repo}/resolve/main/results"

    if not args.dataset_only and not args.data_only:
        _build_frontend(
            results_base_url=results_base_url,
            space_data_dir=space_data_dir,
            space_out_dir=space_bundle_dir,
            dataset_repo=args.dataset_repo,
        )

    if args.dry_run:
        print("[dry-run] Skipping Hugging Face uploads.")
        print(f"  Would upload results ({stats['results_mb']} MB) -> dataset:{args.dataset_repo}/results")
        if args.with_raw_logs:
            print(f"  Would upload raw logs_v2 -> dataset:{args.dataset_repo}/raw/logs_v2")
        if not args.dataset_only:
            if args.data_only:
                print(f"  Would upload data/ ({stats['leaderboard_kb'] + stats['dataset_kb']:.1f} KB) -> space:{args.space_repo}/data")
            else:
                print(f"  Would upload full static bundle -> space:{args.space_repo}")
        return

    from huggingface_hub import HfApi

    api = HfApi(token=os.getenv("HF_TOKEN") or None)
    me = api.whoami()
    print(f"[hf] Authenticated as {me.get('name')}", flush=True)

    if not args.space_only:
        api.create_repo(
            repo_id=args.dataset_repo,
            repo_type="dataset",
            private=args.private_dataset,
            exist_ok=True,
        )
        readme_tmp = args.out_dir / "DATASET_README.md"
        readme_tmp.write_text(DATASET_README_TEMPLATE, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(readme_tmp),
            path_in_repo="README.md",
            repo_id=args.dataset_repo,
            repo_type="dataset",
            commit_message="Update dataset README",
        )
        print(f"[hf] Uploading results/ -> dataset:{args.dataset_repo} ...", flush=True)
        api.upload_folder(
            folder_path=str(results_dir),
            path_in_repo="results",
            repo_id=args.dataset_repo,
            repo_type="dataset",
            delete_patterns=["**/*"],
            commit_message=args.commit_message,
        )
        if args.with_raw_logs:
            raw_gz_dir = args.out_dir / "raw_logs_gz"
            gz_stats = _prepare_raw_logs_gz(args.logs_dir, raw_gz_dir)
            for sub in ("generations", "evaluations"):
                sub_dir = raw_gz_dir / sub
                if sub_dir.exists() and sub in gz_stats:
                    cnt, mb = gz_stats[sub]
                    print(
                        f"[hf] Uploading raw/logs_v2/{sub} ({cnt} files, {mb} MB gz) -> dataset:{args.dataset_repo} ...",
                        flush=True,
                    )
                    api.upload_folder(
                        folder_path=str(sub_dir),
                        path_in_repo=f"raw/logs_v2/{sub}",
                        repo_id=args.dataset_repo,
                        repo_type="dataset",
                        allow_patterns=["*.json.gz"],
                        commit_message=f"Sync raw logs_v2/{sub} (gzipped)",
                    )
        print(f"[hf] Dataset updated: https://huggingface.co/datasets/{args.dataset_repo}", flush=True)

    if not args.dataset_only:
        if args.data_only:
            print(f"[hf] Uploading data/ -> space:{args.space_repo}/data ...", flush=True)
            api.upload_folder(
                folder_path=str(space_data_dir),
                path_in_repo="data",
                repo_id=args.space_repo,
                repo_type="space",
                delete_patterns=["*.json"],
                commit_message=args.commit_message,
            )
        else:
            print(f"[hf] Uploading full static Space bundle -> space:{args.space_repo} ...", flush=True)
            api.upload_folder(
                folder_path=str(space_bundle_dir),
                path_in_repo=".",
                repo_id=args.space_repo,
                repo_type="space",
                delete_patterns=["assets/*", "data/*", "index.html", "style.css"],
                commit_message=args.commit_message,
            )
        print(f"[hf] Space updated: https://huggingface.co/spaces/{args.space_repo}", flush=True)


if __name__ == "__main__":
    main()
