"""Автономная точка входа для legacy RuQualBench v1 (не зависит от кодовой базы V2)."""
import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
import litellm

LEGACY_V1_ROOT = Path(__file__).resolve().parent
REPO_ROOT = LEGACY_V1_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from legacy_v1.benchmark.v1 import BenchmarkV1  # noqa: E402

litellm.ssl_verify = False
load_dotenv(REPO_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def find_existing_runs(timestamp: str, logs_dir: Path, dataset_name: str):
    """Находит существующие прогоны V1 с заданным timestamp."""
    if not logs_dir.exists():
        raise FileNotFoundError(f"Директория {logs_dir} не найдена")

    matching_files = list(logs_dir.glob(f"benchmark_{timestamp}_run_*_{dataset_name}.json"))
    if not matching_files:
        raise FileNotFoundError(f"Не найдены прогоны с timestamp {timestamp} для датасета {dataset_name}")

    max_run = 0
    latest_file = None
    first_run_file = None

    for file in matching_files:
        parts = file.stem.split("_run_")
        if len(parts) == 2:
            run_num = int(parts[1].split("_")[0])
            if run_num > max_run:
                max_run = run_num
                latest_file = file
            if run_num == 1:
                first_run_file = file

    with open(latest_file, "r", encoding="utf-8") as f:
        latest_data = json.load(f)

    existing_results = None
    if first_run_file:
        with open(first_run_file, "r", encoding="utf-8") as f:
            first_data = json.load(f)
            existing_results = first_data.get("results")

    return max_run, latest_data["config"], existing_results


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="RuQualBench Legacy v1")
    parser.add_argument("--model", type=str, help="Имя тестируемой модели (переопределяет TEST_MODEL_NAME)")
    parser.add_argument("--judge-model", type=str, help="Имя модели-оценщика (переопределяет JUDGE_MODEL_NAME)")
    parser.add_argument("--test-temp", type=float, default=None, help="Температура генерации тестируемой модели")
    parser.add_argument("--extra-body", type=str, help='JSON объект для extra_body тестируемой модели')
    parser.add_argument("-n", "--num-runs", type=int, default=1, help="Количество прогонов (по умолчанию: 1)")
    parser.add_argument("-v", "--verbose-name", type=str, help="Красивое имя модели")
    parser.add_argument(
        "--dataset",
        type=str,
        default="lite",
        choices=["debug", "lite", "base", "large"],
        help="Выбор датасета V1 (по умолчанию: lite)",
    )
    parser.add_argument("--continue", type=str, dest="continue_timestamp", help="Продолжить серию прогонов")
    parser.add_argument("--no-regenerate", action="store_true", help="Генерировать ответы один раз, оценивать N раз")

    args = parser.parse_args(argv)
    extra_body = json.loads(args.extra_body) if args.extra_body else None

    if args.continue_timestamp:
        max_run, existing_config, existing_results = find_existing_runs(
            args.continue_timestamp,
            LEGACY_V1_ROOT / "logs",
            args.dataset,
        )
        model = args.model or existing_config.get("model")
        judge_model = args.judge_model or existing_config.get("judge_model")
        verbose_name = args.verbose_name or existing_config.get("verbose_name")
        use_no_regenerate = args.no_regenerate or existing_config.get("no_regenerate", False)
        effective_test_temp = args.test_temp if args.test_temp is not None else existing_config.get("test_temperature")

        answer_results = None
        if use_no_regenerate and existing_results:
            answer_results = [
                {
                    "dialog_id": r["dialog_id"],
                    "dialog": r["dialog"],
                    "answer": r["answer"],
                    "tokens": r["tokens"],
                    "error": r["error"],
                }
                for r in existing_results
            ]

        benchmark = BenchmarkV1(
            dataset_name=args.dataset,
            model_name=model,
            judge_model_name=judge_model,
            extra_body=extra_body,
            verbose_name=verbose_name,
            test_temperature=effective_test_temp,
        )
        asyncio.run(
            benchmark.run_multiple_benchmarks(
                num_runs=args.num_runs,
                continue_timestamp=args.continue_timestamp,
                start_run_number=max_run,
                no_regenerate=use_no_regenerate,
                existing_answer_results=answer_results,
            )
        )
    else:
        benchmark = BenchmarkV1(
            dataset_name=args.dataset,
            model_name=args.model,
            judge_model_name=args.judge_model,
            extra_body=extra_body,
            verbose_name=args.verbose_name,
            test_temperature=args.test_temp,
        )
        asyncio.run(benchmark.run_multiple_benchmarks(args.num_runs, no_regenerate=args.no_regenerate))


if __name__ == "__main__":
    main()
