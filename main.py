import argparse
import asyncio
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import litellm
from dotenv import load_dotenv

from benchmark.storage import (
    build_evaluation_id,
    find_existing_series,
    find_max_eval_run_for_timestamp,
    load_generation_for_evaluation,
    resolve_input_files,
    save_evaluation_file,
)
from benchmark.v2 import (
    BenchmarkV2,
    BenchmarkV2Generator,
    BenchmarkV2Reevaluator,
    DEFAULT_ADAPTIVE_ABS_SE,
    DEFAULT_ADAPTIVE_REL_SE,
    DEFAULT_ADAPTIVE_RUN,
    build_v2_evaluation_config,
    evaluate_adaptive_run,
    parse_adaptive_run,
    patch_eval_files_total_runs,
)

# Настройка окружения
litellm.ssl_verify = False
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

# Отключаем verbose логи от litellm
for logger_name in ['litellm', 'LiteLLM']:
    litellm_logger = logging.getLogger(logger_name)
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False


async def run_v2_evaluation(
    source_files: list[Path],
    *,
    logs_dir: Path = Path("logs_v2"),
    continue_timestamp: str | None = None,
    num_runs: int = 1,
    judge_model_name: str | None = None,
    verbose_name: str | None = None,
    variant: str | None = None,
    is_primary_variant: bool | None = None,
    debug_logs: int = 0,
    judge_profile: str | None = None,
    judges_file: Path | None = None,
    judge_mode: str | None = None,
    judge_temperature: float | None = None,
    verifier_temperature: float | None = None,
    judge_max_workers: int | None = None,
    save_reasoning_dir: Path | None = None,
    adaptive_range: tuple[int, int] | None = None,
    adaptive_rel_se: float = DEFAULT_ADAPTIVE_REL_SE,
    adaptive_abs_se: float = DEFAULT_ADAPTIVE_ABS_SE,
) -> list[Path]:
    """Оценивает один или несколько файлов генераций и сохраняет оценки в logs_v2/evaluations/."""
    if num_runs < 1:
        raise ValueError("--num-runs должен быть не меньше 1")
    if adaptive_rel_se < 0 or adaptive_abs_se < 0:
        raise ValueError("Пороги адаптивных прогонов должны быть неотрицательными")

    logs_dir.mkdir(parents=True, exist_ok=True)
    loaded_sources = [load_generation_for_evaluation(sf, logs_dir) for sf in source_files]

    if continue_timestamp:
        base_timestamp = continue_timestamp
        start_run_number = find_max_eval_run_for_timestamp(base_timestamp, logs_dir)
    else:
        base_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        start_run_number = 0

    reevaluator = BenchmarkV2Reevaluator(
        judge_model_name=judge_model_name,
        debug_logs=debug_logs,
        judge_profile=judge_profile,
        judges_file=judges_file,
        judge_mode=judge_mode,
        judge_temperature=judge_temperature,
        verifier_temperature=verifier_temperature,
        judge_max_workers=judge_max_workers,
        save_reasoning_dir=save_reasoning_dir,
    )
    judge_label = reevaluator.judge_profile or reevaluator.judge_model_name or "judge"

    adaptive_min = adaptive_max = None
    adaptive_multi_files = False
    adaptive_single_file = False
    if adaptive_range is not None and continue_timestamp is None and start_run_number == 0:
        adaptive_min, adaptive_max = adaptive_range
        if adaptive_max > adaptive_min:
            if len(loaded_sources) == 1:
                adaptive_single_file = True
            else:
                if len(loaded_sources) < adaptive_min:
                    raise ValueError(
                        f"--adaptive-run {adaptive_min}-{adaptive_max}: передано файлов ({len(loaded_sources)}) меньше FROM ({adaptive_min})"
                    )
                adaptive_multi_files = True
                adaptive_max = min(adaptive_max, len(loaded_sources))

    adaptive_active = adaptive_single_file or adaptive_multi_files

    if adaptive_single_file and adaptive_min is not None:
        total_new_runs = adaptive_min
    elif adaptive_multi_files and adaptive_min is not None:
        total_new_runs = adaptive_min
    else:
        total_new_runs = len(loaded_sources) * num_runs

    total_runs = start_run_number + total_new_runs
    current_run_number = start_run_number
    output_files: list[Path] = []
    all_summaries: list[dict] = []

    logger.info("=" * 70)
    if continue_timestamp:
        logger.info(f"ПРОДОЛЖЕНИЕ ОЦЕНКИ V2 (добавление {total_new_runs} прогонов)")
    elif adaptive_active:
        logger.info(
            f"ОЦЕНКА ГЕНЕРАЦИЙ V2 (файлов: {len(loaded_sources)}, адаптивно {adaptive_min}-{adaptive_max} при "
            f"SE >= {adaptive_rel_se * 100:.1f}% и >= {adaptive_abs_se:.2f} Взвеш./1K)"
        )
    else:
        logger.info(f"ОЦЕНКА ГЕНЕРАЦИЙ V2 (файлов: {len(loaded_sources)}, повторов на файл: {num_runs})")
    logger.info(f"Timestamp: {base_timestamp}")
    logger.info("=" * 70)

    async def _eval_once(
        gen_id: str,
        gen_path: Path,
        gen_config: dict,
        answer_results: list,
        run_num: int,
        planned_total: int,
        adaptive_meta: dict | None = None,
    ) -> tuple[dict, Path]:
        eval_id = build_evaluation_id(gen_id, judge_label, base_timestamp, run_num)

        logger.info("")
        logger.info("=" * 70)
        logger.info(f"ОЦЕНКА RUN {run_num}/{planned_total}: {gen_path.as_posix()}")
        logger.info("=" * 70)

        results, summary = await reevaluator.reevaluate_results(
            answer_results,
            run_number=run_num,
            trace_prefix=eval_id,
        )
        eval_config = build_v2_evaluation_config(
            gen_config,
            judge_model_name=reevaluator.judge_model_name,
            judge_mode=reevaluator.judge_mode,
            judge_max_workers=reevaluator.judge_max_workers,
            judge_transport_type=reevaluator.judge_transport_type,
            eval_timestamp=base_timestamp,
            run_number=run_num,
            total_runs=planned_total,
            no_regenerate=True,
            judge_profile=reevaluator.judge_profile,
            judges_file=reevaluator.judges_file,
            judge_temperature=reevaluator.judge_temperature,
            judge_verifier_temperature=reevaluator.judge_verifier_temperature,
            judge_extra_body=reevaluator.judge_extra_body,
            verbose_name=verbose_name,
            variant=variant,
            is_primary_variant=is_primary_variant,
            reasoning_trace_prefix=eval_id if reevaluator.save_reasoning_dir else None,
            adaptive_run_meta=adaptive_meta,
        )
        eval_path = save_evaluation_file(
            logs_dir,
            eval_id,
            gen_path,
            gen_id,
            eval_config,
            summary,
            results,
        )
        logger.info(
            f"Оценка run {run_num}: Обработано {summary['successful_dialogs']}/{summary['total_dialogs']} диалогов"
        )
        logger.info(f"Оценка run {run_num}: Сохранено в {eval_path.as_posix()}")
        return summary, eval_path

    if adaptive_single_file and adaptive_min is not None:
        gen_id, gen_path, gen_config, answer_results = loaded_sources[0]
        for _ in range(adaptive_min):
            current_run_number += 1
            summary, eval_path = await _eval_once(
                gen_id, gen_path, gen_config, answer_results, current_run_number, total_runs
            )
            all_summaries.append(summary)
            output_files.append(eval_path)
    elif adaptive_multi_files and adaptive_min is not None:
        for idx in range(adaptive_min):
            gen_id, gen_path, gen_config, answer_results = loaded_sources[idx]
            current_run_number += 1
            summary, eval_path = await _eval_once(
                gen_id, gen_path, gen_config, answer_results, current_run_number, total_runs
            )
            all_summaries.append(summary)
            output_files.append(eval_path)
    else:
        for _ in range(num_runs):
            for gen_id, gen_path, gen_config, answer_results in loaded_sources:
                current_run_number += 1
                summary, eval_path = await _eval_once(
                    gen_id, gen_path, gen_config, answer_results, current_run_number, total_runs
                )
                all_summaries.append(summary)
                output_files.append(eval_path)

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
                    f"АДАПТИВНЫЙ ПРОГОН {next_run} (eval, диапазон {adaptive_min}-{adaptive_max}): "
                    f"разброс Взвеш./1K выше порога ({stats_str}) — запускаю оценку {next_run}/{next_run}"
                )
                patch_eval_files_total_runs(output_files, next_run)
                src_idx = next_run - 1 if adaptive_multi_files else 0
                gen_id, gen_path, gen_config, answer_results = loaded_sources[src_idx]
                summary_next, eval_path_next = await _eval_once(
                    gen_id, gen_path, gen_config, answer_results, next_run, next_run, adaptive_meta=decision
                )
                all_summaries.append(summary_next)
                output_files.append(eval_path_next)
            else:
                logger.info("")
                logger.info(
                    f"АДАПТИВНЫЕ ПРОГОНЫ (eval, {adaptive_min}-{adaptive_max}): "
                    f"доп. прогон не требуется ({stats_str}) — останавливаемся на {len(all_summaries)} прогонах"
                )
                break

    return output_files


def _add_generation_args(parser: argparse.ArgumentParser, required: bool = False) -> None:
    parser.add_argument(
        "--model",
        type=str,
        required=required,
        help="Имя тестируемой модели (используется вместе с --test-provider)",
    )
    parser.add_argument(
        "--test-provider",
        type=str,
        required=required,
        help="Провайдер тестируемой модели из providers.toml/providers.default.toml",
    )
    parser.add_argument(
        "--providers-file",
        type=Path,
        default=None,
        help="Явный путь к TOML-файлу провайдеров вместо автоматического выбора",
    )
    parser.add_argument(
        "--test-temp",
        type=float,
        default=None,
        help="Температура генерации тестируемой модели (если не задана и TEST_MODEL_TEMPERATURE пуст — не передаётся в API, используется дефолт разработчика/провайдера)",
    )
    parser.add_argument(
        "--extra-body",
        type=str,
        default=None,
        help='JSON объект для extra_body тестируемой модели (например: \'{"top_p": 0.95}\')',
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default="datasets/v2_lite.json",
        help="Путь к JSON файлу датасета (по умолчанию: datasets/v2_lite.json)",
    )
    parser.add_argument(
        "-v", "--verbose-name",
        type=str,
        default=None,
        help="Красивое имя модели для отображения в лидерборде (опционально)",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Метка варианта замера той же модели, например: bf16, fp8, 'unsloth Q4', temp=1.0",
    )
    parser.add_argument(
        "--primary-variant",
        action="store_true",
        default=False,
        help="Пометить этот вариант как базовый для отображения в основной строке лидерборда",
    )


def _add_adaptive_args(parser: argparse.ArgumentParser, default_hint: str) -> None:
    parser.add_argument(
        "--adaptive-run",
        type=str,
        default=None,
        metavar="FROM-TO",
        help=(
            f"Адаптивное число прогонов FROM-TO (например: 2-3 или 2-10; {default_hint}; отключить: off). "
            "После FROM прогонов добавляет новые до TO, пока разброс Взвеш./1K превышает порог"
        ),
    )
    parser.add_argument(
        "--adaptive-rel-se",
        type=float,
        default=DEFAULT_ADAPTIVE_REL_SE,
        help=(
            f"Порог относительной SE (SE/mean) по Взвеш./1K для адаптивных прогонов "
            f"(по умолчанию: {DEFAULT_ADAPTIVE_REL_SE})"
        ),
    )
    parser.add_argument(
        "--adaptive-abs-se",
        type=float,
        default=DEFAULT_ADAPTIVE_ABS_SE,
        help=(
            f"Минимальный абсолютный порог SE по Взвеш./1K для адаптивных прогонов "
            f"(по умолчанию: {DEFAULT_ADAPTIVE_ABS_SE})"
        ),
    )


def _add_judge_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--judge",
        dest="judge_profile",
        type=str,
        default=None,
        help="Профиль судьи из judges.toml/judges.default.toml (например: local_deepseek, hydrogen, openrouter_deepseek)",
    )
    parser.add_argument(
        "--judges-file",
        type=Path,
        default=None,
        help="Явный путь к TOML-файлу профилей судей вместо автоматического выбора",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Переопределить модель-оценщик (при передаче без --judge использует настройки из .env)",
    )
    parser.add_argument(
        "--judge-mode",
        type=str,
        choices=["single", "high_compute", "legacy"],
        default=None,
        help="Режим оценки судьи v2: single, high_compute (3+1 с верификатором), legacy",
    )
    parser.add_argument(
        "--judge-temp",
        type=float,
        default=None,
        help="Переопределить температуру судьи (по умолчанию: из профиля судьи или дефолт модели/API)",
    )
    parser.add_argument(
        "--verifier-temp",
        type=float,
        default=None,
        help="Переопределить температуру верификатора в режиме high_compute (по умолчанию: как --judge-temp)",
    )
    parser.add_argument(
        "--judge-workers",
        type=int,
        default=None,
        help="Переопределить число параллельных воркеров судьи",
    )
    parser.add_argument(
        "--debug-logs",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Уровень отладки: 0 - стандартный, 1 - сырой ответ судьи, 2 - сырой ответ и промпт",
    )
    parser.add_argument(
        "--save-reasoning-dir",
        type=Path,
        default=None,
        help="Внешняя директория для сохранения <think>-трейсов судьи (например: exp/reasoning)",
    )


def _resolve_runs_and_adaptive(
    parser: argparse.ArgumentParser,
    num_runs_arg: int | None,
    adaptive_run_arg: str | None,
    *,
    default_adaptive: str | None,
    default_fixed_runs: int,
) -> tuple[int, tuple[int, int] | None]:
    if adaptive_run_arg is not None:
        try:
            adaptive_range = parse_adaptive_run(adaptive_run_arg)
        except ValueError as e:
            parser.error(str(e))
        if adaptive_range is not None:
            if num_runs_arg is not None:
                parser.error("Нельзя одновременно задавать -n/--num-runs и --adaptive-run FROM-TO")
            return adaptive_range[0], adaptive_range
        # --adaptive-run off
        return (num_runs_arg if num_runs_arg is not None else default_fixed_runs), None

    if num_runs_arg is not None:
        return num_runs_arg, None

    if default_adaptive is not None:
        adaptive_range = parse_adaptive_run(default_adaptive)
        assert adaptive_range is not None
        return adaptive_range[0], adaptive_range

    return default_fixed_runs, None


def _run_generate_cli(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="main.py generate",
        description="Сгенерировать ответы тестируемой модели и сохранить в logs_v2/generations/ (без запуска судьи)",
    )
    _add_generation_args(parser, required=True)
    parser.add_argument(
        "-n", "--num-runs",
        type=int,
        default=1,
        help="Сколько независимых генераций выполнить (по умолчанию: 1)",
    )
    args = parser.parse_args(argv)
    extra_body = json.loads(args.extra_body) if args.extra_body else None

    try:
        gen = BenchmarkV2Generator(
            dataset_path=args.dataset_path,
            model_name=args.model,
            test_provider=args.test_provider,
            providers_file=args.providers_file,
            extra_body=extra_body,
            verbose_name=args.verbose_name,
            variant=args.variant,
            is_primary_variant=args.primary_variant,
            test_temperature=args.test_temp,
        )
        asyncio.run(gen.generate_multiple(num_gens=args.num_runs))
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as e:
        parser.error(str(e))


def _run_eval_cli(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(
        prog="main.py eval",
        description="Оценить один или несколько файлов генераций (или glob-шаблонов) и сохранить оценки в logs_v2/evaluations/",
    )
    parser.add_argument(
        "files",
        nargs="+",
        help="Пути к JSON-файлам генераций/оценок, списки через запятую или glob-шаблоны (например: logs_v2/generations/*.json)",
    )
    parser.add_argument(
        "-n", "--num-runs",
        type=int,
        default=None,
        help="Количество прогонов судьи на каждый файл генерации (по умолчанию: 1)",
    )
    parser.add_argument(
        "--continue",
        type=str,
        dest="continue_timestamp",
        default=None,
        help="Добавить прогоны к существующей серии оценок с указанным timestamp",
    )
    parser.add_argument(
        "-v", "--verbose-name",
        type=str,
        default=None,
        help="Переопределить отображаемое имя модели в файлах оценок",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Переопределить или задать метку варианта замера в файлах оценок",
    )
    parser.add_argument(
        "--primary-variant",
        action="store_true",
        default=False,
        help="Пометить оцениваемый вариант как базовый для строки лидерборда",
    )
    _add_adaptive_args(parser, default_hint="для eval по умолчанию выключено")
    _add_judge_args(parser)
    args = parser.parse_args(argv)

    eval_num_runs, adaptive_range = _resolve_runs_and_adaptive(
        parser,
        args.num_runs,
        args.adaptive_run,
        default_adaptive=None,
        default_fixed_runs=1,
    )
    if args.continue_timestamp and adaptive_range is not None:
        parser.error("--adaptive-run не поддерживается вместе с --continue; укажите -n/--num-runs")

    try:
        source_files = resolve_input_files(args.files, Path("logs_v2"))
        asyncio.run(run_v2_evaluation(
            source_files=source_files,
            logs_dir=Path("logs_v2"),
            continue_timestamp=args.continue_timestamp,
            num_runs=eval_num_runs,
            judge_model_name=args.judge_model,
            verbose_name=args.verbose_name,
            variant=args.variant,
            is_primary_variant=True if args.primary_variant else None,
            debug_logs=args.debug_logs,
            judge_profile=args.judge_profile,
            judges_file=args.judges_file,
            judge_mode=args.judge_mode,
            judge_temperature=args.judge_temp,
            verifier_temperature=args.verifier_temp,
            judge_max_workers=args.judge_workers,
            save_reasoning_dir=args.save_reasoning_dir,
            adaptive_range=adaptive_range,
            adaptive_rel_se=args.adaptive_rel_se,
            adaptive_abs_se=args.adaptive_abs_se,
        ))
    except (FileNotFoundError, FileExistsError, ValueError, json.JSONDecodeError) as e:
        parser.error(str(e))


def main():
    # Обратная совместимость: `python main.py v1 ...` делегирует в изолированный legacy_v1
    if len(sys.argv) > 1 and sys.argv[1] == "v1":
        logger.info("Запуск legacy v1 через legacy_v1/main.py")
        from legacy_v1.main import main as legacy_v1_main
        legacy_v1_main(sys.argv[2:])
        return

    # `python main.py v2 ...` поддерживается как алиас основного режима V2
    cli_argv = sys.argv[2:] if len(sys.argv) > 1 and sys.argv[1] == "v2" else sys.argv[1:]

    if cli_argv and cli_argv[0] == "generate":
        _run_generate_cli(cli_argv[1:])
        return

    if cli_argv and cli_argv[0] == "eval":
        _run_eval_cli(cli_argv[1:])
        return

    parser = argparse.ArgumentParser(
        description=(
            "RuQualBench v2 — бенчмарк качества русского языка. "
            "Подкоманды: `generate` (только генерация в logs_v2/generations/), "
            "`eval` (только оценка в logs_v2/evaluations/), `v1` (legacy)."
        )
    )
    _add_generation_args(parser, required=False)
    parser.add_argument(
        "-n", "--num-runs",
        type=int,
        default=None,
        help=(
            "Фиксированное количество прогонов (без адаптивного режима; "
            f"по умолчанию для нового запуска используется --adaptive-run {DEFAULT_ADAPTIVE_RUN}, "
            "для --continue и переоценки файлов: 1)"
        ),
    )
    parser.add_argument(
        "--continue",
        type=str,
        dest="continue_timestamp",
        default=None,
        help="Продолжить существующую серию прогонов по timestamp (из logs_v2/evaluations/)",
    )
    parser.add_argument(
        "--no-regenerate",
        action="store_true",
        help="Сгенерировать ответы один раз (1 файл в generations/), оценить судьей N раз (N файлов в evaluations/)",
    )
    _add_adaptive_args(parser, default_hint=f"по умолчанию: {DEFAULT_ADAPTIVE_RUN}")
    _add_judge_args(parser)
    parser.add_argument(
        "reevaluate_files",
        nargs="*",
        help="Шорткат для `eval`: JSON-файлы генераций/оценок или glob-шаблоны",
    )

    dataset_path_explicitly_set = "--dataset-path" in cli_argv
    args = parser.parse_args(cli_argv)
    extra_body = json.loads(args.extra_body) if args.extra_body else None

    if args.reevaluate_files:
        eval_num_runs, adaptive_range = _resolve_runs_and_adaptive(
            parser,
            args.num_runs,
            args.adaptive_run,
            default_adaptive=None,
            default_fixed_runs=1,
        )
        if args.continue_timestamp and adaptive_range is not None:
            parser.error("--adaptive-run не поддерживается вместе с --continue; укажите -n/--num-runs")
        try:
            source_files = resolve_input_files(args.reevaluate_files, Path("logs_v2"))
            asyncio.run(run_v2_evaluation(
                source_files=source_files,
                logs_dir=Path("logs_v2"),
                continue_timestamp=args.continue_timestamp,
                num_runs=eval_num_runs,
                judge_model_name=args.judge_model,
                verbose_name=args.verbose_name,
                variant=args.variant,
                is_primary_variant=True if args.primary_variant else None,
                debug_logs=args.debug_logs,
                judge_profile=args.judge_profile,
                judges_file=args.judges_file,
                judge_mode=args.judge_mode,
                judge_temperature=args.judge_temp,
                verifier_temperature=args.verifier_temp,
                judge_max_workers=args.judge_workers,
                save_reasoning_dir=args.save_reasoning_dir,
                adaptive_range=adaptive_range,
                adaptive_rel_se=args.adaptive_rel_se,
                adaptive_abs_se=args.adaptive_abs_se,
            ))
        except (FileNotFoundError, FileExistsError, ValueError, json.JSONDecodeError) as e:
            parser.error(str(e))
        return

    if args.continue_timestamp:
        if args.adaptive_run is not None and parse_adaptive_run(args.adaptive_run) is not None:
            parser.error("--adaptive-run не поддерживается вместе с --continue; укажите -n/--num-runs")
        try:
            max_run, existing_config, existing_gen_path = find_existing_series(
                args.continue_timestamp,
                Path("logs_v2"),
            )
        except (FileNotFoundError, ValueError) as e:
            parser.error(str(e))

        dataset_path = existing_config.get("dataset", args.dataset_path)
        if dataset_path_explicitly_set and args.dataset_path != dataset_path:
            logger.warning(
                "ВНИМАНИЕ: --dataset-path=%s отличается от датасета продолжаемой серии (%s); используется исходный",
                args.dataset_path,
                dataset_path,
            )

        model_name = args.model or existing_config.get("model")
        test_provider = args.test_provider or existing_config.get("test_provider")
        verbose_name = args.verbose_name or existing_config.get("verbose_name")
        variant = args.variant or existing_config.get("variant")
        is_primary_variant = bool(args.primary_variant or existing_config.get("is_primary_variant"))
        existing_no_regenerate = existing_config.get("no_regenerate", False)

        if not model_name:
            parser.error("Не удалось определить модель для продолжения серии; укажите --model")
        if not test_provider:
            parser.error("Не удалось определить провайдера для продолжения серии; укажите --test-provider")

        use_no_regenerate = bool(args.no_regenerate or existing_no_regenerate)
        gen_id = gen_cfg = answer_results = None
        if use_no_regenerate and existing_gen_path is not None:
            gen_id, existing_gen_path, gen_cfg, answer_results = load_generation_for_evaluation(
                existing_gen_path, Path("logs_v2")
            )

        try:
            effective_test_temp = args.test_temp if args.test_temp is not None else existing_config.get("test_temperature")
            effective_judge_profile = (
                args.judge_profile
                if args.judge_profile is not None
                else (None if args.judge_model else existing_config.get("judge_profile"))
            )
            benchmark = BenchmarkV2(
                dataset_path=dataset_path,
                model_name=model_name,
                judge_model_name=args.judge_model,
                extra_body=extra_body,
                verbose_name=verbose_name,
                variant=variant,
                is_primary_variant=is_primary_variant,
                debug_logs=args.debug_logs,
                test_provider=test_provider,
                providers_file=args.providers_file,
                test_temperature=effective_test_temp,
                judge_profile=effective_judge_profile,
                judges_file=args.judges_file,
                judge_mode=args.judge_mode,
                judge_temperature=args.judge_temp,
                verifier_temperature=args.verifier_temp,
                judge_max_workers=args.judge_workers,
                save_reasoning_dir=args.save_reasoning_dir,
            )
        except (FileNotFoundError, ValueError) as e:
            parser.error(str(e))

        continue_num_runs = args.num_runs if args.num_runs is not None else 1
        asyncio.run(benchmark.run_multiple_benchmarks(
            num_runs=continue_num_runs,
            continue_timestamp=args.continue_timestamp,
            start_run_number=max_run,
            no_regenerate=use_no_regenerate,
            existing_answer_results=answer_results,
            existing_generation_id=gen_id,
            existing_generation_file=existing_gen_path,
            existing_generation_config=gen_cfg,
            adaptive_range=None,
        ))
        return

    if not args.model:
        parser.error("Нужно указать --model (или использовать `main.py generate ...` / `main.py eval <files>`)")
    if not args.test_provider:
        parser.error("Нужно указать --test-provider")

    effective_num_runs, adaptive_range = _resolve_runs_and_adaptive(
        parser,
        args.num_runs,
        args.adaptive_run,
        default_adaptive=DEFAULT_ADAPTIVE_RUN,
        default_fixed_runs=2,
    )

    try:
        benchmark = BenchmarkV2(
            dataset_path=args.dataset_path,
            model_name=args.model,
            judge_model_name=args.judge_model,
            extra_body=extra_body,
            verbose_name=args.verbose_name,
            variant=args.variant,
            is_primary_variant=args.primary_variant,
            debug_logs=args.debug_logs,
            test_provider=args.test_provider,
            providers_file=args.providers_file,
            test_temperature=args.test_temp,
            judge_profile=args.judge_profile,
            judges_file=args.judges_file,
            judge_mode=args.judge_mode,
            judge_temperature=args.judge_temp,
            verifier_temperature=args.verifier_temp,
            judge_max_workers=args.judge_workers,
            save_reasoning_dir=args.save_reasoning_dir,
        )
    except (FileNotFoundError, ValueError) as e:
        parser.error(str(e))

    asyncio.run(benchmark.run_multiple_benchmarks(
        effective_num_runs,
        no_regenerate=args.no_regenerate,
        adaptive_range=adaptive_range,
        adaptive_rel_se=args.adaptive_rel_se,
        adaptive_abs_se=args.adaptive_abs_se,
    ))


if __name__ == "__main__":
    main()
