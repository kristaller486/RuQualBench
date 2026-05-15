import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from tqdm.asyncio import tqdm as atqdm

from benchmark.base import BenchmarkBase, format_judge_usage_stats
from benchmark.cycle_detection import GENERATION_CYCLE_ERROR, detect_bpe_cycles
from benchmark.judge_v2 import V2Judge, build_empty_mistakes_count
from benchmark.providers import load_test_provider
from benchmark.transport import Transport, create_transport, create_transport_from_config

logger = logging.getLogger(__name__)


V2_JUDGE_RESULT_FIELDS = {
    "mistakes",
    "mistakes_count",
    "splitted_answer",
    "raw_judge_response_text",
    "rendered_user_prompt",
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


async def judge_v2_answer_result(
    v2_judge: V2Judge,
    debug_logs: int,
    answer_result: Dict[str, Any],
    semaphore: asyncio.Semaphore,
) -> Dict[str, Any]:
    """Оценивает готовый ответ диалога через V2 judge."""
    if answer_result["error"] is not None or answer_result["answer"] is None:
        return {
            **answer_result,
            "mistakes": [],
            "mistakes_count": build_empty_mistakes_count(),
            "splitted_answer": ""
        }

    try:
        judge_result = await v2_judge.evaluate(
            answer_result["dialog"],
            answer_result["answer"],
            semaphore
        )
        judge_result_dict = judge_result.to_dict()

        result = {
            **answer_result,
            "mistakes": judge_result_dict["mistakes"],
            "mistakes_count": judge_result_dict["mistakes_count"],
            "splitted_answer": judge_result_dict["splitted_answer"]
        }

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
            "splitted_answer": ""
        }


def calculate_v2_summary(results: List[Dict[str, Any]], dataset_len: int) -> Dict[str, Any]:
    """Вычисляет статистику по результатам V2."""
    valid_results = [r for r in results if r["error"] is None]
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
        "total_dialogs": dataset_len,
        "successful_dialogs": len(valid_results),
        "failed_dialogs": dataset_len - len(valid_results),
        "generation_cycles_detected": len(cycle_results),
        "generation_failures_excluding_cycles": len(non_cycle_failed_results),
        "skipped_due_to_generation_cycle": len(cycle_results),
    }


class BenchmarkV2Reevaluator:
    def __init__(self, judge_model_name: Optional[str] = None, debug_logs: int = 0):
        self.debug_logs = debug_logs
        self.logs_dir = Path("logs_v2")
        self.judge_transport_type = os.getenv("JUDGE_MODEL_TRANSPORT", "litellm")
        self.judge_transport = create_transport("JUDGE_MODEL")
        if judge_model_name:
            self.judge_transport.config.model = judge_model_name
        self.judge_model_name = self.judge_transport.config.model
        self.judge_max_workers = int(os.getenv("JUDGE_MODEL_MAX_WORKERS", "10"))
        self.judge_extra_body = self.judge_transport.config.extra_body
        self.v2_judge = V2Judge(self.judge_transport, debug_logs=debug_logs)

    async def reevaluate_results(
        self,
        source_results: List[Dict[str, Any]],
        run_number: Optional[int] = None,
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
        logger.info(f"{run_prefix}Модель-оценщик: {self.judge_model_name} (transport={self.judge_transport_type}, max_workers={self.judge_max_workers})")
        if self.judge_extra_body:
            logger.info(f"{run_prefix}Judge extra body: {self.judge_extra_body}")
        logger.info(f"{run_prefix}Этап: повторная оценка ответов судьей")
        self.v2_judge.transport.reset_usage_stats()

        judging_tasks = [
            judge_v2_answer_result(self.v2_judge, self.debug_logs, answer_result, judge_semaphore)
            for answer_result in answer_results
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
    ):
        if not model_name:
            raise ValueError("Для v2 нужно явно указать --model")
        if not test_provider:
            raise ValueError("Для v2 нужно явно указать --test-provider")

        provider = load_test_provider(test_provider, providers_file)
        resolved_model_name = provider.resolve_model_name(model_name)
        test_transport = create_transport_from_config(
            provider.to_transport_config(resolved_model_name),
            provider.transport,
        )
        super().__init__(
            dataset_path,
            resolved_model_name,
            judge_model_name,
            extra_body,
            verbose_name,
            test_transport=test_transport,
            test_transport_type=provider.transport,
            test_provider=provider.name,
            providers_file=provider.source_file.as_posix(),
        )
        self.debug_logs = debug_logs
        self.logs_dir = Path("logs_v2")
        self.v2_judge = V2Judge(self.judge_transport, debug_logs=debug_logs)

    async def generate_answers_batch(self, dataset: List[List[Dict[str, str]]]) -> List[Dict[str, Any]]:
        answer_results = await super().generate_answers_batch(dataset)

        for answer_result in answer_results:
            if answer_result["error"] is not None or answer_result["answer"] is None:
                continue

            cycle_detection_result = detect_bpe_cycles(answer_result["answer"])
            answer_result["generation_metadata"] = {
                "cycle_detection": cycle_detection_result.to_dict()
            }

            if cycle_detection_result.is_generation_cycle:
                answer_result["error"] = GENERATION_CYCLE_ERROR
                logger.warning(
                    "Диалог %s исключен из оценки: найден цикл генерации (ratio=%s, tail=%s)",
                    answer_result["dialog_id"],
                    cycle_detection_result.compression_ratio,
                    cycle_detection_result.best_tail_tokens,
                )

        return answer_results

    async def judge_dialog_answer(self, answer_result: Dict[str, Any], semaphore: asyncio.Semaphore) -> Dict[str, Any]:
        """Оценивает готовый ответ диалога (V2)"""
        return await judge_v2_answer_result(self.v2_judge, self.debug_logs, answer_result, semaphore)

    def get_judge_usage_transport(self) -> Optional[Transport]:
        """Возвращает клонированный транспорт, которым V2Judge выполняет оценку."""
        return self.v2_judge.transport

    def calculate_summary(self, results: List[Dict[str, Any]], dataset_len: int) -> Dict[str, Any]:
        """Вычисляет статистику по результатам (V2)"""
        return calculate_v2_summary(results, dataset_len)
