"""
Сервис оценки качества русского языка.

Использует существующую логику из benchmark/v1.py и benchmark/v2.py.
"""

import asyncio
import json
import logging
import os
from typing import Any, Awaitable, Callable, Dict, List, Optional

from jinja2 import Environment, FileSystemLoader
from litellm import acompletion

from benchmark.judge_v2 import V2Judge, build_empty_mistakes_count
from benchmark.judges import resolve_judge_profile
from benchmark.transport import create_transport, create_transport_from_config
from benchmark.utils import extract_json_from_response
from benchmark.v2 import resolve_v2_judge_options
from server.models import (
    BatchItem,
    BatchItemResultV1,
    BatchItemResultV2,
    BatchSummary,
    EvaluateResponseV1,
    EvaluateResponseV2,
    MistakeV2,
)

logger = logging.getLogger(__name__)


class EvaluatorService:
    """
    Сервис для оценки качества русского языка в ответах LLM.
    
    Использует модель-судью для анализа текста и выявления ошибок.
    """
    
    def __init__(self):
        """Инициализирует сервис с настройками из профиля судьи (judges.toml) или переменных окружения."""
        resolved_profile = resolve_judge_profile()
        opts = resolve_v2_judge_options(profile=resolved_profile)
        if resolved_profile is not None:
            self.judge_transport = create_transport_from_config(
                resolved_profile.to_transport_config(),
                resolved_profile.transport,
            )
        else:
            self.judge_transport = create_transport("JUDGE_MODEL")
        self.judge_model_name = self.judge_transport.config.model
        self.judge_api_base = self.judge_transport.config.base_url
        self.judge_api_key = self.judge_transport.config.api_key
        self.judge_max_workers = opts["judge_max_workers"]
        self.judge_extra_body = self.judge_transport.config.extra_body
        self.max_retries = self.judge_transport.config.max_retries
        self.retry_delay = self.judge_transport.config.retry_delay
        self._legacy_v1_jinja_env = Environment(loader=FileSystemLoader('legacy_v1/prompts'))
        self.v2_judge = V2Judge(
            self.judge_transport,
            judge_mode=opts["judge_mode"],
            temperature=opts["judge_temperature"],
            verifier_temperature=opts["verifier_temperature"],
        )
        
        logger.info(
            f"EvaluatorService инициализирован: judge_model={self.judge_model_name}, "
            f"mode={opts['judge_mode']}, max_workers={self.judge_max_workers}"
        )
    
    def _normalize_explanations(self, explanations: List[Any]) -> List[str]:
        """Нормализует список объяснений - все элементы должны быть строками."""
        normalized = []
        for item in explanations:
            if isinstance(item, str):
                normalized.append(item)
            elif isinstance(item, dict):
                normalized.append(json.dumps(item, ensure_ascii=False))
            else:
                normalized.append(str(item))
        return normalized
    
    async def evaluate_v1(self, dialog: List[Dict[str, str]], answer: str) -> EvaluateResponseV1:
        """
        Оценивает ответ по методологии V1.
        
        Args:
            dialog: История диалога
            answer: Ответ модели для оценки
            
        Returns:
            Результат оценки с подсчётом ошибок по категориям
        """
        # Загружаем legacy V1 шаблоны
        system_template = self._legacy_v1_jinja_env.get_template('judge_system.jinja2')
        user_template = self._legacy_v1_jinja_env.get_template('judge_user.jinja2')
        system_prompt = system_template.render()
        
        # Подготавливаем данные для промпта
        history_for_judge = dialog[:-1] if len(dialog) > 1 else None
        user_prompt = dialog[-1]["content"]
        
        user_content = user_template.render(
            history=history_for_judge,
            prompt=user_prompt,
            answer=answer
        )
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        # Выполняем запрос к judge модели с ретраями
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                kwargs = {
                    "model": self.judge_model_name,
                    "messages": messages,
                    "api_base": self.judge_api_base,
                    "api_key": self.judge_api_key
                }
                if self.judge_extra_body:
                    kwargs["extra_body"] = self.judge_extra_body
                
                response = await acompletion(**kwargs)
                response_any: Any = response
                response_content = response_any.choices[0].message.content or ""
                result = extract_json_from_response(response_content)
                
                return EvaluateResponseV1(
                    critical_mistakes=result.get("critical_mistakes", 0),
                    mistakes=result.get("mistakes", 0),
                    additional_mistakes=result.get("additional_mistakes", 0),
                    explanation_critical_mistakes=self._normalize_explanations(result.get("explanation_critical_mistakes", [])),
                    explanation_mistakes=self._normalize_explanations(result.get("explanation_mistakes", [])),
                    explanation_additional_mistakes=self._normalize_explanations(result.get("explanation_additional_mistakes", []))
                )
            except Exception as e:
                last_error = e
                logger.warning(f"Ошибка при оценке V1 (попытка {attempt+1}/{self.max_retries}): {e}")
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (attempt + 1))
        
        logger.error(f"Ошибка при оценке V1 после {self.max_retries} попыток: {last_error}")
        if last_error is None:
            raise RuntimeError("Не удалось оценить ответ по V1 по неизвестной причине")
        raise last_error
    
    async def evaluate_v2(self, dialog: List[Dict[str, str]], answer: str) -> EvaluateResponseV2:
        """
        Оценивает ответ по методологии V2.
        
        Args:
            dialog: История диалога
            answer: Ответ модели для оценки
            
        Returns:
            Результат оценки с детальным списком ошибок
        """
        result = await self.v2_judge.evaluate(dialog, answer)
        mistakes = [
            MistakeV2(
                position=error.get("position", []),
                level=error.get("level", 0),
                type=error.get("type", "unknown"),
                explanation=error.get("explanation", "")
            )
            for error in result.mistakes
        ]

        return EvaluateResponseV2(
            mistakes=mistakes,
            mistakes_count=result.mistakes_count,
            splitted_answer=result.splitted_answer
        )
    
    async def evaluate_batch_v1(
        self, 
        items: List[BatchItem],
        progress_callback: Optional[Callable[[], Awaitable[None]]] = None
    ) -> tuple[List[BatchItemResultV1], BatchSummary]:
        """
        Оценивает батч элементов по методологии V1.
        
        Args:
            items: Список элементов для оценки
            progress_callback: Callback для обновления прогресса
            
        Returns:
            Кортеж (результаты, сводка)
        """
        semaphore = asyncio.Semaphore(self.judge_max_workers)
        
        async def process_item(item: BatchItem) -> BatchItemResultV1:
            async with semaphore:
                try:
                    dialog = [{"role": m.role, "content": m.content} for m in item.dialog]
                    result = await self.evaluate_v1(dialog, item.answer)
                    
                    if progress_callback:
                        await progress_callback()
                    
                    return BatchItemResultV1(
                        id=item.id,
                        critical_mistakes=result.critical_mistakes,
                        mistakes=result.mistakes,
                        additional_mistakes=result.additional_mistakes,
                        explanation_critical_mistakes=result.explanation_critical_mistakes,
                        explanation_mistakes=result.explanation_mistakes,
                        explanation_additional_mistakes=result.explanation_additional_mistakes,
                        error=None
                    )
                except Exception as e:
                    logger.error(f"Ошибка при оценке элемента {item.id}: {e}")
                    
                    if progress_callback:
                        await progress_callback()
                    
                    return BatchItemResultV1(
                        id=item.id,
                        critical_mistakes=0,
                        mistakes=0,
                        additional_mistakes=0,
                        explanation_critical_mistakes=[],
                        explanation_mistakes=[],
                        explanation_additional_mistakes=[],
                        error=str(e)
                    )
        
        tasks = [process_item(item) for item in items]
        results = await asyncio.gather(*tasks)
        
        # Сортируем по порядку входных данных
        results_dict = {r.id: r for r in results}
        sorted_results = [results_dict[item.id] for item in items]
        
        # Формируем сводку
        successful = sum(1 for r in sorted_results if r.error is None)
        summary = BatchSummary(
            total=len(items),
            successful=successful,
            failed=len(items) - successful
        )
        
        return sorted_results, summary
    
    async def evaluate_batch_v2(
        self, 
        items: List[BatchItem],
        progress_callback: Optional[Callable[[], Awaitable[None]]] = None
    ) -> tuple[List[BatchItemResultV2], BatchSummary]:
        """
        Оценивает батч элементов по методологии V2.
        
        Args:
            items: Список элементов для оценки
            progress_callback: Callback для обновления прогресса
            
        Returns:
            Кортеж (результаты, сводка)
        """
        semaphore = asyncio.Semaphore(self.judge_max_workers)
        
        async def process_item(item: BatchItem) -> BatchItemResultV2:
            async with semaphore:
                try:
                    dialog = [{"role": m.role, "content": m.content} for m in item.dialog]
                    result = await self.evaluate_v2(dialog, item.answer)
                    
                    if progress_callback:
                        await progress_callback()
                    
                    return BatchItemResultV2(
                        id=item.id,
                        mistakes=result.mistakes,
                        mistakes_count=result.mistakes_count,
                        splitted_answer=result.splitted_answer,
                        error=None
                    )
                except Exception as e:
                    logger.error(f"Ошибка при оценке элемента {item.id}: {e}")
                    
                    if progress_callback:
                        await progress_callback()
                    
                    return BatchItemResultV2(
                        id=item.id,
                        mistakes=[],
                        mistakes_count=build_empty_mistakes_count(),
                        splitted_answer="",
                        error=str(e)
                    )
        
        tasks = [process_item(item) for item in items]
        results = await asyncio.gather(*tasks)
        
        # Сортируем по порядку входных данных
        results_dict = {r.id: r for r in results}
        sorted_results = [results_dict[item.id] for item in items]
        
        # Формируем сводку
        successful = sum(1 for r in sorted_results if r.error is None)
        summary = BatchSummary(
            total=len(items),
            successful=successful,
            failed=len(items) - successful
        )
        
        return sorted_results, summary
