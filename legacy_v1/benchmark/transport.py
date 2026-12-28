"""
Transport Layer для работы с различными LLM API.

Поддерживаемые транспорты:
- litellm: Универсальный клиент через LiteLLM
- google_genai: Прямой доступ к Google GenAI API
- google_genai_batch: Google GenAI Batch API (50% скидка, асинхронная обработка)
"""

import asyncio
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Callable, Tuple

logger = logging.getLogger(__name__)


def parse_optional_float_env(env_name: str) -> Optional[float]:
    """Читает float из переменной окружения; возвращает None, если переменная не задана или пуста."""
    raw = os.getenv(env_name)
    if raw is None or raw.strip() == "":
        return None
    return float(raw.strip())


@dataclass
class TransportConfig:
    """Конфигурация транспорта"""
    model: str
    api_key: str
    base_url: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: int = 8192
    extra_body: Optional[Dict[str, Any]] = None
    max_retries: int = 3
    retry_delay: float = 1.0
    timeout: Optional[float] = None


@dataclass
class GenerateRequest:
    """Запрос на генерацию"""
    id: int
    messages: List[Dict[str, str]]
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


@dataclass
class GenerateResponse:
    """Ответ от генерации"""
    id: int
    content: Optional[str]
    error: Optional[str] = None


@dataclass
class TransportUsageStats:
    """Накопленная статистика расхода транспорта."""
    requests: int = 0
    usage_reported_requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    cost_calculated_requests: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requests": self.requests,
            "usage_reported_requests": self.usage_reported_requests,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "cost_calculated_requests": self.cost_calculated_requests,
        }


class Transport(ABC):
    """Абстрактный базовый класс для транспортов"""
    
    def __init__(self, config: TransportConfig):
        self.config = config
    
    @property
    def is_batch_native(self) -> bool:
        """Возвращает True, если транспорт использует нативный Batch API"""
        return False
    
    @abstractmethod
    async def generate(self, messages: List[Dict[str, str]], 
                       temperature: Optional[float] = None,
                       max_tokens: Optional[int] = None) -> str:
        """Генерирует ответ для одного запроса"""
        pass

    async def generate_with_metadata(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        """Генерирует ответ и возвращает доступные метаданные ответа."""
        content = await self.generate(messages, temperature=temperature, max_tokens=max_tokens)
        return content, {}

    def reset_usage_stats(self) -> None:
        """Сбрасывает накопленную статистику расхода, если транспорт её поддерживает."""

    def get_usage_stats(self) -> Optional[Dict[str, Any]]:
        """Возвращает накопленную статистику расхода, если транспорт её поддерживает."""
        return None
    
    async def generate_batch(self, requests: List[GenerateRequest],
                             progress_callback: Optional[Callable[[], None]] = None) -> List[GenerateResponse]:
        """
        Генерирует ответы для пакета запросов.
        
        По умолчанию эмулирует батч через параллельные вызовы generate().
        Транспорты с нативным Batch API переопределяют этот метод.
        """
        semaphore = asyncio.Semaphore(10)  # Ограничение параллельных запросов
        
        async def process_request(request: GenerateRequest) -> GenerateResponse:
            async with semaphore:
                try:
                    content = await self.generate(
                        request.messages,
                        temperature=request.temperature,
                        max_tokens=request.max_tokens
                    )
                    if progress_callback:
                        progress_callback()
                    return GenerateResponse(id=request.id, content=content)
                except Exception as e:
                    logger.error(f"Ошибка при генерации для запроса {request.id}: {e}")
                    if progress_callback:
                        progress_callback()
                    return GenerateResponse(id=request.id, content=None, error=str(e))
        
        tasks = [process_request(req) for req in requests]
        responses = await asyncio.gather(*tasks)
        return list(responses)


class LiteLLMTransport(Transport):
    """Транспорт через LiteLLM"""
    
    def __init__(self, config: TransportConfig):
        super().__init__(config)
        # Импортируем здесь, чтобы не требовать litellm если не используется
        from litellm import acompletion, completion_cost
        self._acompletion = acompletion
        self._completion_cost = completion_cost
        self._usage_stats = TransportUsageStats()

    @staticmethod
    def _get_value(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, dict):
            return obj.get(key)
        if hasattr(obj, "get"):
            try:
                return obj.get(key)
            except Exception:
                pass
        return getattr(obj, key, None)

    @staticmethod
    def _to_int(value: Any) -> Optional[int]:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _to_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def reset_usage_stats(self) -> None:
        """Сбрасывает накопленную статистику расхода LiteLLM."""
        self._usage_stats = TransportUsageStats()

    def get_usage_stats(self) -> Dict[str, Any]:
        """Возвращает накопленную статистику расхода LiteLLM."""
        return self._usage_stats.to_dict()

    def _extract_response_cost(self, response: Any, messages: List[Dict[str, str]], completion: Optional[str]) -> Optional[float]:
        hidden_params = self._get_value(response, "_hidden_params")
        hidden_cost = self._to_float(self._get_value(hidden_params, "response_cost"))
        if hidden_cost is not None:
            return hidden_cost

        direct_cost = self._to_float(self._get_value(response, "response_cost"))
        if direct_cost is not None:
            return direct_cost

        try:
            return float(self._completion_cost(completion_response=response, model=self.config.model))
        except Exception:
            try:
                return float(self._completion_cost(
                    model=self.config.model,
                    messages=messages,
                    completion=completion or "",
                ))
            except Exception as exc:
                logger.debug("Не удалось рассчитать стоимость LiteLLM ответа: %s", exc)
                return None

    def _record_usage(self, response: Any, messages: List[Dict[str, str]], completion: Optional[str]) -> None:
        self._usage_stats.requests += 1

        usage = self._get_value(response, "usage")
        prompt_tokens = self._to_int(self._get_value(usage, "prompt_tokens"))
        completion_tokens = self._to_int(self._get_value(usage, "completion_tokens"))
        total_tokens = self._to_int(self._get_value(usage, "total_tokens"))
        if total_tokens is None and prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens

        if prompt_tokens is not None or completion_tokens is not None or total_tokens is not None:
            self._usage_stats.usage_reported_requests += 1
            self._usage_stats.prompt_tokens += prompt_tokens or 0
            self._usage_stats.completion_tokens += completion_tokens or 0
            self._usage_stats.total_tokens += total_tokens or 0

        cost = self._extract_response_cost(response, messages, completion)
        if cost is not None:
            self._usage_stats.cost_usd += cost
            self._usage_stats.cost_calculated_requests += 1
    
    async def generate(self, messages: List[Dict[str, str]],
                       temperature: Optional[float] = None,
                       max_tokens: Optional[int] = None) -> str:
        """Генерирует ответ через LiteLLM"""
        content, _ = await self.generate_with_metadata(messages, temperature=temperature, max_tokens=max_tokens)
        return content

    async def generate_with_metadata(self, messages: List[Dict[str, str]],
                                     temperature: Optional[float] = None,
                                     max_tokens: Optional[int] = None) -> Tuple[str, Dict[str, Any]]:
        """Генерирует ответ через LiteLLM и возвращает finish_reason."""
        last_error = None
        
        for attempt in range(self.config.max_retries):
            try:
                effective_temperature = temperature if temperature is not None else self.config.temperature
                kwargs = {
                    "model": self.config.model,
                    "messages": messages,
                    "max_tokens": max_tokens if max_tokens is not None else self.config.max_tokens,
                    "num_retries": 0,
                }
                if effective_temperature is not None:
                    kwargs["temperature"] = effective_temperature
                
                if self.config.timeout is not None:
                    kwargs["timeout"] = self.config.timeout
                if self.config.api_key:
                    kwargs["api_key"] = self.config.api_key
                if self.config.base_url:
                    kwargs["api_base"] = self.config.base_url
                if self.config.extra_body:
                    kwargs["extra_body"] = self.config.extra_body
                
                response = await self._acompletion(**kwargs)
                choice = response.choices[0]
                finish_reason = getattr(choice, "finish_reason", None)
                metadata = {}
                if finish_reason is not None:
                    metadata["finish_reason"] = str(finish_reason)
                reasoning_content = self._get_value(choice.message, "reasoning_content")
                if reasoning_content:
                    metadata["reasoning_content"] = reasoning_content
                usage = self._get_value(response, "usage")
                if usage is not None:
                    usage_dict = {
                        "prompt_tokens": self._to_int(self._get_value(usage, "prompt_tokens")),
                        "completion_tokens": self._to_int(self._get_value(usage, "completion_tokens")),
                        "total_tokens": self._to_int(self._get_value(usage, "total_tokens")),
                    }
                    ptd = self._get_value(usage, "prompt_tokens_details")
                    cached = self._to_int(self._get_value(ptd, "cached_tokens")) if ptd is not None else None
                    if cached is None:
                        cached = self._to_int(self._get_value(usage, "prompt_cache_hit_tokens"))
                    if cached is not None:
                        usage_dict["cached_tokens"] = cached
                    metadata["usage"] = usage_dict
                self._record_usage(response, messages, choice.message.content)
                return choice.message.content, metadata
                
            except Exception as e:
                last_error = e
                logger.warning(f"LiteLLM ошибка (попытка {attempt+1}/{self.config.max_retries}): {e}")
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))
        
        raise last_error


class GoogleGenAITransport(Transport):
    """Транспорт через Google GenAI SDK (прямой доступ)"""
    
    def __init__(self, config: TransportConfig):
        super().__init__(config)
        # Импортируем здесь, чтобы не требовать google-genai если не используется
        from google import genai
        
        client_kwargs = {}
        if config.api_key:
            client_kwargs["api_key"] = config.api_key
        if config.base_url:
            client_kwargs["http_options"] = {"base_url": config.base_url}
        
        self._client = genai.Client(**client_kwargs)
    
    def _convert_messages_to_contents(self, messages: List[Dict[str, str]]) -> Tuple[List[Dict], Optional[str]]:
        """Конвертирует формат messages в формат Google GenAI contents"""
        contents = []
        system_instruction = None
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                system_instruction = content
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": content}]})
            else:  # user
                contents.append({"role": "user", "parts": [{"text": content}]})
        
        return contents, system_instruction
    
    async def generate(self, messages: List[Dict[str, str]],
                       temperature: Optional[float] = None,
                       max_tokens: Optional[int] = None) -> str:
        """Генерирует ответ через Google GenAI"""
        content, _ = await self.generate_with_metadata(messages, temperature=temperature, max_tokens=max_tokens)
        return content

    async def generate_with_metadata(self, messages: List[Dict[str, str]],
                                     temperature: Optional[float] = None,
                                     max_tokens: Optional[int] = None) -> Tuple[str, Dict[str, Any]]:
        """Генерирует ответ через Google GenAI и возвращает finish_reason."""
        last_error = None
        contents, system_instruction = self._convert_messages_to_contents(messages)
        
        for attempt in range(self.config.max_retries):
            try:
                effective_temperature = temperature if temperature is not None else self.config.temperature
                config = {
                    "max_output_tokens": max_tokens if max_tokens is not None else self.config.max_tokens
                }
                if effective_temperature is not None:
                    config["temperature"] = effective_temperature
                
                if system_instruction:
                    config["system_instruction"] = system_instruction
                
                # Google GenAI SDK синхронный, оборачиваем в executor
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(
                    None,
                    lambda: self._client.models.generate_content(
                        model=self.config.model,
                        contents=contents,
                        config=config
                    )
                )

                metadata = {}
                candidates = getattr(response, "candidates", None)
                if candidates:
                    finish_reason = getattr(candidates[0], "finish_reason", None)
                    if finish_reason is not None:
                        metadata["finish_reason"] = getattr(finish_reason, "name", str(finish_reason))

                return response.text, metadata
                
            except Exception as e:
                last_error = e
                logger.warning(f"GoogleGenAI ошибка (попытка {attempt+1}/{self.config.max_retries}): {e}")
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay * (attempt + 1))
        
        raise last_error


class GoogleGenAIBatchTransport(Transport):
    """
    Транспорт через Google GenAI Batch API.
    
    Особенности:
    - 50% скидка от стандартной стоимости
    - Асинхронная обработка (до 24 часов, обычно быстрее)
    - Подходит для больших объемов запросов
    """
    
    def __init__(self, config: TransportConfig):
        super().__init__(config)
        from google import genai
        from google.genai import types
        
        client_kwargs = {}
        if config.api_key:
            client_kwargs["api_key"] = config.api_key
        if config.base_url:
            client_kwargs["http_options"] = {"base_url": config.base_url}
        
        self._client = genai.Client(**client_kwargs)
        self._types = types
    
    @property
    def is_batch_native(self) -> bool:
        return True
    
    def _convert_messages_to_contents(self, messages: List[Dict[str, str]]) -> Tuple[List[Dict], Optional[str]]:
        """Конвертирует формат messages в формат Google GenAI contents"""
        contents = []
        system_instruction = None
        
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            
            if role == "system":
                system_instruction = content
            elif role == "assistant":
                contents.append({"role": "model", "parts": [{"text": content}]})
            else:  # user
                contents.append({"role": "user", "parts": [{"text": content}]})
        
        return contents, system_instruction
    
    async def generate(self, messages: List[Dict[str, str]],
                       temperature: Optional[float] = None,
                       max_tokens: Optional[int] = None) -> str:
        """
        Для одиночных запросов используем обычный API.
        Batch API имеет смысл только для пакетов.
        """
        # Fallback на обычный API для одиночных запросов
        contents, system_instruction = self._convert_messages_to_contents(messages)
        
        effective_temperature = temperature if temperature is not None else self.config.temperature
        config = {
            "max_output_tokens": max_tokens if max_tokens is not None else self.config.max_tokens
        }
        if effective_temperature is not None:
            config["temperature"] = effective_temperature
        
        if system_instruction:
            config["system_instruction"] = system_instruction
        
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None,
            lambda: self._client.models.generate_content(
                model=self.config.model,
                contents=contents,
                config=config
            )
        )
        
        return response.text
    
    async def generate_batch(self, requests: List[GenerateRequest],
                             progress_callback: Optional[Callable[[], None]] = None) -> List[GenerateResponse]:
        """
        Использует Google GenAI Batch API для обработки пакета запросов.
        """
        if not requests:
            return []
        
        logger.info(f"Создание Batch Job для {len(requests)} запросов...")
        
        # Подготавливаем inline requests
        inline_requests = []
        for req in requests:
            contents, system_instruction = self._convert_messages_to_contents(req.messages)
            
            effective_temperature = req.temperature if req.temperature is not None else self.config.temperature
            request_config = {
                "max_output_tokens": req.max_tokens if req.max_tokens is not None else self.config.max_tokens
            }
            if effective_temperature is not None:
                request_config["temperature"] = effective_temperature
            
            request_data = {
                "contents": contents
            }
            
            if system_instruction:
                request_data["config"] = {
                    "system_instruction": {"parts": [{"text": system_instruction}]},
                    **request_config
                }
            else:
                request_data["config"] = request_config
            
            inline_requests.append(request_data)
        
        # Создаем batch job
        loop = asyncio.get_event_loop()
        batch_job = await loop.run_in_executor(
            None,
            lambda: self._client.batches.create(
                model=self.config.model,
                src=inline_requests,
                config={"display_name": f"benchmark-batch-{int(time.time())}"}
            )
        )
        
        job_name = batch_job.name
        logger.info(f"Batch Job создан: {job_name}")
        
        # Ожидаем завершения
        completed_states = {'JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED'}
        poll_interval = 10  # секунд
        
        while True:
            batch_job = await loop.run_in_executor(
                None,
                lambda: self._client.batches.get(name=job_name)
            )
            
            state = batch_job.state.name if hasattr(batch_job.state, 'name') else str(batch_job.state)
            
            if state in completed_states:
                break
            
            logger.info(f"Batch Job статус: {state}, ожидание {poll_interval}с...")
            await asyncio.sleep(poll_interval)
        
        logger.info(f"Batch Job завершен со статусом: {state}")
        
        # Обрабатываем результаты
        responses = []
        
        if state == 'JOB_STATE_SUCCEEDED':
            if batch_job.dest and batch_job.dest.inlined_responses:
                for i, inline_response in enumerate(batch_job.dest.inlined_responses):
                    if progress_callback:
                        progress_callback()
                    
                    if inline_response.response:
                        try:
                            text = inline_response.response.text
                            responses.append(GenerateResponse(id=requests[i].id, content=text))
                        except Exception as e:
                            responses.append(GenerateResponse(
                                id=requests[i].id, 
                                content=None, 
                                error=f"Ошибка извлечения ответа: {e}"
                            ))
                    elif inline_response.error:
                        responses.append(GenerateResponse(
                            id=requests[i].id,
                            content=None,
                            error=str(inline_response.error)
                        ))
                    else:
                        responses.append(GenerateResponse(
                            id=requests[i].id,
                            content=None,
                            error="Пустой ответ"
                        ))
            else:
                # Результаты в файле
                logger.warning("Результаты в файле - требуется скачивание")
                for i, req in enumerate(requests):
                    responses.append(GenerateResponse(
                        id=req.id,
                        content=None,
                        error="Результаты в файле, не поддерживается"
                    ))
        else:
            # Job failed
            error_msg = f"Batch Job завершился с ошибкой: {state}"
            if hasattr(batch_job, 'error') and batch_job.error:
                error_msg += f" - {batch_job.error}"
            
            for req in requests:
                if progress_callback:
                    progress_callback()
                responses.append(GenerateResponse(id=req.id, content=None, error=error_msg))
        
        return responses


def create_transport_from_config(config: TransportConfig, transport_type: str) -> Transport:
    """Создает транспорт из готовой конфигурации."""
    normalized_transport_type = transport_type.strip().lower()

    if normalized_transport_type == "litellm":
        return LiteLLMTransport(config)
    if normalized_transport_type == "google_genai":
        return GoogleGenAITransport(config)
    if normalized_transport_type == "google_genai_batch":
        return GoogleGenAIBatchTransport(config)

    raise ValueError(f"Неизвестный тип транспорта: {transport_type}")


def create_transport(prefix: str) -> Transport:
    """
    Фабрика для создания транспорта на основе переменных окружения.
    
    Args:
        prefix: Префикс переменных окружения (TEST_MODEL или JUDGE_MODEL)
    
    Returns:
        Экземпляр Transport
    """
    transport_type = os.getenv(f"{prefix}_TRANSPORT", "litellm").lower()
    default_max_tokens = "131072" if prefix == "JUDGE_MODEL" else "8192"
    default_timeout = "3600" if prefix == "JUDGE_MODEL" else "600"
    
    config = TransportConfig(
        model=os.getenv(f"{prefix}_NAME", ""),
        api_key=os.getenv(f"{prefix}_API_KEY", ""),
        base_url=os.getenv(f"{prefix}_BASE_URL"),
        temperature=parse_optional_float_env(f"{prefix}_TEMPERATURE"),
        max_tokens=int(os.getenv(f"{prefix}_MAX_TOKENS", default_max_tokens)),
        max_retries=int(os.getenv("MAX_RETRIES", "3")),
        retry_delay=float(os.getenv("RETRY_DELAY", "1.0")),
        timeout=float(os.getenv(f"{prefix}_TIMEOUT", default_timeout)),
    )
    
    # Парсим extra_body если есть
    extra_body_str = os.getenv(f"{prefix}_EXTRA_BODY")
    if extra_body_str:
        config.extra_body = json.loads(extra_body_str)
    
    logger.info(f"Создание транспорта {transport_type} для {prefix}")
    return create_transport_from_config(config, transport_type)
