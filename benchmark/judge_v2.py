import asyncio
import copy
import json
import logging
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from jinja2 import Environment, FileSystemLoader

from benchmark.transport import Transport
from benchmark.utils import extract_json_from_response, split_into_numbered_sentences

logger = logging.getLogger(__name__)

JUDGE_RESPONSE_LOG_LIMIT = 12000
VALID_JUDGE_MODES = ("single", "high_compute", "legacy")
DEFAULT_HC_TEMPERATURE: Optional[float] = None
DEFAULT_JUDGE_RETRY_DELAYS: tuple[float, ...] = (1.0, 10.0, 30.0, 60.0)
HC_PASS1B_ALLOWED_TYPES = (
    "tautology",
    "incorrect_agreement",
    "punctuation",
    "wrong_capitalization",
    "spelling",
)
HC_PASS1C_ALLOWED_TYPES = (
    "lexical",
    "calque",
    "syntax",
)


def merge_hc_candidates(
    base: List[Dict[str, Any]],
    extra: List[Dict[str, Any]],
    allowed_types: Sequence[str] = HC_PASS1B_ALLOWED_TYPES,
) -> tuple[List[Dict[str, Any]], int]:
    """Объединяет кандидатов Pass 1a и специализированного прохода без дубликатов по (position, type)."""
    def _pos_key(pos: Any) -> tuple:
        if isinstance(pos, list):
            return tuple(pos)
        return (pos,)

    allowed_set = set(allowed_types)
    merged = list(base)
    existing = {(_pos_key(c.get("position")), c.get("type")) for c in base}
    added = 0
    for c in extra:
        if c.get("type") not in allowed_set:
            continue
        key = (_pos_key(c.get("position")), c.get("type"))
        if key in existing:
            continue
        existing.add(key)
        merged.append(c)
        added += 1
    return merged, added


def build_empty_mistakes_count() -> Dict[str, int]:
    return {"1": 0, "2": 0, "3": 0}


def normalize_mistakes_list(parsed: Any) -> tuple[List[Dict[str, Any]], Dict[str, int]]:
    if not isinstance(parsed, list):
        if isinstance(parsed, dict) and "items" in parsed:
            parsed = parsed["items"]
        else:
            logger.warning(f"Judge v2 вернул не список: {type(parsed)}")
            parsed = []

    normalized_result_list = parsed if isinstance(parsed, list) else []
    mistakes_count = build_empty_mistakes_count()
    mistakes: List[Dict[str, Any]] = []
    for mistake in normalized_result_list:
        if not isinstance(mistake, dict):
            continue
        level = mistake.get("level")
        if level in [1, 2, 3]:
            mistakes_count[str(level)] += 1
        mistakes.append({
            "position": mistake.get("position", []),
            "level": mistake.get("level", 0),
            "type": mistake.get("type", "unknown"),
            "explanation": mistake.get("explanation", ""),
        })
    return mistakes, mistakes_count


def format_judge_response_for_warning(
    raw_response_content: Optional[str],
    parsed_response: Optional[Any],
    response_metadata: Optional[Dict[str, Any]],
) -> str:
    stop_reason = None
    if response_metadata:
        stop_reason = response_metadata.get("finish_reason") or response_metadata.get("stop_reason")

    parts = [
        "",
        "=" * 70,
        "ОТВЕТ СУДЬИ, КОТОРЫЙ НЕ УДАЛОСЬ ОБРАБОТАТЬ",
        "=" * 70,
        f"Причина остановки: {stop_reason or '<не указана в метаданных ответа>'}",
    ]

    if raw_response_content is None:
        parts.append("Raw ответ не получен: ошибка произошла до ответа judge-модели.")
    else:
        raw_response_text = raw_response_content.strip() or "<пустой ответ>"
        if len(raw_response_text) > JUDGE_RESPONSE_LOG_LIMIT:
            raw_response_text = (
                f"{raw_response_text[:JUDGE_RESPONSE_LOG_LIMIT]}\n"
                f"... [обрезано, всего символов: {len(raw_response_content)}]"
            )
        parts.extend([
            "Raw ответ:",
            raw_response_text,
        ])

    if parsed_response is not None:
        try:
            parsed_response_text = json.dumps(parsed_response, ensure_ascii=False, indent=2)
        except TypeError:
            parsed_response_text = str(parsed_response)
        if len(parsed_response_text) > JUDGE_RESPONSE_LOG_LIMIT:
            parsed_response_text = (
                f"{parsed_response_text[:JUDGE_RESPONSE_LOG_LIMIT]}\n"
                f"... [обрезано, всего символов: {len(parsed_response_text)}]"
            )
        parts.extend([
            "Распарсенный JSON:",
            parsed_response_text,
        ])

    parts.append("=" * 70)
    return "\n".join(parts)


@dataclass
class V2JudgeResult:
    mistakes: List[Dict[str, Any]]
    mistakes_count: Dict[str, int]
    splitted_answer: str
    raw_judge_response_text: Optional[str] = None
    rendered_user_prompt: Optional[str] = None
    judge_passes_meta: Optional[List[Dict[str, Any]]] = None

    def to_dict(self, include_debug: bool = True) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "mistakes": self.mistakes,
            "mistakes_count": self.mistakes_count,
            "splitted_answer": self.splitted_answer,
        }
        if include_debug and self.raw_judge_response_text is not None:
            result["raw_judge_response_text"] = self.raw_judge_response_text
        if include_debug and self.rendered_user_prompt is not None:
            result["rendered_user_prompt"] = self.rendered_user_prompt
        if self.judge_passes_meta is not None:
            result["judge_passes_meta"] = self.judge_passes_meta
        return result


class V2Judge:
    def __init__(
        self,
        transport: Transport,
        debug_logs: int = 0,
        judge_mode: str = "single",
        temperature: Optional[float] = None,
        verifier_temperature: Optional[float] = None,
        save_reasoning_dir: Optional[Path] = None,
    ):
        if judge_mode not in VALID_JUDGE_MODES:
            raise ValueError(f"Неизвестный режим judge_mode='{judge_mode}'. Допустимы: {VALID_JUDGE_MODES}")

        self.transport = self._clone_transport(transport)
        self.retry_delays: tuple[float, ...] = DEFAULT_JUDGE_RETRY_DELAYS
        self.max_retries = max(len(self.retry_delays) + 1, self.transport.config.max_retries)
        self.retry_delay = self.transport.config.retry_delay
        self.transport.config.max_retries = 1
        self.debug_logs = debug_logs
        self.judge_mode = judge_mode
        if temperature is not None:
            self.temperature: Optional[float] = float(temperature)
        else:
            self.temperature = None
        self.verifier_temperature: Optional[float] = (
            float(verifier_temperature) if verifier_temperature is not None else self.temperature
        )
        self.save_reasoning_dir = Path(save_reasoning_dir) if save_reasoning_dir else None

        self._jinja_env = Environment(loader=FileSystemLoader("prompts"))
        self._legacy_system_template = self._jinja_env.get_template("judge_system_v2.jinja")
        self._compact_system_template = self._jinja_env.get_template("judge_v2/compact_system.jinja")
        self._hc_system_base_template = self._jinja_env.get_template("judge_v2/hc_system_base.jinja")
        self._hc_pass1_template = self._jinja_env.get_template("judge_v2/hc_pass1.jinja")
        self._hc_pass1b_template = self._jinja_env.get_template("judge_v2/hc_pass1b_proofreader.jinja")
        self._hc_pass1c_template = self._jinja_env.get_template("judge_v2/hc_pass1c_editor.jinja")
        self._hc_verifier_template = self._jinja_env.get_template("judge_v2/hc_verifier.jinja")
        self._user_template = self._jinja_env.get_template("judge_user_v2.jinja")

    @staticmethod
    def _clone_transport(transport: Transport) -> Transport:
        config = copy.deepcopy(transport.config)
        return type(transport)(config)

    def _save_reasoning(self, trace_label: Optional[str], pass_name: str, reasoning: Optional[str]) -> None:
        if not self.save_reasoning_dir or not reasoning:
            return
        self.save_reasoning_dir.mkdir(parents=True, exist_ok=True)
        safe_label = (trace_label or f"trace_{int(time.time() * 1000)}").replace("/", "_").replace("\\", "_")
        out_path = self.save_reasoning_dir / f"{safe_label}__{pass_name}.txt"
        out_path.write_text(reasoning, encoding="utf-8")

    async def _call_json_with_retries(
        self,
        messages: List[Dict[str, str]],
        pass_name: str,
        trace_label: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> tuple[List[Dict[str, Any]], Dict[str, int], str, Dict[str, Any]]:
        effective_temp = self.temperature if temperature is None else temperature
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            raw_response_content: Optional[str] = None
            response_metadata: Dict[str, Any] = {}
            result_list: Optional[Any] = None
            try:
                raw_response_content, response_metadata = await self.transport.generate_with_metadata(
                    messages,
                    temperature=effective_temp,
                )
                self._save_reasoning(trace_label, pass_name, response_metadata.get("reasoning_content"))
                result_list = extract_json_from_response(raw_response_content)
                mistakes, mistakes_count = normalize_mistakes_list(result_list)
                return mistakes, mistakes_count, raw_response_content, response_metadata
            except Exception as exc:
                last_error = exc
                error_message = (
                    f"Ошибка при оценке v2 [{self.judge_mode}/{pass_name}] "
                    f"(попытка {attempt + 1}/{self.max_retries}): {exc}"
                )
                if result_list is not None:
                    error_message += f"\nТип ответа: {type(result_list)}"
                    error_message += f"\nСодержимое (первые 500 симв.): {str(result_list)[:500]}"
                error_message += format_judge_response_for_warning(
                    raw_response_content,
                    result_list,
                    response_metadata,
                )
                logger.warning(error_message)
                if attempt < self.max_retries - 1:
                    base_delay = self.retry_delays[min(attempt, len(self.retry_delays) - 1)]
                    jitter = random.uniform(0.0, 2.0) if base_delay >= 10.0 else 0.0
                    sleep_sec = base_delay + jitter
                    logger.warning(
                        f"Повтор [{self.judge_mode}/{pass_name}] через {sleep_sec:.1f}с "
                        f"(следующая попытка {attempt + 2}/{self.max_retries})"
                    )
                    await asyncio.sleep(sleep_sec)

        raise RuntimeError(f"Не удалось оценить ответ судьей v2 ({self.judge_mode}/{pass_name}): {last_error}") from last_error

    async def evaluate(
        self,
        dialog: List[Dict[str, str]],
        answer: str,
        semaphore: Optional[asyncio.Semaphore] = None,
        trace_label: Optional[str] = None,
        splitted_answer: Optional[str] = None,
    ) -> V2JudgeResult:
        if semaphore is None:
            return await self._evaluate_impl(
                dialog, answer, trace_label=trace_label, splitted_answer=splitted_answer
            )

        # Hold semaphore at dialog level so High-Compute passes reuse KV-cache back-to-back.
        async with semaphore:
            return await self._evaluate_impl(
                dialog, answer, trace_label=trace_label, splitted_answer=splitted_answer
            )

    async def _evaluate_impl(
        self,
        dialog: List[Dict[str, str]],
        answer: str,
        trace_label: Optional[str] = None,
        splitted_answer: Optional[str] = None,
    ) -> V2JudgeResult:
        history_for_judge = dialog[:-1] if len(dialog) > 1 else None
        user_prompt = dialog[-1]["content"]
        resolved_splitted = (
            splitted_answer if isinstance(splitted_answer, str) and splitted_answer else split_into_numbered_sentences(answer)
        )
        user_content = self._user_template.render(
            history=history_for_judge,
            prompt=user_prompt,
            splitted_answer=resolved_splitted,
        )

        if self.judge_mode == "high_compute":
            return await self._evaluate_high_compute(user_content, resolved_splitted, trace_label=trace_label)

        system_prompt = (
            self._legacy_system_template.render()
            if self.judge_mode == "legacy"
            else self._compact_system_template.render()
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
        mistakes, mistakes_count, raw_response_content, _ = await self._call_json_with_retries(
            messages,
            pass_name=self.judge_mode,
            trace_label=trace_label,
        )
        return V2JudgeResult(
            mistakes=mistakes,
            mistakes_count=mistakes_count,
            splitted_answer=resolved_splitted,
            raw_judge_response_text=raw_response_content if self.debug_logs >= 1 else None,
            rendered_user_prompt=user_content if self.debug_logs >= 2 else None,
        )

    async def _evaluate_high_compute(
        self,
        user_content: str,
        splitted_answer: str,
        trace_label: Optional[str] = None,
    ) -> V2JudgeResult:
        """High-Compute 3+1 mode: Pass 1a (warms KV-cache) -> parallel Pass 1b (Proofreader) & Pass 1c (Editor) -> balanced Verifier."""
        sys_base = self._hc_system_base_template.render()
        pass1_prompt = self._hc_pass1_template.render()
        pass1b_prompt = self._hc_pass1b_template.render()
        pass1c_prompt = self._hc_pass1c_template.render()

        # Pass 1a: broad high-recall sweep warming the [system + user_content] KV-cache
        t0 = time.monotonic()
        pass1_messages = [
            {"role": "system", "content": sys_base},
            {"role": "user", "content": user_content},
            {"role": "user", "content": pass1_prompt},
        ]
        pass1a_candidates, _, raw_pass1, meta_pass1 = await self._call_json_with_retries(
            pass1_messages,
            pass_name="pass1",
            trace_label=trace_label,
        )
        pass1_elapsed = round(time.monotonic() - t0, 2)
        passes_meta: List[Dict[str, Any]] = [
            {
                "pass": "pass1",
                "out_count": len(pass1a_candidates),
                "elapsed_sec": pass1_elapsed,
                "cached_tokens": (meta_pass1.get("usage") or {}).get("cached_tokens"),
            }
        ]

        # Pass 1b (Proofreader) & Pass 1c (Editor): run concurrently on the already-warm KV-cache
        pass1b_messages = [
            {"role": "system", "content": sys_base},
            {"role": "user", "content": user_content},
            {"role": "user", "content": pass1b_prompt},
        ]
        pass1c_messages = [
            {"role": "system", "content": sys_base},
            {"role": "user", "content": user_content},
            {"role": "user", "content": pass1c_prompt},
        ]

        async def _run_pass1b():
            tb = time.monotonic()
            cands, _, raw, meta = await self._call_json_with_retries(
                pass1b_messages,
                pass_name="pass1b_proofreader",
                trace_label=trace_label,
            )
            return cands, raw, meta, round(time.monotonic() - tb, 2)

        async def _run_pass1c():
            tc = time.monotonic()
            cands, _, raw, meta = await self._call_json_with_retries(
                pass1c_messages,
                pass_name="pass1c_editor",
                trace_label=trace_label,
            )
            return cands, raw, meta, round(time.monotonic() - tc, 2)

        (pass1b_candidates, raw_pass1b, meta_pass1b, pass1b_elapsed), (
            pass1c_candidates,
            raw_pass1c,
            meta_pass1c,
            pass1c_elapsed,
        ) = await asyncio.gather(_run_pass1b(), _run_pass1c())

        candidates, pass1b_added = merge_hc_candidates(
            pass1a_candidates, pass1b_candidates, allowed_types=HC_PASS1B_ALLOWED_TYPES
        )
        candidates, pass1c_added = merge_hc_candidates(
            candidates, pass1c_candidates, allowed_types=HC_PASS1C_ALLOWED_TYPES
        )
        passes_meta.append(
            {
                "pass": "pass1b_proofreader",
                "out_count": len(pass1b_candidates),
                "added_count": pass1b_added,
                "elapsed_sec": pass1b_elapsed,
                "cached_tokens": (meta_pass1b.get("usage") or {}).get("cached_tokens"),
            }
        )
        passes_meta.append(
            {
                "pass": "pass1c_editor",
                "out_count": len(pass1c_candidates),
                "added_count": pass1c_added,
                "elapsed_sec": pass1c_elapsed,
                "cached_tokens": (meta_pass1c.get("usage") or {}).get("cached_tokens"),
            }
        )

        if not candidates:
            return V2JudgeResult(
                mistakes=[],
                mistakes_count=build_empty_mistakes_count(),
                splitted_answer=splitted_answer,
                raw_judge_response_text=raw_pass1 if self.debug_logs >= 1 else None,
                rendered_user_prompt=user_content if self.debug_logs >= 2 else None,
                judge_passes_meta=passes_meta,
            )

        # Pass 2: balanced KEEP-first Verifier reusing the exact same [system + user_content] prefix
        t1 = time.monotonic()
        candidates_json = json.dumps(candidates, ensure_ascii=False, indent=2)
        verifier_prompt = self._hc_verifier_template.render(candidates_json=candidates_json)
        verifier_messages = [
            {"role": "system", "content": sys_base},
            {"role": "user", "content": user_content},
            {"role": "user", "content": verifier_prompt},
        ]
        final_mistakes, final_count, raw_verifier, meta_verifier = await self._call_json_with_retries(
            verifier_messages,
            pass_name="verifier",
            trace_label=trace_label,
            temperature=self.verifier_temperature,
        )
        verifier_elapsed = round(time.monotonic() - t1, 2)
        passes_meta.append(
            {
                "pass": "verifier",
                "in_count": len(candidates),
                "out_count": len(final_mistakes),
                "elapsed_sec": verifier_elapsed,
                "cached_tokens": (meta_verifier.get("usage") or {}).get("cached_tokens"),
            }
        )

        return V2JudgeResult(
            mistakes=final_mistakes,
            mistakes_count=final_count,
            splitted_answer=splitted_answer,
            raw_judge_response_text=raw_verifier if self.debug_logs >= 1 else None,
            rendered_user_prompt=user_content if self.debug_logs >= 2 else None,
            judge_passes_meta=passes_meta,
        )
