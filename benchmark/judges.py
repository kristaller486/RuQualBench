import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from benchmark.judge_v2 import VALID_JUDGE_MODES
from benchmark.transport import TransportConfig, parse_optional_float_env


LOCAL_JUDGES_FILE = Path("judges.toml")
DEFAULT_JUDGES_FILE = Path("judges.default.toml")


@dataclass(frozen=True)
class JudgeProfile:
    name: str
    source_file: Path
    transport: str
    model: str
    api_key_env: str
    api_key: str
    base_url: Optional[str] = None
    judge_mode: Optional[str] = None
    temperature: Optional[float] = None
    verifier_temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    max_workers: Optional[int] = None
    timeout: Optional[float] = None
    extra_body: Optional[Dict[str, Any]] = None

    def to_transport_config(self, model_override: Optional[str] = None) -> TransportConfig:
        resolved_model = (model_override or self.model).strip()
        if not resolved_model:
            raise ValueError(f"Модель для профиля судьи '{self.name}' не может быть пустой")
        resolved_temp = (
            self.temperature
            if self.temperature is not None
            else parse_optional_float_env("JUDGE_MODEL_TEMPERATURE")
        )
        resolved_max_tokens = (
            self.max_tokens
            if self.max_tokens is not None
            else int(os.getenv("JUDGE_MODEL_MAX_TOKENS", "131072"))
        )
        resolved_timeout = (
            self.timeout
            if self.timeout is not None
            else float(os.getenv("JUDGE_MODEL_TIMEOUT", "3600"))
        )
        return TransportConfig(
            model=resolved_model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            extra_body=dict(self.extra_body) if self.extra_body else None,
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            retry_delay=float(os.getenv("RETRY_DELAY", "1.0")),
            timeout=resolved_timeout,
        )


def _has_effective_toml_content(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped_line = line.strip()
        if stripped_line and not stripped_line.startswith("#"):
            return True
    return False


def resolve_judges_file(judges_file: Optional[Path] = None) -> Path:
    if judges_file is not None:
        return judges_file
    if _has_effective_toml_content(LOCAL_JUDGES_FILE):
        return LOCAL_JUDGES_FILE
    return DEFAULT_JUDGES_FILE


def _load_toml_file(file_path: Path) -> Dict[str, Any]:
    if not file_path.exists():
        raise FileNotFoundError(f"Файл профилей судей не найден: {file_path}")
    if not _has_effective_toml_content(file_path):
        raise ValueError(f"Файл профилей судей пуст: {file_path}")
    with open(file_path, "rb") as file:
        return tomllib.load(file)


def resolve_default_judge_name(judges_file: Optional[Path] = None) -> Optional[str]:
    source_file = resolve_judges_file(judges_file)
    if not _has_effective_toml_content(source_file):
        return None
    raw_data = _load_toml_file(source_file)
    default_judge = raw_data.get("default_judge")
    if default_judge is None:
        return None
    if not isinstance(default_judge, str) or not default_judge.strip():
        raise ValueError(f"Поле default_judge в {source_file} должно быть непустой строкой")
    return default_judge.strip()


def _parse_optional_number(raw: Any, field_name: str, profile_name: str) -> Optional[float]:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Поле {field_name} у профиля судьи '{profile_name}' должно быть числом")
    return float(raw)


def _parse_optional_int(raw: Any, field_name: str, profile_name: str) -> Optional[int]:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"Поле {field_name} у профиля судьи '{profile_name}' должно быть целым числом")
    return int(raw)


def load_judge_profile(profile_name: str, judges_file: Optional[Path] = None) -> JudgeProfile:
    profile_name = profile_name.strip()
    if not profile_name:
        raise ValueError("Имя профиля судьи не может быть пустым")

    source_file = resolve_judges_file(judges_file)
    raw_data = _load_toml_file(source_file)
    raw_judges = raw_data.get("judges")
    if not isinstance(raw_judges, dict) or not raw_judges:
        raise ValueError(f"Файл {source_file} должен содержать непустую таблицу [judges]")

    raw_profile = raw_judges.get(profile_name)
    if raw_profile is None:
        available = ", ".join(sorted(raw_judges))
        raise ValueError(f"Профиль судьи '{profile_name}' не найден в {source_file}. Доступны: {available}")
    if not isinstance(raw_profile, dict):
        raise ValueError(f"Профиль судьи '{profile_name}' должен быть TOML-таблицей")
    if "api_key" in raw_profile:
        raise ValueError(f"Профиль судьи '{profile_name}' должен использовать api_key_env вместо api_key")

    transport = raw_profile.get("transport", "litellm")
    model = raw_profile.get("model")
    api_key_env = raw_profile.get("api_key_env")
    base_url = raw_profile.get("base_url")
    judge_mode = raw_profile.get("judge_mode")
    extra_body = raw_profile.get("extra_body")

    if not isinstance(transport, str) or not transport.strip():
        raise ValueError(f"Поле transport у профиля судьи '{profile_name}' должно быть непустой строкой")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"Поле model у профиля судьи '{profile_name}' должно быть непустой строкой")
    if not isinstance(api_key_env, str) or not api_key_env.strip():
        raise ValueError(f"Поле api_key_env у профиля судьи '{profile_name}' должно быть непустой строкой")
    if base_url is not None and not isinstance(base_url, str):
        raise ValueError(f"Поле base_url у профиля судьи '{profile_name}' должно быть строкой")
    if judge_mode is not None:
        if not isinstance(judge_mode, str) or judge_mode.strip().lower() not in VALID_JUDGE_MODES:
            raise ValueError(
                f"Поле judge_mode у профиля судьи '{profile_name}' должно быть одним из: {', '.join(VALID_JUDGE_MODES)}"
            )
        judge_mode = judge_mode.strip().lower()
    if extra_body is not None and not isinstance(extra_body, dict):
        raise ValueError(f"Поле extra_body у профиля судьи '{profile_name}' должно быть TOML-таблицей")

    temperature = _parse_optional_number(raw_profile.get("temperature"), "temperature", profile_name)
    verifier_temperature = _parse_optional_number(
        raw_profile.get("verifier_temperature"), "verifier_temperature", profile_name
    )
    max_tokens = _parse_optional_int(raw_profile.get("max_tokens"), "max_tokens", profile_name)
    max_workers = _parse_optional_int(raw_profile.get("max_workers"), "max_workers", profile_name)
    timeout = _parse_optional_number(raw_profile.get("timeout"), "timeout", profile_name)

    api_key = os.getenv(api_key_env.strip())
    if not api_key:
        raise ValueError(
            f"Для профиля судьи '{profile_name}' не задана переменная окружения {api_key_env.strip()}. "
            "Добавьте ее в .env."
        )

    return JudgeProfile(
        name=profile_name,
        source_file=source_file,
        transport=transport.strip(),
        model=model.strip(),
        api_key_env=api_key_env.strip(),
        api_key=api_key,
        base_url=base_url,
        judge_mode=judge_mode,
        temperature=temperature,
        verifier_temperature=verifier_temperature,
        max_tokens=max_tokens,
        max_workers=max_workers,
        timeout=timeout,
        extra_body=extra_body,
    )


def resolve_judge_profile(
    judge_profile: Optional[str] = None,
    judges_file: Optional[Path] = None,
    judge_model_name: Optional[str] = None,
) -> Optional[JudgeProfile]:
    """Разрешает профиль судьи: явный --judge / JUDGE_PROFILE > default_judge из TOML (если не передан --judge-model)."""
    explicit_name = judge_profile or os.getenv("JUDGE_PROFILE")
    if explicit_name is not None and explicit_name.strip() != "":
        return load_judge_profile(explicit_name.strip(), judges_file=judges_file)

    if judge_model_name:
        return None

    default_name = resolve_default_judge_name(judges_file=judges_file)
    if default_name:
        return load_judge_profile(default_name, judges_file=judges_file)

    return None
