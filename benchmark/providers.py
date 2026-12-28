import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from benchmark.transport import TransportConfig, parse_optional_float_env


LOCAL_PROVIDERS_FILE = Path("providers.toml")
DEFAULT_PROVIDERS_FILE = Path("providers.default.toml")


@dataclass(frozen=True)
class TestProvider:
    name: str
    source_file: Path
    transport: str
    api_key_env: str
    api_key: str
    litellm_prefix: Optional[str] = None
    base_url: Optional[str] = None
    extra_body: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = None

    def resolve_model_name(self, model_name: str) -> str:
        model_name = model_name.strip()
        if not model_name:
            raise ValueError("Имя модели не может быть пустым")
        if self.litellm_prefix and not model_name.startswith(self.litellm_prefix):
            return f"{self.litellm_prefix}{model_name}"
        return model_name

    def to_transport_config(
        self,
        model_name: str,
        temperature: Optional[float] = None,
    ) -> TransportConfig:
        resolved_model_name = self.resolve_model_name(model_name)
        if temperature is not None:
            resolved_temperature: Optional[float] = float(temperature)
        elif self.temperature is not None:
            resolved_temperature = self.temperature
        else:
            resolved_temperature = parse_optional_float_env("TEST_MODEL_TEMPERATURE")
        return TransportConfig(
            model=resolved_model_name,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=resolved_temperature,
            max_tokens=int(os.getenv("TEST_MODEL_MAX_TOKENS", "8192")),
            extra_body=dict(self.extra_body) if self.extra_body else None,
            max_retries=int(os.getenv("MAX_RETRIES", "3")),
            retry_delay=float(os.getenv("RETRY_DELAY", "1.0")),
            timeout=float(os.getenv("TEST_MODEL_TIMEOUT", "600")),
        )


def _has_effective_toml_content(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped_line = line.strip()
        if stripped_line and not stripped_line.startswith("#"):
            return True
    return False


def resolve_providers_file(providers_file: Optional[Path] = None) -> Path:
    if providers_file is not None:
        return providers_file

    if _has_effective_toml_content(LOCAL_PROVIDERS_FILE):
        return LOCAL_PROVIDERS_FILE

    return DEFAULT_PROVIDERS_FILE


def _load_toml_file(file_path: Path) -> Dict[str, Any]:
    if not file_path.exists():
        raise FileNotFoundError(f"Файл провайдеров не найден: {file_path}")
    if not _has_effective_toml_content(file_path):
        raise ValueError(f"Файл провайдеров пуст: {file_path}")

    with open(file_path, "rb") as file:
        return tomllib.load(file)


def load_test_provider(provider_name: str, providers_file: Optional[Path] = None) -> TestProvider:
    provider_name = provider_name.strip()
    if not provider_name:
        raise ValueError("Имя провайдера не может быть пустым")

    source_file = resolve_providers_file(providers_file)
    raw_data = _load_toml_file(source_file)
    raw_providers = raw_data.get("providers")
    if not isinstance(raw_providers, dict) or not raw_providers:
        raise ValueError(f"Файл {source_file} должен содержать непустую таблицу [providers]")

    raw_provider = raw_providers.get(provider_name)
    if raw_provider is None:
        available = ", ".join(sorted(raw_providers))
        raise ValueError(f"Провайдер '{provider_name}' не найден в {source_file}. Доступны: {available}")
    if not isinstance(raw_provider, dict):
        raise ValueError(f"Провайдер '{provider_name}' должен быть TOML-таблицей")
    if "api_key" in raw_provider:
        raise ValueError(f"Провайдер '{provider_name}' должен использовать api_key_env вместо api_key")

    transport = raw_provider.get("transport", "litellm")
    api_key_env = raw_provider.get("api_key_env")
    litellm_prefix = raw_provider.get("litellm_prefix")
    base_url = raw_provider.get("base_url")
    extra_body = raw_provider.get("extra_body")
    temperature = raw_provider.get("temperature")

    if not isinstance(transport, str) or not transport.strip():
        raise ValueError(f"Поле transport у провайдера '{provider_name}' должно быть непустой строкой")
    if not isinstance(api_key_env, str) or not api_key_env.strip():
        raise ValueError(f"Поле api_key_env у провайдера '{provider_name}' должно быть непустой строкой")
    if litellm_prefix is not None and not isinstance(litellm_prefix, str):
        raise ValueError(f"Поле litellm_prefix у провайдера '{provider_name}' должно быть строкой")
    litellm_prefix = litellm_prefix.strip() if litellm_prefix else None
    if base_url is not None and not isinstance(base_url, str):
        raise ValueError(f"Поле base_url у провайдера '{provider_name}' должно быть строкой")
    if extra_body is not None and not isinstance(extra_body, dict):
        raise ValueError(f"Поле extra_body у провайдера '{provider_name}' должно быть TOML-таблицей")
    if temperature is not None and (isinstance(temperature, bool) or not isinstance(temperature, (int, float))):
        raise ValueError(f"Поле temperature у провайдера '{provider_name}' должно быть числом")
    resolved_provider_temp = float(temperature) if temperature is not None else None

    api_key = os.getenv(api_key_env)
    if not api_key:
        raise ValueError(
            f"Для провайдера '{provider_name}' не задана переменная окружения {api_key_env}. "
            "Добавьте ее в .env."
        )

    return TestProvider(
        name=provider_name,
        source_file=source_file,
        transport=transport.strip(),
        api_key_env=api_key_env.strip(),
        api_key=api_key,
        litellm_prefix=litellm_prefix,
        base_url=base_url,
        extra_body=extra_body,
        temperature=resolved_provider_temp,
    )
