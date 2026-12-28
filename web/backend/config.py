import os
from pathlib import Path
from ipaddress import ip_address, ip_network
from typing import List, Literal, Optional, Union
from dataclasses import dataclass, field


@dataclass
class Settings:
    # Пароль для админки (обязателен)
    admin_password: str = ""
    # Белый список IP для админки (CIDR или одиночные адреса)
    ip_whitelist: List[Union[str]] = field(default_factory=list)
    # Путь к директории с V2-логами
    logs_v2_dir: Path = Path("logs_v2")
    # Опциональная локальная папка с файлами рассуждений судьи (<think>)
    reasoning_dir: Optional[Path] = None
    # URL PostgreSQL базы
    database_url: str = "postgresql+psycopg://ruqualbench:ruqualbench@localhost:5432/ruqualbench"
    # Путь к корню git-репозитория (для git pull)
    repo_path: Path = Path(".")
    # Источник синхронизации: local только перечитывает файлы, github обновляет управляемый репозиторий
    sync_source: Literal["local", "github"] = "local"
    # GitHub-репозиторий для управляемого режима
    git_repo_url: str = "https://github.com/kristaller486/RuQualBench.git"
    # Ветка для управляемого режима
    git_branch: str = "main"
    # Порт
    port: int = 8080

    def check_ip(self, client_ip: str) -> bool:
        """Проверяет, входит ли IP в белый список."""
        if not self.ip_whitelist:
            return True
        try:
            addr = ip_address(client_ip)
        except ValueError:
            return False
        for entry in self.ip_whitelist:
            try:
                if "/" in entry:
                    if addr in ip_network(entry, strict=False):
                        return True
                else:
                    if addr == ip_address(entry):
                        return True
            except ValueError:
                continue
        return False


def load_settings() -> Settings:
    """Загружает настройки из переменных окружения."""
    whitelist_raw = os.getenv("IP_WHITELIST", "")
    whitelist = [s.strip() for s in whitelist_raw.split(",") if s.strip()]

    logs_dir = os.getenv("LOGS_V2_DIR", "logs_v2")
    reasoning_raw = (os.getenv("REASONING_DIR") or os.getenv("JUDGE_SAVE_REASONING_DIR") or "").strip()
    reasoning_dir = Path(reasoning_raw) if reasoning_raw else None
    database_url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://ruqualbench:ruqualbench@localhost:5432/ruqualbench",
    )
    repo_path = os.getenv("REPO_PATH", ".")
    sync_source = os.getenv("SYNC_SOURCE", "local").strip().lower()
    if sync_source not in {"local", "github"}:
        raise ValueError("SYNC_SOURCE должен быть 'local' или 'github'")
    git_repo_url = os.getenv("GIT_REPO_URL", "https://github.com/kristaller486/RuQualBench.git")
    git_branch = os.getenv("GIT_BRANCH", "main")
    port = int(os.getenv("PORT", "8080"))

    return Settings(
        admin_password=os.getenv("ADMIN_PASSWORD", ""),
        ip_whitelist=whitelist,
        logs_v2_dir=Path(logs_dir),
        reasoning_dir=reasoning_dir,
        database_url=database_url,
        repo_path=Path(repo_path),
        sync_source=sync_source,  # type: ignore[arg-type]
        git_repo_url=git_repo_url,
        git_branch=git_branch,
        port=port,
    )
