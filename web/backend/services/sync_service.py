import asyncio
import logging
from pathlib import Path
from datetime import datetime
from typing import Literal, Optional

logger = logging.getLogger(__name__)


class SyncService:
    """Сервис для синхронизации логов из локального каталога или GitHub."""

    def __init__(
        self,
        repo_path: Path,
        source: Literal["local", "github"] = "local",
        repo_url: str = "",
        branch: str = "main",
        logs_dir: Optional[Path] = None,
    ):
        self.repo_path = repo_path
        self.source = source
        self.repo_url = repo_url
        self.branch = branch
        self.logs_dir = logs_dir or repo_path / "logs_v2"
        self.last_sync: Optional[datetime] = None
        self.last_sync_output: str = ""
        self.is_syncing: bool = False

    async def sync(self) -> str:
        """Синхронизирует источник и возвращает текстовый отчёт."""
        if self.is_syncing:
            return "Синхронизация уже выполняется"

        self.is_syncing = True
        try:
            if self.source == "local":
                output = f"Локальный режим: git не запускался. Логи перечитаны из {self.logs_dir}."
            else:
                output = await self._sync_github()

            self.last_sync = datetime.now()
            self.last_sync_output = output.strip()
            logger.info(f"Синхронизация выполнена: {self.last_sync_output}")
            return self.last_sync_output
        except Exception as e:
            msg = f"Ошибка синхронизации: {e}"
            logger.error(msg)
            self.last_sync_output = msg
            return msg
        finally:
            self.is_syncing = False

    async def pull(self) -> str:
        """Совместимость со старым вызовом sync через git pull."""
        return await self.sync()

    async def _sync_github(self) -> str:
        """Обновляет управляемую копию репозитория до origin/<branch>."""
        if not self.repo_url:
            raise RuntimeError("GIT_REPO_URL не задан")

        self.repo_path.parent.mkdir(parents=True, exist_ok=True)

        if self._is_git_repo():
            outputs = [
                await self._run("git", "remote", "set-url", "origin", self.repo_url, cwd=self.repo_path),
                await self._run("git", "fetch", "--prune", "origin", self.branch, cwd=self.repo_path),
                await self._run("git", "reset", "--hard", f"origin/{self.branch}", cwd=self.repo_path),
                await self._clean_logs_dir(),
            ]
            return "\n".join(output for output in outputs if output)

        if self.repo_path.exists() and any(self.repo_path.iterdir()):
            raise RuntimeError(
                f"{self.repo_path} не является git-репозиторием и не пуст. "
                "Для SYNC_SOURCE=github используйте пустой docker volume."
            )

        output = await self._run(
            "git",
            "clone",
            "--branch",
            self.branch,
            "--single-branch",
            self.repo_url,
            str(self.repo_path),
            cwd=self.repo_path.parent,
        )
        clean_output = await self._clean_logs_dir()
        return "\n".join(part for part in [output, clean_output] if part)

    def _is_git_repo(self) -> bool:
        git_path = self.repo_path / ".git"
        return git_path.exists()

    async def _clean_logs_dir(self) -> str:
        """Удаляет untracked-файлы только внутри logs_v2 в GitHub-режиме."""
        logs_dir = self.logs_dir if self.logs_dir.is_absolute() else self.repo_path / self.logs_dir
        if not logs_dir.exists():
            return ""

        relative_logs_dir = self._relative_logs_dir()
        return await self._run("git", "clean", "-fdx", "--", relative_logs_dir, cwd=self.repo_path)

    def _relative_logs_dir(self) -> str:
        logs_dir = self.logs_dir if self.logs_dir.is_absolute() else self.repo_path / self.logs_dir
        try:
            relative = logs_dir.resolve().relative_to(self.repo_path.resolve())
        except ValueError as e:
            raise RuntimeError("LOGS_V2_DIR должен находиться внутри REPO_PATH") from e
        return relative.as_posix()

    async def _run(self, *args: str, cwd: Path) -> str:
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        output = stdout.decode("utf-8", errors="replace")
        if stderr:
            output += "\n" + stderr.decode("utf-8", errors="replace")

        output = output.strip()
        if proc.returncode != 0:
            command = " ".join(args)
            raise RuntimeError(f"Команда `{command}` завершилась с кодом {proc.returncode}:\n{output}")
        return output

    def get_status(self) -> dict:
        return {
            "last_sync": self.last_sync.isoformat() if self.last_sync else None,
            "last_output": self.last_sync_output,
            "is_syncing": self.is_syncing,
            "source": self.source,
            "repo_path": str(self.repo_path),
            "repo_url": self.repo_url,
            "branch": self.branch,
        }
