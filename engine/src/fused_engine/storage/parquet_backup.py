"""Atomic ``.bak`` Parquet staging, rollback, and cleanup helper (Layer 5, F-026)."""

from __future__ import annotations

import shutil
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

from fused_engine.sqlutil import replace_atomic


@dataclass
class ParquetBackupStage:
    """Tracks ``.bak`` snapshots of Parquet files mutated during multi-file updates.

    Shared by incremental cluster persistence and delta source ingestion so
    every disk mutation can either clean up its ``.bak`` snapshots on commit
    or atomically restore prior files / remove newly created files on rollback.
    """

    tok: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    entries: list[tuple[Path, Path | None]] = field(default_factory=list)

    @property
    def has_staged(self) -> bool:
        return bool(self.entries)

    def stage(self, target_pq: Path | str) -> Path | None:
        """Idempotently snapshot ``target_pq`` to a hidden sibling ``.bak`` file if it exists."""
        target = Path(target_pq)
        for existing_target, existing_bak in self.entries:
            if existing_target == target:
                return existing_bak
        if target.is_file():
            bak_pq = target.with_name(f".{target.name}.{self.tok}.bak")
            shutil.copyfile(target, bak_pq)
            self.entries.append((target, bak_pq))
            return bak_pq
        self.entries.append((target, None))
        return None

    def restore(self) -> list[Path]:
        """Restore staged ``.bak`` files in reverse order and unlink newly created targets.

        Returns the list of target paths whose prior ``.bak`` snapshots were restored.
        """
        restored: list[Path] = []
        for target_pq, bak_pq in reversed(self.entries):
            if bak_pq is not None and bak_pq.is_file():
                with suppress(Exception):
                    replace_atomic(bak_pq, target_pq)
                    restored.append(target_pq)
            else:
                with suppress(OSError):
                    target_pq.unlink(missing_ok=True)
        return restored

    def cleanup(self) -> None:
        """Delete all staged ``.bak`` files after a successful commit."""
        for _, bak_pq in self.entries:
            if bak_pq is not None:
                with suppress(OSError):
                    bak_pq.unlink(missing_ok=True)
