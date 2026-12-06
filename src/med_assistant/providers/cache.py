"""Deterministic content-hash disk cache for API, PubMed, and inference calls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class ResponseCache:
    """Simple JSON disk cache keyed by SHA-256 of (namespace, payload)."""

    def __init__(self, cache_dir: Path, enabled: bool = True) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _make_key(namespace: str, payload: Any) -> str:
        serialized = json.dumps(
            {"namespace": namespace, "payload": payload},
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, namespace: str, payload: Any) -> Any | None:
        if not self.enabled:
            return None
        key = self._make_key(namespace, payload)
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, namespace: str, payload: Any, value: Any) -> None:
        if not self.enabled:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        key = self._make_key(namespace, payload)
        path = self._path_for(key)
        try:
            path.write_text(json.dumps(value, default=str, indent=2), encoding="utf-8")
        except OSError:
            pass
