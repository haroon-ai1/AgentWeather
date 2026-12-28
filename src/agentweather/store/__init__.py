"""Store factory."""

from __future__ import annotations

from ..config import Settings, get_settings
from .base import Store, get_spec
from .local import LocalStore

_STORE: Store | None = None


def get_store(settings: Settings | None = None, fresh: bool = False) -> Store:
    """Return the configured store (cached per process)."""
    global _STORE
    if _STORE is not None and not fresh:
        return _STORE
    settings = settings or get_settings()
    _STORE = open_store(settings.store_backend, settings)
    return _STORE


def flush_store() -> None:
    """Send writes a batching store still holds. Does nothing when no store was opened."""
    if _STORE is not None:
        _STORE.flush()


def open_store(backend: str, settings: Settings) -> Store:
    if backend == "hopsworks":
        from .hopsworks_store import HopsworksStore

        return HopsworksStore(settings)
    if backend == "huggingface":
        from .huggingface_store import HuggingFaceStore

        return HuggingFaceStore(settings.hf_repo or "", settings.hf_token or "")
    if backend == "local":
        return LocalStore(settings.local_data_dir)
    raise ValueError(f"Unknown STORE_BACKEND '{backend}' (use 'hopsworks', 'huggingface' or 'local')")


def reset_store() -> None:
    global _STORE
    _STORE = None


__all__ = ["Store", "LocalStore", "flush_store", "get_store", "get_spec", "open_store", "reset_store"]
