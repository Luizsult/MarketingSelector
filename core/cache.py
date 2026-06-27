import functools
import hashlib
import json
from typing import Any, Callable


def _make_key(*args: Any, **kwargs: Any) -> str:
    try:
        payload = json.dumps((args, sorted(kwargs.items())), sort_keys=True, default=str)
        return hashlib.md5(payload.encode()).hexdigest()
    except Exception:
        return hashlib.md5(str((args, kwargs)).encode()).hexdigest()


def cached(func: Callable) -> Callable:
    """In-memory cache keyed by JSON-serialised arguments."""
    _store: dict[str, Any] = {}

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        key = _make_key(*args, **kwargs)
        if key not in _store:
            _store[key] = func(*args, **kwargs)
        return _store[key]

    wrapper.cache_clear = lambda: _store.clear()  # type: ignore[attr-defined]
    wrapper.cache_info = lambda: {"size": len(_store)}  # type: ignore[attr-defined]
    return wrapper
