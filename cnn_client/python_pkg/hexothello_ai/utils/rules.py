from __future__ import annotations

from typing import Any, Optional

import numpy as np


_RULES: Any | None = None
_RULES_IMPORT_ERROR: Exception | None = None


def optional_hexothello_rules() -> Any | None:
    """Best-effort import of the compiled `hexothello_rules` module.

    Returns the imported module, or None if it isn't available.
    Result is cached to avoid repeated import attempts.
    """

    global _RULES, _RULES_IMPORT_ERROR
    if _RULES is not None:
        return _RULES
    if _RULES_IMPORT_ERROR is not None:
        return None

    try:  # pragma: no cover
        import hexothello_rules as rules  # type: ignore

        _RULES = rules
        return _RULES
    except Exception as e:  # pragma: no cover
        _RULES_IMPORT_ERROR = e
        return None


def require_hexothello_rules(*, install_hint: Optional[str] = None) -> Any:
    """Import and return `hexothello_rules`, raising a clear error if unavailable."""

    r = optional_hexothello_rules()
    if r is None:
        hint = (
            install_hint
            or "Build it with `python -m pip install -e cnn_client` (requires a C++ toolchain + Python headers)."
        )
        raise RuntimeError(f"hexothello_rules is not available. {hint}")
    return r


def color_to_int(v: Any) -> int:
    """Convert a C/Python-exposed color value into an int.

    pybind11 may expose C `char` as:
    - a 1-char Python `str`
    - a `bytes`/`bytearray` of length 1
    - an `int`/numpy integer
    """

    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (bytes, bytearray)) and len(v) >= 1:
        return int(v[0])
    if isinstance(v, str) and len(v) == 1:
        return ord(v)
    return int(v)


def color_to_cchar(v: Any) -> str:
    """Convert an int-ish color into the 1-char Python str expected by pybind11."""

    if isinstance(v, str) and len(v) == 1:
        return v
    if isinstance(v, (bytes, bytearray)) and len(v) >= 1:
        return chr(int(v[0]))
    return chr(int(v))
