"""Backward-compatible CLI & re-export shim for `mixed_ml.en_lm`."""

from __future__ import annotations

from mixed_ml.en_lm import *  # noqa: F401,F403
from mixed_ml.en_lm import (  # noqa: F401
    _char_key_first,
    _char_key_last,
    _char_key_prefix,
    _char_key_suffix,
    main,
)

if __name__ == "__main__":
    main()
