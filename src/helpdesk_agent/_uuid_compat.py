"""Compatibility shim for environments that cannot load uuid_utils' native extension.

LangChain imports ``uuid_utils.compat.uuid7`` at module import time. Some locked-down
runtimes block that compiled module, so provide a stdlib-backed equivalent before
LangChain is imported.
"""

from __future__ import annotations

import sys
import types
import uuid as _uuid


def ensure_uuid_utils() -> None:
    """Install a minimal ``uuid_utils`` module when the native one is unavailable."""
    try:
        import uuid_utils.compat  # noqa: F401
    except ImportError:
        module = types.ModuleType("uuid_utils")
        compat = types.ModuleType("uuid_utils.compat")

        def uuid7(*args: object, **kwargs: object) -> _uuid.UUID:
            return _uuid.uuid4()

        module.__version__ = "0.0.0-stub"
        module.UUID = _uuid.UUID
        module.uuid7 = uuid7
        module.compat = compat
        compat.uuid7 = uuid7
        sys.modules["uuid_utils"] = module
        sys.modules["uuid_utils.compat"] = compat
