"""Old name of :mod:`loopwise`, kept so that code written before the rename keeps working.

``import loopify`` / ``from loopify.model import ...`` resolve to the same module objects as
``loopwise`` / ``loopwise.model``: classes, registries and saved-file names are shared, not copied.
New code should import :mod:`loopwise`.
"""

import importlib
import sys
import warnings

from loopwise import *  # noqa: F401,F403
from loopwise import __all__, __version__, loopify  # noqa: F401

warnings.warn("the 'loopify' package was renamed to 'loopwise': use 'import loopwise' "
              "(and loopwise.to_looped instead of loopify.loopify)", FutureWarning, stacklevel=2)

_SUBMODULES = ("config", "core", "halting", "model", "modules", "probe", "registry", "training", "unroll")
for _name in _SUBMODULES:
    _mod = importlib.import_module(f"loopwise.{_name}")
    sys.modules[f"{__name__}.{_name}"] = _mod
    globals()[_name] = _mod
del _name, _mod
