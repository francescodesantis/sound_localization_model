"""Dotted-path parameter overrides ("SYN_WEIGHTS.SBCs2LSO") on the LIF Parameters, and the
config names derived from them (used by main_spike_cache.py)."""
import numpy as np

from models.lif.params import Parameters as params


def _get(p, path):
    group, attr = path.split(".")
    obj = getattr(p, group)
    if not hasattr(obj, attr):
        raise AttributeError(f"Unknown parameter '{path}'")
    return getattr(obj, attr)


def _set(p, path, value):
    group, attr = path.split(".")
    default = _get(p, path)
    if isinstance(default, int) and not isinstance(default, bool):
        if not float(value).is_integer():
            raise ValueError(f"{path} is an int parameter, got {value}")
        value = int(value)
    setattr(getattr(p, group), attr, value)


def effective_overrides(overrides):
    """Drop overrides equal to the params.py default and round floats (stable names)."""
    p = params()
    eff = {}
    for path, v in sorted(overrides.items()):
        v = round(float(v), 6)
        if not np.isclose(v, float(_get(p, path))):
            eff[path] = int(v) if isinstance(_get(p, path), int) else v
    return eff


def config_name(eff):
    if not eff:
        return "baseline"
    return "__".join(f"{k}={v:g}" for k, v in eff.items())
