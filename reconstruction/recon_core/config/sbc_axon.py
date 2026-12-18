"""
The SBC axon's measured soma -> terminal transits (models/avcn/build_sbc_axon.py
writes them; recon_core.config.params reads them).

The transit file records a sha256 of both SBC axon hocs, every .mod in
models/avcn AND the Python that decorates the cell (PY_FILES): unlike the MNTB
hocs, these hocs are geometry only, so every density that sets the transit
lives in gbc_biophysics / build_sbc_axon / axon_builder. load_transit() also
compares the stored drive (weight, tau1, tau2, e), v_init, celsius, node Na and
the solved node K leak
against the live params values (params.SBC_AXON_LIVE). Either mismatch raises
with BUILD_CMD instead of returning stale delays. Kept free of NEURON; params is
imported only lazily, when no live values are passed (params itself passes them).
"""

import hashlib
import json
import os

from recon_core.utils.bootstrap import PACKAGE_ROOT

AVCN_DIR = os.path.join(PACKAGE_ROOT, 'models', 'avcn')
#: hoc location relative to AVCN_DIR
HOC_SUBDIR = os.path.join('morphology', 'extended')
HOC = {'R': 'SBC_S113_axon_right.hoc', 'L': 'SBC_S113_axon_left.hoc'}
TRANSIT_JSON = 'sbc_axon_transit.json'
BUILD_CMD = 'python reconstruction/models/avcn/build_sbc_axon.py'
#: set by the builder while it measures the transit (the file is stale then)
BUILDING_ENV = 'RECON_SBC_AXON_BUILDING'
#: Python files (in models/avcn) whose content sets the transit: the hocs carry
#: no biophysics.
PY_FILES = ('axon_builder.py', 'build_sbc_axon.py', 'gbc_biophysics.py')
#: live value -> where it is stored in the JSON
LIVE_KEYS = {'weight_uS': ('drive', 'weight_uS'), 'tau1': ('drive', 'tau1'),
             'tau2': ('drive', 'tau2'), 'e': ('drive', 'e'),
             'v_init': ('drive', 'v_init'), 'celsius': ('drive', 'celsius'),
             'node_nacncoop_S_cm2': (None, 'node_nacncoop_S_cm2'),
             'node_khtbc_S_cm2': (None, 'node_khtbc_S_cm2'),
             'node_k_leak_S_cm2': (None, 'node_k_leak_S_cm2'),
             'ipsi_core_um': ('targets', 'ipsi_core_um'),
             'lso_cv_m_s': ('targets', 'lso_cv_m_s'),
             'main_core_um': ('targets', 'main_core_um'),
             'variant_sd': ('variant_spec', 'sd'),
             'n_variants': ('variant_spec', 'n'),
             'variant_min_core_um': ('variant_spec', 'min_core_um')}


def hoc_path(side, avcn_dir=AVCN_DIR, variant=None):
    """The SBC template hoc of `side`; `variant` m: the calibre variant
    SBC_S113_axon_<side>_v<m>.hoc."""
    name = HOC[side] if variant is None else HOC[side].replace('.hoc', f'_v{int(variant)}.hoc')
    return os.path.join(avcn_dir, HOC_SUBDIR, name)


def variant_deltas(sd=None, n=None):
    """Fractional main-core offsets of the calibre variants:
    sd x Phi^-1((m + 0.5) / n), m = 0..n-1 (params.SBC_AXON_VARIANT_SD / _N_VARIANTS)."""
    import numpy as np
    from scipy.stats import norm
    if sd is None or n is None:
        from recon_core.config import params as _P
        sd, n = _P.SBC_AXON_VARIANT_SD, _P.SBC_AXON_N_VARIANTS
    return float(sd) * norm.ppf((np.arange(int(n)) + 0.5) / int(n))


def content_hash(avcn_dir=AVCN_DIR):
    """sha256 of both SBC axon hocs, every .mod the cell can load and PY_FILES."""
    hsh = hashlib.sha256()
    files = [hoc_path(s, avcn_dir) for s in ('R', 'L')]
    hdir = os.path.join(avcn_dir, HOC_SUBDIR)
    files += sorted(os.path.join(hdir, f) for f in os.listdir(hdir)
                    if f.startswith('SBC_S113_axon_') and '_v' in f and f.endswith('.hoc'))
    files += sorted(os.path.join(avcn_dir, f) for f in os.listdir(avcn_dir)
                    if f.endswith('.mod'))
    files += [os.path.join(avcn_dir, f) for f in PY_FILES]
    for p in files:
        hsh.update(os.path.basename(p).encode())
        with open(p, 'rb') as f:
            hsh.update(f.read())
    return hsh.hexdigest()


def load_transit(avcn_dir=AVCN_DIR, live=None):
    """The transit dict (ms; keys 'contra_mso_ms', 'ipsi_mso_ms', 'lso_ms', ...).
    Raises when the file is missing, was measured on a different cell (hash),
    or under another drive / v_init / celsius / node Na than `live` (a dict
    keyed as LIVE_KEYS; None = params.SBC_AXON_LIVE)."""
    p = os.path.join(avcn_dir, TRANSIT_JSON)
    if not os.path.exists(p):
        raise RuntimeError(f'{p} missing: run {BUILD_CMD}')
    with open(p) as f:
        out = json.load(f)
    try:
        current = content_hash(avcn_dir)
    except FileNotFoundError as exc:
        raise RuntimeError(f'{p}: SBC axon hoc missing ({exc}): run {BUILD_CMD}') from exc
    if out.get('hash') != current:
        raise RuntimeError(f'{p} is stale (SBC axon hoc, AVCN .mod or '
                           f'{"/".join(PY_FILES)} changed): run {BUILD_CMD}')
    if live is None:
        from recon_core.config import params as _P     # lazy: params calls with live
        live = _P.SBC_AXON_LIVE
    bad = []
    for k, (sub, key) in LIVE_KEYS.items():
        stored = (out.get(sub) or {}).get(key) if sub else out.get(key)
        if stored is None or abs(float(stored) - float(live[k])) > 1e-9 * max(1.0, abs(float(live[k]))):
            bad.append(f'{k} stored {stored} vs live {live[k]}')
    if bad:
        raise RuntimeError(f'{p} was measured under another drive ({"; ".join(bad)}): '
                           f'run {BUILD_CMD}')
    return out
