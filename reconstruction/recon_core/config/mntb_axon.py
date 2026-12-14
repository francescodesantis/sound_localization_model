"""
The MNTB axon's measured soma -> terminal transit (models/mntb/build_mntb_axon.py
writes it; recon_core.config.params reads it).

The transit file records a sha256 of both MNTB hocs and every .mod in
models/mntb, so a file measured on another cell is detected: load_transit()
raises instead of returning stale delays. Kept free of NEURON and of params so
that both the builder and params can import it.
"""

import hashlib
import json
import os

from recon_core.utils.bootstrap import PACKAGE_ROOT

MNTB_DIR = os.path.join(PACKAGE_ROOT, 'models', 'mntb')
HOC = {'R': 'mntb_model_right.hoc', 'L': 'mntb_model_left.hoc'}
TRANSIT_JSON = 'mntb_axon_transit.json'
BUILD_CMD = 'python reconstruction/models/mntb/build_mntb_axon.py'
#: set by the builder while it measures the transit (the file is stale then)
BUILDING_ENV = 'RECON_MNTB_AXON_BUILDING'


def content_hash(mntb_dir=MNTB_DIR):
    """sha256 of both hoc files and every .mod the cell can load."""
    hsh = hashlib.sha256()
    files = [os.path.join(mntb_dir, HOC[s]) for s in ('R', 'L')]
    files += sorted(os.path.join(mntb_dir, f) for f in os.listdir(mntb_dir)
                    if f.endswith('.mod'))
    for p in files:
        hsh.update(os.path.basename(p).encode())
        with open(p, 'rb') as f:
            hsh.update(f.read())
    return hsh.hexdigest()


def load_transit(mntb_dir=MNTB_DIR):
    """The transit dict (ms; keys 'mso_ms', 'lso_ms', ...). Raises when the
    file is missing or was measured on a different cell."""
    p = os.path.join(mntb_dir, TRANSIT_JSON)
    if not os.path.exists(p):
        raise RuntimeError(f'{p} missing: run {BUILD_CMD}')
    with open(p) as f:
        out = json.load(f)
    if out.get('hash') != content_hash(mntb_dir):
        raise RuntimeError(f'{p} is stale (MNTB hoc or .mod changed): run {BUILD_CMD}')
    return out
