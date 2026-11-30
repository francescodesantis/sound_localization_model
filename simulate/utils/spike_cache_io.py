"""Reading the spike cache written by simulate/main_spike_cache.py (no NEST, no brian2 needed)."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_spikes(path):
    """One task file -> dict with 'stim' (spec), 'seed', 'sim_time_ms', measured 'left_level' /
    'right_level' and, per saved population '<side>_<pop>', a tuple (times [ms], neuron indices,
    n_neurons), sorted by neuron, then time."""
    z = np.load(path, allow_pickle=False)
    out = {"stim": json.loads(str(z["stim"])), "seed": int(z["seed"]), "sim_time_ms": float(z["sim_time_ms"]),
           "left_level": float(z["left_level"]), "right_level": float(z["right_level"]), "path": str(path)}
    for side, pops in json.loads(str(z["pops"])).items():
        for pop in pops:
            out[f"{side}_{pop}"] = (z[f"t_{side}_{pop}"], z[f"i_{side}_{pop}"].astype(np.int64),
                                    int(z[f"n_{side}_{pop}"]))
    return out


def index_config_dir(config_dir):
    """{stimulus directory name: sorted list of seed files} for one <config>__<hash> directory."""
    out = defaultdict(list)
    for f in sorted(Path(config_dir).glob("*/seed_*.npz")):
        out[f.parent.name].append(f)
    return dict(out)


def config_params(config_dir):
    meta = Path(config_dir) / "params.json"
    return json.loads(meta.read_text()) if meta.exists() else None
