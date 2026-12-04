"""
Parameters of the point-HH network, with the same layout as the LIF Parameters
(models/lif/params.py), so the spike-cache driver, dotted overrides and the parameter hash work
for both networks.

    shared with LIF      POP_NUM, POP_CONV, SYN_DELAYS, EXC_REV, INH_REV, TAUS_* (models/shared_params.py),
                         the cochlea settings (copied from the LIF defaults)
    point-HH only        SYN_WEIGHTS (hh_populations.SYN_WEIGHTS), MODEL (NEST model per population),
                         CELL_<pop> (membrane/channel parameters of hh_populations.PRESETS), CONFIG

Override per instance or with dotted paths, as for LIF: "SYN_WEIGHTS.ANFs2GBCs", "CELL_GBC.g_KLT".
"""
from dataclasses import dataclass, field, make_dataclass

from .. import shared_params as shared
from ..lif.params import Parameters as _LIFParameters
from .hh_populations import PRESETS, SYN_WEIGHTS as _SYN_WEIGHTS

POPULATIONS = ("SBC", "GBC", "LNTBC", "MNTBC", "MSO", "LSO")

SYN_WEIGHTS = make_dataclass("SYN_WEIGHTS", [(k, float, field(default=float(v))) for k, v in _SYN_WEIGHTS.items()])
MODEL = make_dataclass("MODEL", [(pop, str, field(default=PRESETS[pop]["model"])) for pop in POPULATIONS])
CELL_GROUPS = {
    f"CELL_{pop}": make_dataclass(f"CELL_{pop}", [(k, float, field(default=float(v)))
                                                  for k, v in PRESETS[pop]["params"].items()])
    for pop in POPULATIONS
}


@dataclass
class CONFIG:
    STORE_POPS: set = field(default_factory=set)
    NEST_KERNEL_PARAMS: dict = field(default_factory=lambda: {
        "resolution": 0.01,
        "rng_seed": 42,
        "total_num_virtual_procs": 14,
        "local_num_threads": 14,
    })


@dataclass
class Parameters:
    key: str = "hh_point_default"
    # The periphery is the same for every network: the LIF defaults, so the ANF cache is shared
    cochlea: dict = field(default_factory=lambda: _LIFParameters().cochlea)
    n_ANFs: int = shared.N_ANFS

    def __post_init__(self):
        for name, group in shared.GROUPS.items():
            setattr(self, name, group())
        self.SYN_WEIGHTS = SYN_WEIGHTS()
        self.MODEL = MODEL()
        for name, group in CELL_GROUPS.items():
            setattr(self, name, group())
        self.CONFIG = CONFIG()


def syn_params(P, pop):
    """Synaptic parameters of a NESTML HH model (iaf_cond_beta-like names) from the shared
    synaptic kinetics. Equal rise and decay times (the alpha-function limit, handled by
    iaf_cond_beta) divide by zero in the NESTML beta normalisation: the rise time is then
    shortened by 0.1 %, numerically the same alpha function."""
    d = {"E_ex": getattr(P.EXC_REV, pop, None), "E_in": getattr(P.INH_REV, pop, None),
         "tau_syn_rise_E": getattr(P.TAUS_EX_RISE, pop, None), "tau_syn_decay_E": getattr(P.TAUS_EX_DECAY, pop, None),
         "tau_syn_rise_I": getattr(P.TAUS_IN_RISE, pop, None), "tau_syn_decay_I": getattr(P.TAUS_IN_DECAY, pop, None)}
    d = {k: v for k, v in d.items() if v is not None}
    for x in ("E", "I"):
        r, dcy = d.get(f"tau_syn_rise_{x}"), d.get(f"tau_syn_decay_{x}")
        if r is not None and dcy is not None and abs(r - dcy) < 1e-9:
            d[f"tau_syn_rise_{x}"] = r * 0.999
    return d
