"""
Point-HH network: the LIF network (models/lif/BrainstemModel.py) with every population replaced by
its NESTML HH cell (hh_populations.PRESETS). Populations, wiring, delays and synaptic kinetics are
the same; weights are the point-HH ones (params.SYN_WEIGHTS).

Requires the compiled module (python models/hh_point/build_module.py). It is loaded here, after the
ResetKernel of the caller.

Initial state: the NESTML cells start at V_m_init with gates at their steady state for that voltage,
not at rest (Ih and the KLT inactivation take hundreds of ms to settle). Each cell type is therefore
simulated alone, without input, for REST_MS, and the network starts from its final V_m and gates.
This needs its own kernel: the first network of a process resets the kernel, computes the rest
states and resets it again to CONFIG.NEST_KERNEL_PARAMS. Rest states are cached per process.
"""
import json
from dataclasses import asdict

import nest

from utils.log_utils import logger

from ..lif.BrainstemModel import BrainstemModel as _LIFBrainstemModel
from .build_module import load_module
from .params import Parameters, syn_params

REST_MS = 1000.0
# State variables copied from the rest simulation (gates and V_m; not the synaptic conductances)
STATE_VARS = {
    "hh_rm03_neuron": ("V_m", "m", "h", "n", "p", "w", "z", "r"),
    "hh_mntb_macica_q10_neuron": ("V_m", "n", "p", "l", "r", "m", "h"),
}
_REST_CACHE = {}


def _membrane(P, pop):
    return P.MODEL.__dict__[pop], asdict(getattr(P, f"CELL_{pop}"))


def rest_state(model, params, resolution):
    """{state variable: value} of one cell after REST_MS without input. Resets the kernel."""
    nest.ResetKernel()
    load_module(nest)
    nest.SetKernelStatus({"resolution": resolution, "local_num_threads": 1})
    cell = nest.Create(model, params=params)
    sr = nest.Create("spike_recorder")
    nest.Connect(cell, sr)
    nest.Simulate(REST_MS)
    n_spikes = sr.get("n_events")
    if n_spikes:
        logger.warning(f"{model} {params}: {n_spikes} spontaneous spikes in {REST_MS:g} ms without input; "
                       f"its 'rest' is a point of a firing cycle")
    status = cell.get()
    return {k: float(status[k]) for k in STATE_VARS[model]}


class BrainstemModel(_LIFBrainstemModel):
    name = "Point-HH Brainstem Model"
    key = "hh_point_v0"

    def __init__(self, params: Parameters, anf):
        res = params.CONFIG.NEST_KERNEL_PARAMS["resolution"]
        todo = {}
        for pop in params.MODEL.__dict__:
            model, memb = _membrane(params, pop)
            k = json.dumps([model, memb, res], sort_keys=True)
            if k not in _REST_CACHE:
                todo[k] = (model, memb)
        if todo:
            for k, (model, memb) in todo.items():
                _REST_CACHE[k] = rest_state(model, memb, res)
            # rest_state used its own kernel: restore the one the caller set up
            nest.ResetKernel()
            nest.SetKernelStatus(params.CONFIG.NEST_KERNEL_PARAMS)
        load_module(nest)
        self._rest = {pop: _REST_CACHE[json.dumps([*_membrane(params, pop), res], sort_keys=True)]
                      for pop in params.MODEL.__dict__}
        logger.debug("point-HH rest: " + ", ".join(f"{p} {s['V_m']:.1f} mV" for p, s in self._rest.items()))
        super().__init__(params, anf)

    def cell(self, P, pop):
        model, memb = _membrane(P, pop)
        rest = self._rest[pop]
        return model, {**syn_params(P, pop), **memb, **rest, "V_m_old": rest["V_m"], "V_m_init": rest["V_m"]}
