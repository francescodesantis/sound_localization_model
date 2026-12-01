from inspect import getsource

import nest
from typing import Union

from utils.cochlea_utils import AnfResponse
from utils.anf_utils import spikes_to_nestgen

from utils.manual_fixes_to_nest.connect import connect
from utils.log_utils import logger

from ..SpikingModel import SpikingModel
from .params import Parameters

# Populations created on each side, in creation order (node IDs follow it).
POPULATIONS = ("SBC", "GBC", "LNTBC", "MNTBC", "MSO", "LSO")

# Wiring shared by every point network built on this class, in connection order (the order
# fixes which random sources `x_to_one` draws, so keep it when editing):
# (source side, source pop, target side, target pop, weight / delay / convergence names).
# Weights are read from P.SYN_WEIGHTS, delays from P.SYN_DELAYS, convergences from P.POP_CONV.
_IPSI = (("R", "R"), ("L", "L"))
_CONTRA = (("R", "L"), ("L", "R"))
WIRING = (
    *[(s, "parrot_ANF", t, "SBC", "ANFs2SBCs", "ANFs2SBCs", "ANFs2SBCs") for s, t in _IPSI],
    *[(s, "parrot_ANF", t, "GBC", "ANFs2GBCs", "ANFs2GBCs", "ANFs2GBCs") for s, t in _IPSI],
    *[(s, "GBC", t, "LNTBC", "GBCs2LNTBCs", "GBCs2LNTBCs", "GBCs2LNTBCs") for s, t in _IPSI],
    # calyx of Held: GBC -> contralateral MNTB
    *[(s, "GBC", t, "MNTBC", "GBCs2MNTBCs", "GBCs2MNTBCs", "GBCs2MNTBCs") for s, t in _CONTRA],
    # MSO excitation: right MSO ipsi, contra; left MSO ipsi, contra
    ("R", "SBC", "R", "MSO", "SBCs2MSO", "SBCs2MSOipsi", "SBCs2MSOs"),
    ("L", "SBC", "R", "MSO", "SBCs2MSO", "SBCs2MSOcontra", "SBCs2MSOs"),
    ("L", "SBC", "L", "MSO", "SBCs2MSO", "SBCs2MSOipsi", "SBCs2MSOs"),
    ("R", "SBC", "L", "MSO", "SBCs2MSO", "SBCs2MSOcontra", "SBCs2MSOs"),
    # MSO inhibition: ipsilateral LNTB and MNTB (the MNTB is driven by the contralateral ear)
    *[x for s, t in _IPSI for x in (
        (s, "LNTBC", t, "MSO", "LNTBCs2MSO", "LNTBCs2MSO", "LNTBCs2MSOs"),
        (s, "MNTBC", t, "MSO", "MNTBCs2MSO", "MNTBCs2MSO", "MNTBCs2MSOs"))],
    # LSO: ipsilateral SBC excitation, ipsilateral MNTB inhibition
    *[(s, "SBC", t, "LSO", "SBCs2LSO", "SBCs2LSO", "SBCs2LSOs") for s, t in _IPSI],
    *[(s, "MNTBC", t, "LSO", "MNTBCs2LSO", "MNTBCs2LSO", "MNTBCs2LSOs") for s, t in _IPSI],
)


class BrainstemModel(SpikingModel):
    """LIF point network (iaf_cond_beta). Subclasses swap the cell models by overriding
    `cell(P, pop)`; populations, wiring and recording stay the same."""
    name = "Brainstem Model"
    key = "v0"

    def __init__(self, params: Parameters, anf: AnfResponse):
        self.params = params
        logger.debug("Creating spike generator according to input IHC response...")
        anfs_per_ear = spikes_to_nestgen(anf)
        logger.debug(anfs_per_ear)
        self.anf = anf
        logger.debug("Creating rest of network...")
        self.create_network(params, anfs_per_ear)
        logger.debug("Model creation complete. Starting simulation...")

    def describe_model(self):
        return {"name": self.name,
                "networkdef": getsource(self.create_network) + getsource(self.cell) + repr(WIRING)}

    def cell(self, P, pop):
        """(NEST model name, creation parameters) of population `pop`."""
        d = {
            "C_m": getattr(P.MEMB_CAPS, pop),
            "g_L": getattr(P.G_LEAK, pop),
            "E_L": getattr(P.E_L, pop),
            "V_m": getattr(P.E_L, pop),  # start at rest, not at the NEST default -70 mV
            "V_reset": getattr(P.V_RESET, pop),
            "V_th": getattr(P.V_TH, pop),
            "t_ref": getattr(P.T_REF, pop),
            "E_ex": getattr(P.EXC_REV, pop),
            "E_in": getattr(P.INH_REV, pop),
            "tau_rise_ex": getattr(P.TAUS_EX_RISE, pop),
            "tau_decay_ex": getattr(P.TAUS_EX_DECAY, pop),
        }
        if pop in ("MSO", "LSO"):  # the only inhibited populations
            d.update(tau_rise_in=getattr(P.TAUS_IN_RISE, pop), tau_decay_in=getattr(P.TAUS_IN_DECAY, pop))
        return "iaf_cond_beta", d

    def create_network(self, P: Parameters, anfs_per_ear):
        self.pops = {"L": {}, "R": {}}
        self.recs = {"L": {}, "R": {}}

        for side in ["L", "R"]:
            self.pops[side]["ANF"] = anfs_per_ear[side]
            self.pops[side]["parrot_ANF"] = nest.Create("parrot_neuron", len(self.pops[side]["ANF"]))
            for pop in POPULATIONS:
                model, params = self.cell(P, pop)
                n = getattr(P.POP_NUM, f"n_{pop}s")
                self.pops[side][pop] = nest.Create(model, n, params=params)

        for side in ["L", "R"]:
            for pop in self.pops[side].keys():
                self.recs[side][pop] = nest.Create("spike_recorder")
                connect(self.pops[side][pop], self.recs[side][pop], "all_to_all")

        # real ANFs (generators) to parrots
        for side in ["R", "L"]:
            connect(self.pops[side]["ANF"], self.pops[side]["parrot_ANF"], "one_to_one", syn_spec={"delay": 0.01})

        for src_side, src, tgt_side, tgt, w, d, c in WIRING:
            connect(
                self.pops[src_side][src],
                self.pops[tgt_side][tgt],
                "x_to_one",
                syn_spec={"weight": getattr(P.SYN_WEIGHTS, w), "delay": getattr(P.SYN_DELAYS, d)},
                num_sources=getattr(P.POP_CONV, c),
            )

    def simulate(self, time: Union[float, int]):
        nest.Simulate(time)
        logger.debug(f"total bio time elapsed: {nest.biological_time}")

    def analyze(self):
        result = {"L": {}, "R": {}}
        for side in self.recs.keys():
            for pop_name, pop_data in self.recs[side].items():
                if (
                    pop_name in self.params.CONFIG.STORE_POPS
                    or not self.params.CONFIG.STORE_POPS
                ):
                    result[side][pop_name] = {
                        **pop_data.get("events"),
                        "global_ids": self.pops[side][pop_name].get("global_id"),
                    }
        return result
