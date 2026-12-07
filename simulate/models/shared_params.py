"""
Parameters shared by the three brainstem networks: wiring (population sizes, convergences,
synaptic delays) and synaptic kinetics (reversal potentials, rise/decay times).

    LIF point network      models/lif/params.py: Parameters embeds these groups (same classes,
                           p.POP_CONV, p.SYN_DELAYS, ...), plus its own weights and membrane
                           constants
    point-HH network       models/hh_point/params.py: Parameters embeds these groups as the LIF
                           one does; own cells and weights (hh_populations.py)
    multicompartment HH    reconstruction/recon_core/config/brainstem.py: reads the LIF
                           Parameters, i.e. these groups plus the LIF weights and E_L

Network-specific values do not belong here: synaptic weights (tuned per cell model), membrane
constants, kernel settings. Change a value here and every network follows.
"""
from dataclasses import dataclass

from utils.cochlea_utils import NUM_ANF_PER_HC, NUM_CF

N_ANFS = NUM_CF * NUM_ANF_PER_HC  # total ANFs per ear


# --- Wiring -------------------------------------------------------------------

@dataclass
class POP_NUM:
    n_SBCs: int = 28000
    n_GBCs: int = 3600
    n_MNTBCs: int = 3600
    n_LNTBCs: int = 3600
    n_LSOs: int = 5600
    n_MSOs: int = 15500
    n_SPNs: int = 3600


@dataclass
class POP_CONV:
    ANFs2SBCs: int = 3
    ANFs2GBCs: int = 20
    GBCs2MNTBCs: int = 1
    GBCs2LNTBCs: int = 1
    SBCs2LSOs: int = 40
    MNTBCs2LSOs: int = 8
    SBCs2MSOs: int = 3
    MNTBCs2MSOs: int = 3
    LNTBCs2MSOs: int = 1
    MNTBCs2SPNs: int = 4


@dataclass
class SYN_DELAYS:
    # ANF -> SBC/GBC: ANF conduction from the spiral ganglion (where the cochlea emits the spikes)
    # to the cochlear nucleus, plus the endbulb synapse. 1.85 ms = the reconstruction's
    # ANF_AVCN_DELAY_MS (1.846 ms mean cable transit, recon_core/config/params.py) at the 0.01 ms
    # NEST resolution, so wave III (CN) follows wave I by the human I-III interval (~2.2 ms).
    # Before 2026-12-07 it was 0.5 ms (synapse only); the ILD50 sweeps pin 0.5 ms
    # (main_ild50_sweep.LEGACY_BASE). Both binaural branches start here, so E/I timing is unchanged.
    ANFs2SBCs: float = 1.85
    ANFs2GBCs: float = 1.85
    #
    GBCs2MNTBCs: float = 0.5
    GBCs2LNTBCs: float = 0.5
    #
    SBCs2LSO: float = 2.0
    MNTBCs2LSO: float = 0.78  # 1.28
    #
    SBCs2MSOipsi: float = 2.0
    SBCs2MSOcontra: float = 2.0
    LNTBCs2MSO: float = 0.465
    MNTBCs2MSO: float = 0.78  # 1.28
    #
    MNTBCs2SPN: float = 1.0  # 0.11 integration time at MNTB/LNTB


# --- Synaptic kinetics (mV, ms) -----------------------------------------------

@dataclass
class EXC_REV:
    SBC: float = 0
    GBC: float = 0
    LNTBC: float = 0
    MNTBC: float = 0
    LSO: float = 0
    MSO: float = 0
    SPN: float = 0


@dataclass
class INH_REV:
    SBC: float = -75.0
    GBC: float = -75.0
    LNTBC: float = -75.0
    MNTBC: float = -75.0
    LSO: float = -90
    MSO: float = -70.0
    SPN: float = -20.0


@dataclass
class TAUS_EX_RISE:
    SBC: float = 0.2
    GBC: float = 0.2
    LNTBC: float = 0.1  # fitted: LIF EPSP 10-90 % rise 0.52 ms vs 0.56 ms (Roberts et al. 2014 Table 1, gerbil slice, 35 degC); EPSC not measured (was 0.25)
    MNTBC: float = 0.1
    LSO: float = 0.2
    MSO: float = 0.2
    SPN: float = 0.5


@dataclass
class TAUS_EX_DECAY:
    SBC: float = 0.5
    GBC: float = 0.5
    LNTBC: float = 0.33  # fitted to Roberts 2014 Table 1: EPSP decay tau 3.84 ms ~ tau_m 4.04 ms, so the conductance itself decays fast; the old 3.8 matches the EPSP decay, not an EPSC decay (was 3.8)
    MNTBC: float = 0.17
    LSO: float = 0.5  # 1
    MSO: float = 0.5
    SPN: float = 1.0


@dataclass
class TAUS_IN_RISE:
    SBC: float = 2.0
    GBC: float = 2.0
    LNTBC: float = 2.0
    MNTBC: float = 2.0
    LSO: float = 0.2
    MSO: float = 0.2
    SPN: float = 0.15


@dataclass
class TAUS_IN_DECAY:
    SBC: float = 2.0
    GBC: float = 2.0
    LNTBC: float = 2.0
    MNTBC: float = 2.0
    LSO: float = 0.5  # 1.76
    MSO: float = 0.5  # 1.76
    SPN: float = 0.7


GROUPS = {g.__name__: g for g in (POP_NUM, POP_CONV, SYN_DELAYS, EXC_REV, INH_REV,
                                  TAUS_EX_RISE, TAUS_EX_DECAY, TAUS_IN_RISE, TAUS_IN_DECAY)}


class SharedParameters:
    """Instances of the shared groups, with the same attribute names as the LIF Parameters
    (sp.POP_CONV.ANFs2GBCs, sp.TAUS_EX_RISE.MSO, ...)."""

    def __init__(self):
        self.n_ANFs = N_ANFS
        for name, group in GROUPS.items():
            setattr(self, name, group())
