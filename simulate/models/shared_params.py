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
    # Human cell counts, per side.
    # SBC, GBC: from the cell-type percentages of the human VCN (~72,000 neurons) in Wagoner &
    #   Kulesza 2009, Hear Res 254:42-53, doi:10.1016/j.heares.2009.04.008 (p. 46-47).
    # MNTB 3600 (p. 56), LNTB 7500 (p. 56), SPON 3600 (p. 57): Kulesza 2008, Hear Res 241:52-63,
    #   doi:10.1016/j.heares.2008.04.010. LNTB was 3600 before 2026-12-09.
    # MSO 15,500, LSO 5600: Kulesza 2007, Hear Res 225:80-90, doi:10.1016/j.heares.2006.12.006 (p. 80).
    n_SBCs: int = 28000
    n_GBCs: int = 3600
    n_MNTBCs: int = 3600
    n_LNTBCs: int = 7500
    n_LSOs: int = 5600
    n_MSOs: int = 15500
    n_SPNs: int = 3600


@dataclass
class POP_CONV:
    # Inputs per target cell (per side for SBCs2MSOs). No human counts exist: cat for the
    # cochlear nucleus, rodents for the SOC. Checked against the literature on 2026-12-09.
    #
    # ANF -> SBC 3: high end of the range, 2 is the modal count.
    #   Cat: 2 endbulbs per cell, never 3 in several thousand labelled fibres (Ryugo & Sento 1991,
    #   J Comp Neurol 305:35-48, doi:10.1002/cne.903050105, p. 37); 2-4 per review (Oertel & Cao
    #   2020, The Senses 2nd ed. vol 2:517-532, doi:10.1016/B978-0-12-809324-5.23880-7, p. 524).
    #   Mouse: <=3, most often 2 (Cao & Oertel 2010, J Neurophysiol 104:2308-2320,
    #   doi:10.1152/jn.00451.2010, p. 2308).
    ANFs2SBCs: int = 3
    # ANF -> GBC 20: cat 9-69, 7 of 12 cells 15-23, mean 22.7 (Spirou, Rager & Manis 2005,
    #   Neuroscience 136:843-863, doi:10.1016/j.neuroscience.2005.08.068, p. 843, 851). Mouse is
    #   much lower, 5-12 endbulbs (Spirou et al. 2023, eLife 12:e83393, doi:10.7554/eLife.83393,
    #   p. 6); cat is the closer model for human.
    ANFs2GBCs: int = 20
    # GBC -> MNTB 1: one calyx of Held per mature MNTB cell; 2 calyces are a developmental exception
    #   (Kandler, Lee & Pecka 2020, The Senses 2nd ed. vol 2:533-555,
    #   doi:10.1016/B978-0-12-805408-6.00021-X, p. 536; Hoffpauir et al. 2006, J Neurosci
    #   26:5511-5523, doi:10.1523/JNEUROSCI.5525-05.2006; Holcomb et al. 2013, J Neurosci
    #   33:12954-12969, doi:10.1523/JNEUROSCI.1087-13.2013). Calyces also in human MNTB
    #   (~34 % of cells; Kulesza & Grothe 2015, Front Neuroanat 9:35, doi:10.3389/fnana.2015.00035).
    GBCs2MNTBCs: int = 1
    # GBC -> LNTB 1: no count in any species; likely an underestimate. Several large somatic GBC
    #   terminals on posteroventral LNTB cells (gerbil; Franken, Smith & Joris 2016, Front Neural
    #   Circuits 10:69, doi:10.3389/fncir.2016.00069); EPSPs small and graded, so firing likely needs
    #   several GBCs (gerbil slice; Roberts, Seeman & Golding 2014, Front Neural Circuits 8:49,
    #   doi:10.3389/fncir.2014.00049, p. 9). No calyces in human LNTB (Kulesza 2008, see POP_NUM).
    GBCs2LNTBCs: int = 1
    # SBC -> LSO 40: above every measurement; it is the model value of Gjoni et al. 2018 (J Physiol
    #   596:4945-4967, doi:10.1113/JP276012, Methods), who measured ~20 (mouse, optogenetic) and
    #   chose 40 because functional counts underestimate. Other measurements: ~10 (gerbil; Sanes 1990,
    #   J Neurosci 10:3494-3506, doi:10.1523/JNEUROSCI.10-11-03494.1990, abstract), 3.4 by step
    #   counting and 8.4 by amplitude ratio (mouse P26-50; Haragopal, Voytek & Winters 2025, eNeuro
    #   12(5), doi:10.1523/ENEURO.0106-25.2025). Ashida et al. 2016/2017/2024 LSO models use 20
    #   (Ashida, Kretzberg & Tollin 2016, PLoS Comput Biol 12:e1004997,
    #   doi:10.1371/journal.pcbi.1004997, Table 1).
    SBCs2LSOs: int = 40
    # MNTB -> LSO 8: upper end of the measurements. ~8 (gerbil; Sanes 1990, abstract); 3-4 by step
    #   counting, 5.4-7.6 by amplitude ratio (gerbil, mouse P10-P18; Walcher et al. 2011,
    #   J Neurophysiol 106:1443-1453, doi:10.1152/jn.01087.2010, Fig. 2C); ~6 after hearing onset
    #   (rat; Kim & Kandler 2003, Nat Neurosci 6:282-290, doi:10.1038/nn1015, p. 288); ~5-6 measured,
    #   8 in the model (Gjoni et al. 2018); 8 in the Ashida models.
    MNTBCs2LSOs: int = 8
    # SBC -> MSO 3 per side: 2-4 large excitatory fibres per dendrite, i.e. per side, 4-8 in total,
    #   a lower bound (adult gerbil; Couchman, Grothe & Felmy 2010, J Neurosci 30:17111-17121,
    #   doi:10.1523/JNEUROSCI.1760-10.2010, p. 17115, 17119-17120).
    SBCs2MSOs: int = 3
    # MNTB -> MSO 3: 2-4 inhibitory fibres per MSO cell, mostly from the MNTB (Couchman et al. 2010,
    #   p. 17119-17120). This count covers all inhibitory fibres, LNTB included.
    MNTBCs2MSOs: int = 3
    # LNTB -> MSO 1: no LNTB-specific count. LNTB is a minor inhibitory source to the MSO (Couchman
    #   et al. 2010, p. 17111), so 0-1 of the 2-4 inhibitory fibres; LNTB axons do reach the MSO
    #   (Roberts et al. 2014).
    LNTBCs2MSOs: int = 1
    # MNTB -> SPON 4: 3.94 +/- 0.28 MNTB inputs per SPON cell (mouse P9-P22; Rajaram et al. 2020,
    #   J Neurophysiol 124:471-483, doi:10.1152/jn.00053.2020, p. 478); ~6 (mouse P2-P21; Lee, Clause
    #   & Kandler 2023, J Neurosci 43:7766-7779, doi:10.1523/JNEUROSCI.0920-23.2023, p. 7771).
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
    # Central delays (2026-12-09): human path length / axonal conduction velocity + 0.30 ms
    # synaptic delay (the reconstruction's calyx value, GBC_MNTB_SYNAPTIC_MS; no adult source
    # gives the other synaptic delays), rounded to the 0.01 ms NEST resolution.
    #   path   straight line between nucleus centres in the human head geometry
    #          (recon_core/config/head_geometry.py NUCLEUS_POS_UM) x 1.15 tortuosity; GBC -> MNTB
    #          uses GBC_AXON_LENGTH_UM (21.09 mm)
    #   CV     cat, in vivo antidromic latency (Bourk 1976, MIT PhD thesis, sec. 11.4, p. 326):
    #          GBC 35 m/s, SBC 16 m/s (same ipsi and contra: equal SBC axon diameters in cat,
    #          Karino et al. 2011). MNTB 15 m/s: no adult measurement; estimated from cat MNTB axon
    #          diameters (Smith, Joris & Yin 1998, p. 3132), conservative end of ~11-40 m/s.
    # Previous values: GBCs2MNTBCs 0.5, GBCs2LNTBCs 0.5, SBCs2LSO 2.0, MNTBCs2LSO 0.78,
    # SBCs2MSOipsi 2.0, SBCs2MSOcontra 2.0, MNTBCs2MSO 0.78. With these delays inhibition reaches
    # the LSO after excitation (inhibitory minus excitatory path delay +0.79 ms, was -0.72 ms);
    # accepted, delays stay fixed and only the weights are calibrated.
    GBCs2MNTBCs: float = 0.90  # 21.09 mm / 35 m/s = 0.60 ms + 0.30
    GBCs2LNTBCs: float = 0.53  # 8.22 mm / 35 m/s = 0.23 ms + 0.30 (LNTB position assumed, head_geometry)
    #
    SBCs2LSO: float = 0.78  # 7.69 mm / 16 m/s = 0.48 ms + 0.30
    MNTBCs2LSO: float = 0.67  # 5.51 mm / 15 m/s = 0.37 ms + 0.30
    #
    SBCs2MSOipsi: float = 0.83  # 8.53 mm / 16 m/s = 0.53 ms + 0.30
    SBCs2MSOcontra: float = 1.76  # 23.34 mm / 16 m/s = 1.46 ms + 0.30
    LNTBCs2MSO: float = 0.465  # not rederived: no LNTB axon CV (weight 0 in the LIF network)
    MNTBCs2MSO: float = 0.65  # 5.24 mm / 15 m/s = 0.35 ms + 0.30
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
