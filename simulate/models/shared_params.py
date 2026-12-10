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
# Sourced on 2026-12-10 (user's Zotero library first, then PMC full texts). Target: mature
# animals, 33-37 degC, no temperature correction applied (all kinetic data below are at 32-36 degC).
#
# Used by: LIF (iaf_cond_beta), point-HH (NESTML beta synapses, models/hh_point/params.syn_params)
# and the reconstruction (NEURON Exp2Syn). All three use the same conductance shape,
# g(t) ~ exp(-t/tau_decay) - exp(-t/tau_rise), peak-normalised.
#
# From measured currents to (tau_rise, tau_decay): tau_decay and tau_rise are chosen so that the
# conductance has the measured 10-90 % rise time and the measured decay time constant (single
# exponential fitted to its falling phase, 80 % -> 20 % of peak, as on recorded currents).
# A beta conductance cannot rise slower than 0.37 x its decay time constant (the alpha limit,
# tau_rise = tau_decay). Somatic recordings of the fastest synapses exceed that ratio, because
# the clamp, the dendrites and the recording filter slow the measured rise more than the decay.
# For those synapses (marked "alpha limit") the decay is matched exactly and tau_rise = tau_decay,
# the slowest rise the shape allows (tau = measured decay / 1.548, 10-90 % rise 0.570 tau).
# Computed by models/syn_kinetics_fit.py, rounded to 0.01 ms.
#
# Inhibitory kinetics and reversals are used only for MSO and LSO, the only inhibited populations
# in every network (lif/BrainstemModel.py WIRING). SPN is not in any network.

@dataclass
class EXC_REV:
    # AMPA reversal, measured in the target cell type where available.
    # SBC, GBC 0: "the reversal potentials of eEPSCs in bushy-g and bushy-s cells and in T stellate
    #   cells were at 0 mV" (mouse P17-19, 33 degC; Cao & Oertel 2010, J Neurophysiol 104:2308-2320,
    #   doi:10.1152/jn.00451.2010, Discussion).
    # MNTBC, LNTBC 0: no measured value found; 0 mV is the value of the in vivo-fitted MNTB model
    #   of Lorteije et al. 2009 (J Neurosci 29:13770, doi:10.1523/JNEUROSCI.3285-09.2009):
    #   "synaptic conductance (reversal potential = 0 mV)".
    # MSO 5 (was 0): "the measured reversal potential for EPSCs (5 mV)" (gerbil P60-90, 35 degC,
    #   LJP corrected; Myoga et al. 2014, Nat Commun 5:3790, doi:10.1038/ncomms4790).
    # LSO 8 (was 0): "a Vrev of +8 mV (empirically determined Vrev, Fisch, 2021)" (mouse >P27,
    #   35-37 degC; Fisch, PhD thesis 2025, Kaiserslautern, Zotero 2RE9RLRH, citing his 2021
    #   MSc thesis: weakest source in this group).
    SBC: float = 0
    GBC: float = 0
    LNTBC: float = 0
    MNTBC: float = 0
    LSO: float = 8.0
    MSO: float = 5.0
    SPN: float = 0  # SPN is not in any network: unsourced


@dataclass
class INH_REV:
    # Glycinergic reversal. Only the native value counts: gramicidin perforated patch (whole-cell
    # values are set by the pipette Cl-).
    # MSO -90 (was -70; the reconstruction already used -90): "The average E glycine was -90 +- 3 mV
    #   (mean +- s.d., range -85 mV to -96 mV; n = 15)", gramicidin-perforated patch, and "no
    #   difference in the E glycine could be detected between P12 and P21" (gerbil, 32 degC;
    #   Magnusson, Kapfer, Grothe & Koch 2005, J Physiol 568:497-512, doi:10.1113/jphysiol.2005.094763).
    # LSO -82 (was -90, no LSO source): "we found a highly significant, age-dependent change of E Gly
    #   from -46.8 +- 1.8 mV (P1-4, n = 28) to -67.6 +- 3.3 mV (P5-8, n = 10) to -82.2 +- 4.1 mV
    #   (P9-11, n = 18)" (rat, gramicidin, room temperature, no LJP correction; Ehrlich, Loehrke &
    #   Friauf 1999, J Physiol 520:121-137, PMC2269580). The oldest
    #   gramicidin data in LSO; at P12, -76 +- 14 mV (rat) and -75 +- 8 mV (mouse) (Balakrishnan et
    #   al. 2003, J Neurosci 23:4134, doi:10.1523/JNEUROSCI.23-10-04134.2003). No mature value exists.
    # SBC, GBC -79 (was -75; unused): "EGABA ... from -42 mV (at P3-5) to -79 mV (at P10-12)"
    #   (gerbil SBC, gramicidin; Milenkovic & Ruebsamen 2011, Physiol Res 60 Suppl 1:S15-S27,
    #   doi:10.33549/physiolres.932178, p. S17, review of their own data). GBC: assumed as SBC.
    # LNTBC, MNTBC, SPN: unused and unsourced.
    SBC: float = -79.0
    GBC: float = -79.0
    LNTBC: float = -75.0
    MNTBC: float = -75.0
    LSO: float = -82.0
    MSO: float = -90.0
    SPN: float = -20.0


@dataclass
class TAUS_EX_RISE:
    # See TAUS_EX_DECAY for the data behind each pair.
    SBC: float = 0.22  # alpha limit (was 0.2)
    GBC: float = 0.22  # alpha limit (was 0.2)
    LNTBC: float = 0.1  # fitted: LIF EPSP 10-90 % rise 0.52 ms vs 0.56 ms (Roberts et al. 2014 Table 1, gerbil slice, 35 degC); EPSC not measured (was 0.25)
    MNTBC: float = 0.11  # alpha limit (was 0.1)
    LSO: float = 0.50  # alpha limit (was 0.2)
    MSO: float = 0.18  # alpha limit (was 0.2)
    SPN: float = 0.5  # unused, unsourced


@dataclass
class TAUS_EX_DECAY:
    # SBC, GBC 0.22 / 0.22 (was 0.2 / 0.5), alpha limit on the evoked EPSC decay of mature bushy
    #   cells, 0.34 ms: "AN eEPSCs had decay time constants of 0.34 +- 0.02 ms (n = 25) in bushy
    #   cells" (mouse P29-39, 34 degC; Xie & Manis 2013, J Neurosci 33:1598-1614,
    #   doi:10.1523/JNEUROSCI.2541-12.2013). Same in Yang & Xu-Friedman 2008 (0.34 +- 0.04 ms,
    #   P15-21, 34 degC). Measured rise (mEPSC, 33-34 degC, P18-25): "Bushy ... 10-90% rise 0.14 +-
    #   0.06 ... tau decay 0.40 +- 0.15" (Gardner, Trussell & Oertel 1999, J Neurosci 19:8721,
    #   Table 1); the model gives 0.125 ms. SBC = GBC: "There was no difference between decay time
    #   constants in bushy-s and bushy-g cells" (Cao & Oertel 2010).
    # MNTBC 0.11 / 0.11 (was 0.1 / 0.17, whose conductance decays with 0.21 ms), alpha limit on
    #   0.17 ms: "The decay tau for the EPSCs ... 0.17+-0.04ms in WT (n=21)" (mouse P20-27, 35 degC;
    #   Richardson et al. 2022, eLife 11:e75219, doi:10.7554/eLife.75219, Zotero GFDRMLFB), and
    #   "gerbil: 0.17 +- 0.01 ms" (mature gerbil, 34-36 degC; Kladisios et al. 2023, J Neurosci
    #   43:2714, doi:10.1523/JNEUROSCI.2320-22.2023, Zotero BVSZHVQD). Rise: 20-80 % "95 [us] (P14)
    #   ... 35 degC" (Taschenberger & von Gersdorff 2000, J Neurosci 20:9162, Fig. 8; one cell);
    #   the model gives 0.063 ms 10-90 %.
    # LNTBC: fitted to the EPSP of Roberts et al. 2014 (unchanged).
    # MSO 0.18 / 0.18 (was 0.2 / 0.5), alpha limit on 0.271 ms: "the decay time of both mEPSCs
    #   (215 +- 11 us) and maximum evoked EPSCs (271 +- 17 us) were similar" (gerbil 2-3 months,
    #   34-36 degC; Couchman, Grothe & Felmy 2010, J Neurosci 30:17111, Zotero UKJSI7L9). Measured
    #   rise, "10-90% rise time of 0.25 +- 0.03 ms" (evoked, gerbil P17, 32 degC; Magnusson et al.
    #   2005); the model gives 0.10 ms, as the MSO model of Roberts et al. 2013 (Neuron 78:923,
    #   "time constants = 0.1 ms rise, 0.18 ms decay", based on Couchman 2010).
    # LSO 0.50 / 0.50 (was 0.2 / 0.5), alpha limit on 0.77 ms: "decay time-constants of 0.65 +- 0.09
    #   ms (n = 5) and 0.79 +- 0.11 ms (n = 7) respectively, for Juveniles and 0.77 +- 0.08 ms
    #   (n = 6) and 0.87 +- 0.11 ms (n = 6) respectively, for Young adults" (EPSC, then IPSC; mouse
    #   P29-36, 36 degC; Pilati et al. 2016, J Physiol 594:3683, doi:10.1113/JP271929, Zotero
    #   6MBVR73Y). Measured rise "0.54 +- 0.05" ms (controls, same paper); the model gives 0.28 ms.
    #   Other mature data: 0.47 +- 0.03 ms (Fisch 2025, >P27, 35-37 degC), minimal evoked 1.27 ms
    #   (Haragopal et al. 2025, eNeuro, P26-50, 35 degC).
    SBC: float = 0.22
    GBC: float = 0.22
    LNTBC: float = 0.33  # fitted to Roberts 2014 Table 1: EPSP decay tau 3.84 ms ~ tau_m 4.04 ms, so the conductance itself decays fast; the old 3.8 matches the EPSP decay, not an EPSC decay (was 3.8)
    MNTBC: float = 0.11
    LSO: float = 0.50
    MSO: float = 0.18
    SPN: float = 1.0  # unused, unsourced


@dataclass
class TAUS_IN_RISE:
    # See TAUS_IN_DECAY.
    SBC: float = 0.24  # unused (was 2.0)
    GBC: float = 0.26  # unused (was 2.0)
    LNTBC: float = 2.0  # unused, unsourced
    MNTBC: float = 2.0  # unused, unsourced
    LSO: float = 0.56  # alpha limit (was 0.2)
    MSO: float = 0.60  # beta fit (was 0.2)
    SPN: float = 0.15  # unused, unsourced


@dataclass
class TAUS_IN_DECAY:
    # MSO 0.60 / 1.60 (was 0.2 / 0.5; the old comment kept 1.76), beta fit to a 10-90 % rise of
    #   0.53 ms and a decay of 1.76 ms. Decay: "the decay time constants for mIPSCs and evoked IPSCs
    #   (1.76 +- 0.13) were not significantly different" (gerbil 2-3 months, 34-36 degC; Couchman et
    #   al. 2010). Rise: "Neither the tau decay (2.0 +- 0.48 ms; mean +- s.d., n = 5 ...) nor the
    #   10-90% rise times (0.53 +- 0.23 ms ...) of the IPSCs at 36 degC were significantly different
    #   from the ones recorded at 32 degC" (gerbil P17; Magnusson et al. 2005). Myoga et al. 2014
    #   (P60-90, 35 degC) used "a decay time constant (tau IPSG) that represented our population
    #   average (1.5 ms)". No separate LNTB -> MSO kinetics exist; one value for both sources.
    # LSO 0.56 / 0.56 (was 0.2 / 0.5; the old comment kept 1.76, an MSO value), alpha limit on the
    #   evoked IPSC decay 0.87 ms of young adult mice (Pilati et al. 2016, quoted in TAUS_EX_DECAY;
    #   36 degC). Measured rise: "IPSC rise time ... to 0.48 +- 0.03 ms (n = 9) in Hearing onset
    #   mice, with no significant change thereafter"; the model gives 0.32 ms. E and I from the same
    #   cells keep their relative kinetics. Other mature data are slower: mIPSC "1.50+-0.12 ms"
    #   (mouse P17-30, 35 degC; Couchman et al. 2011, Hear Res 277:163, Zotero AAYTM3AX), minimal
    #   evoked 1.50 ms (Haragopal et al. 2025); gerbil mIPSC 1.2 ms at 32 degC (Walcher et al. 2011).
    # SBC 0.24 / 23.7 (unused, was 2.0 / 2.0): "The single-event eIPSCs exhibited remarkably slow
    #   synaptic decays (tau w = 23.7 +- 5.3 ms; 10%-90% rise time = 0.46 +- 0.18 ms, n = 43)"
    #   (gerbil SBC P22-33, 33 degC; Nerlich et al. 2014, J Neurosci 34:11604,
    #   doi:10.1523/JNEUROSCI.0719-14.2014). Weighted tau of a double exponential.
    # GBC 0.26 / 11.1 (unused, was 2.0 / 2.0): bushy cells, not split into SBC/GBC, "weighted decay
    #   time constant, tau w = 11.12 +- 0.78 ms" (evoked, mouse P29-39, 34 degC; Xie & Manis 2013);
    #   rise not measured there, the SBC rise of Nerlich et al. 2014 is used.
    SBC: float = 23.7
    GBC: float = 11.1
    LNTBC: float = 2.0  # unused, unsourced
    MNTBC: float = 2.0  # unused, unsourced
    LSO: float = 0.56
    MSO: float = 1.60
    SPN: float = 0.7  # unused, unsourced


GROUPS = {g.__name__: g for g in (POP_NUM, POP_CONV, SYN_DELAYS, EXC_REV, INH_REV,
                                  TAUS_EX_RISE, TAUS_EX_DECAY, TAUS_IN_RISE, TAUS_IN_DECAY)}


class SharedParameters:
    """Instances of the shared groups, with the same attribute names as the LIF Parameters
    (sp.POP_CONV.ANFs2GBCs, sp.TAUS_EX_RISE.MSO, ...)."""

    def __init__(self):
        self.n_ANFs = N_ANFS
        for name, group in GROUPS.items():
            setattr(self, name, group())
