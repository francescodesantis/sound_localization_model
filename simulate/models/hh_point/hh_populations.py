"""
Point-HH network: model and parameter set of each population, with sources and validation targets.

All cells run at 37 degC (human, in vivo). Kinetics fitted at room temperature are moved to 37 degC
with the per-channel Q10 rule in the model files (hh_rm03.nestml, hh_mntb_macica_q10.nestml);
conductances are scaled from T_g, the temperature they refer to. Literature check: Zotero library +
cnmodel source (2026-12-01). No human cellular recordings exist for these nuclei: parameters and
targets come from guinea pig, gerbil, mouse and rat, preferring low-frequency-hearing species.

    python validate_cell.py --preset GBC      (from simulate/)
"""

# R&M 2003 Table 1 sets (whole-cell nS, Cm 12 pF, 22 degC; species not named in the paper,
# "guineapig" in cnmodel). Reversal potentials of the R&M 2003 appendix.
RM03_COMMON = dict(C_m=12.0, g_L=2.0, E_Na=55.0, E_K=-70.0, E_h=-43.0, E_L=-65.0, T_kin=22.0)
# cnmodel XM13 bushy set (mouse; conductances = whole-cell measurements of Cao et al. 2007 at 33 degC,
# cnmodel ionchannels.py XM13_channels): Cm 26 pF, Na 1000, KHT 58, KLT 80, Ih 30, leak 2 nS.
# Used with gKLT 40 and gh 15 nS, the low ends of the measured ranges (Cao 2007: gKL 40-140, gh
# 14.5-56.6 nS): the means (80, 30) gave a slope Rin of 30 MOhm at 37 degC (39 at 33 degC) against
# the measured 67 +- 17; 40/15 give 59 MOhm, still phasic.
XM13_II = dict(C_m=26.0, g_Na=1000.0, g_KHT=58.0, g_KLT=40.0, g_h=15.0, g_L=2.0,
               E_Na=50.0, E_K=-84.0, E_h=-43.0, E_L=-65.0, T_kin=22.0, T_g=33.0)

RM03 = {
    "II": dict(g_Na=1000.0, g_KHT=150.0, g_KLT=200.0, g_h=20.0),
    "II-I": dict(g_Na=1000.0, g_KHT=150.0, g_KLT=35.0, g_h=3.5),
    "I-II": dict(g_Na=1000.0, g_KHT=150.0, g_KLT=20.0, g_h=2.0),
    "I-c": dict(g_Na=1000.0, g_KHT=150.0, g_KLT=0.0, g_h=0.5),
}

PRESETS = {
    "MNTBC": dict(
        model="hh_mntb_macica_q10_neuron", params={},
        choice="F. De Santis' NESTML MNTB model (Kv3.1 MNTB model of Wang et al. 1998 / Macica et "
               "al. 2003): Na, Kv3.1, KLT, leak; no Ih",
        species="mouse (Wang 1998) / rat (Macica 2003) MNTB slices, recorded at 20-22 degC",
        temperature="kinetics and conductances at 22 degC, moved to 37 degC with per-channel Q10",
        targets=dict(AP_halfwidth_ms=(0.31, 0.08, "Choudhury et al. 2020, mouse, 35 degC"),
                     pattern=("phasic", None, "MNTB principal cells fire 1-3 spikes to steps")),
    ),
    "GBC": dict(
        model="hh_rm03_neuron", params=dict(XM13_II),
        choice="Rothman & Manis 2003 type II bushy-cell channels with the conductances measured in "
               "mouse bushy cells at 33 degC (Cao et al. 2007; cnmodel XM13 set). The R&M 2003 "
               "guinea-pig set (22 degC) scaled to 37 degC gave Rin 14 MOhm and no spikes",
        species="mouse VCN bushy cells (Cao et al. 2007); R&M 2003 kinetics (guinea pig)",
        temperature="kinetics at 22 degC, conductances at 33 degC, both moved to 37 degC",
        steps=(-200, 3000, 100),
        targets=dict(Rin_MOhm=(67.2, 17.1, "Cao et al. 2007, mouse bushy, 33 degC"),
                     pattern=("phasic", None, "Cao et al. 2007: 1 AP (about half of cells) to 2-6 APs")),
    ),
    "SBC": dict(
        model="hh_rm03_neuron", params=dict(XM13_II),
        choice="as GBC (type II bushy, Cao et al. 2007 conductances): no evidence for a different "
               "type (the only SBC-specific model, Kuenzel et al. 2011, gerbil, also has "
               "type-II-level KLT); type II-I (R&M 2003: KLT 35 nS) is the variant if SBCs need more "
               "sustained firing",
        species="mouse VCN bushy cells (Cao et al. 2007); R&M 2003 kinetics (guinea pig)",
        temperature="kinetics at 22 degC, conductances at 33 degC, both moved to 37 degC",
        steps=(-200, 3000, 100),
        targets=dict(Rin_MOhm=(69.2, None, "Kuenzel et al. 2011 SBC model, gerbil"),
                     pattern=("phasic", None, "bushy cells: onset firing to current steps")),
    ),
    "LNTBC": dict(
        model="hh_rm03_neuron",
        params={**RM03_COMMON, **{k: 5 * v for k, v in RM03["I-c"].items()},
                "C_m": 60.0, "g_L": 15.0, "T_g": 22.0},
        choice="no published HH model of LNTB: R&M 2003 type I-c (tonic, no KLT) with all "
               "conductances and Cm x5, leak then raised to 15 nS to match Rin and tau of Roberts "
               "et al. 2014; type I-II gave phasic firing, against the sustained trains of LNTB; weakly constrained",
        species="R&M 2003 kinetics (guinea pig); targets from gerbil LNTB",
        temperature="kinetics and conductances at 22 degC, moved to 37 degC with per-channel Q10",
        targets=dict(rest_mV=(-60.0, 5.2, "Roberts et al. 2014, gerbil P18-22, 35 degC"),
                     tau_m_ms=(4.04, 2.26, "Roberts et al. 2014"),
                     Rin_MOhm=(56.5, 33.7, "Roberts et al. 2014 (steady state)"),
                     pattern=("tonic", None, "Roberts et al. 2014: sustained, non-adapting trains")),
    ),
    "MSO": dict(
        model="hh_rm03_neuron",
        params=dict(C_m=40.0, g_Na=3000.0, g_KHT=400.0, g_KLT=190.0, g_h=70.0, g_L=15.0,
                    E_Na=55.0, E_K=-84.0, E_h=-43.0, E_L=-65.0, T_kin=22.0, T_g=35.0),
        choice="R&M 2003 kinetics with conductances of the Khurana et al. 2011 single-compartment "
               "MSO model (gerbil, 35 degC; KLT 190, Ih 70, leak 15 nS), whole-cell Cm 40 pF "
               "(Mathews et al. 2010 soma + dendrites, 41 pF; Khurana's 25 pF gave tau 0.18 ms), refitted to its "
               "targets because Khurana's KLT/Ih kinetics are not R&M's; Na and KHT added for a "
               "somatic spike (Khurana spikes in an axon compartment), set to 3000/400 nS to match "
               "the 0.30 ms AP half-width of Fischl et al. 2016",
        species="gerbil MSO (low-frequency hearing)",
        temperature="R&M kinetics at 22 degC, conductances at 35 degC (Khurana), moved to 37 degC",
        targets=dict(Rin_MOhm=(8.2, 0.6, "Khurana et al. 2011, gerbil, 35 degC (Mathews 2010: 12.0)"),
                     tau_m_ms=(0.38, None, "Khurana et al. 2011, gerbil, 35 degC"),
                     rest_mV=(-61.7, 1.4, "Mathews et al. 2010, gerbil, 35 degC"),
                     AP_halfwidth_ms=(0.30, None, "Fischl et al. 2016, mouse P19-26, 36 degC"),
                     pattern=("phasic", None, "single onset AP (92 % of mouse MSO, Fischl 2016)")),
        steps=(-1000, 4000, 200),
    ),
    "LSO": dict(
        model="hh_rm03_neuron",
        params=dict(C_m=24.0, g_Na=4400.0, g_KHT=440.0, g_KLT=15.0, g_h=0.0, g_L=24.0,
                    E_Na=50.0, E_K=-75.0, E_h=-43.0, E_L=-60.0, v_shift=5.0, T_kin=22.0, T_g=37.0),
        choice="adjusted Wang & Colburn LSO model of Ashida et al. 2017 (Table 12): R&M 2003 "
               "kinetics, all curves shifted +5 mV, fitted to LSO ILD and AM tuning at 37 degC",
        species="R&M 2003 kinetics; fitted to LSO data (cat/gerbil tuning, mouse/gerbil membrane)",
        temperature="R&M kinetics at 22 degC moved to 37 degC with per-channel Q10 (Ashida: Q10 3 "
                    "on all rates); conductances already at 37 degC (not scaled)",
        targets=dict(Rin_MOhm=(46.3, 18.1, "Fisch thesis, mouse >P27, 35-37 degC (Ashida fit: 38.4)"),
                     tau_m_ms=(1.5, 0.7, "Fisch thesis, mouse, 35-37 degC"),
                     rheobase_pA=(650.0, 180.0, "Fisch thesis, mouse, 35-37 degC"),
                     pattern=("onset burst / tonic", None, "93 % onset burst (mouse); in vivo "
                              "LSO are choppers")),
        steps=(-200, 2000, 50),
    ),
}

# Synaptic weights of the point-HH network (peak conductance per synapse, nS; inhibitory
# negative), same pathway names as the LIF SYN_WEIGHTS. Wiring and synaptic kinetics are shared
# (models/shared_params.py); weights are not, because they are tuned to the cell model. The
# network reads them through params.Parameters (p.SYN_WEIGHTS, overridable per run). Starting
# point: a copy of the LIF weights (2026-12-02), not yet retuned for the HH cells (with them MSO
# does not follow its input and LNTB only partly).
SYN_WEIGHTS = dict(
    ANFs2SBCs=12.0, ANFs2GBCs=5.0,
    GBCs2LNTBCs=80.0, GBCs2MNTBCs=30.0,  # LNTB: as the LIF value since 2026-12-07 (was the old LIF 5.0)
    SBCs2LSO=5.0, MNTBCs2LSO=-80.0,
    SBCs2MSO=6.0, MNTBCs2MSO=-8.0, LNTBCs2MSO=0.0,
    MNTBCs2SPN=-40.0,
)
