"""
Reconstruction parameters for the LFP and ABR pipelines.

Two kinds of value live here:

1. Mirrored from the NEST network: population sizes, convergences, synaptic
   weights and delays, reversal and resting potentials, synaptic time
   constants. They are read live from simulate/models/lif/params.py
   through recon_core.config.brainstem and are never retyped here.
2. Reconstruction only: NEURON timestep, morphology geometry, probe layout,
   ABR filter band, conduction delays the point-neuron network cannot carry.

Synaptic conductances are the NEST weights, weight_uS = |NEST weight in
nS| * 1e-3, in every pipeline. The magnitude is taken because NEST signs a
synapse by its weight and NEURON by its reversal potential. A pathway with weight 0 in NEST is off here too.

Head frame (µm): x dorsoventral, y rostrocaudal, z mediolateral. The geometry
lives in recon_core.config.head_geometry and is re-exported at the end.
"""

import os

import numpy as np

from recon_core.config import brainstem
from recon_core.utils.signal_utils import srate_from_dt

# Live NEST parameter set. Attribute access mirrors params.py exactly:
# BRAINSTEM.POP_NUM.n_MSOs, BRAINSTEM.E_L.MSO, BRAINSTEM.POP_CONV.SBCs2MSOs
BRAINSTEM = brainstem.parameters()


# ===========================================================================
# Synaptic conductances
# ===========================================================================
NS_TO_US = 1e-3


def syn_weight(pathway):
    """NEURON conductance in µS for one pathway, from the live NEST weight
    (0.0 when the pathway is off in NEST)."""
    nest_ns = getattr(BRAINSTEM.SYN_WEIGHTS, pathway)
    return abs(float(nest_ns)) * NS_TO_US


# ===========================================================================
# Simulation (reconstruction-only)
# ===========================================================================
DT = 0.026        # ms   NEURON timestep (38.5 kHz), shared by every pipeline
# The composite sums every record on one time axis: changing TSTOP requires
# regenerating every record.
TSTOP = 30.0      # ms
SRATE = srate_from_dt(DT)   # Hz

# NEURON temperature; every mechanism scales its gating rates by Q10.
BODY_TEMPERATURE_C = 37.0


# ===========================================================================
# Scalp recording
# ===========================================================================
ELECTRODES = ('Cz', 'M1', 'M2')       # vertex and both mastoids
DERIVATIONS = ('Cz-M1', 'Cz-M2', 'Cz-avg', 'FPz-M1', 'FPz-M2')

# Scalp band-pass: causal 2nd-order Butterworth (sosfilt, forward only), as an
# analogue recording amplifier. A zero-phase filter smears the large wave III
# backwards and cancels wave II. signal_utils.bandpass uses these as defaults.
BAND_DEFAULT = (100., 3000.)    # Hz
BAND_ORDER = 2
BAND_CAUSAL = True


# ===========================================================================
# Probe (near-field LFP)
# ===========================================================================
N_CH = 16                 # linear probe channels, spanning z
SIGMA_EXTRACELLULAR = 0.3   # S/m


def probe_z(half_span_um):
    """Channel depths for a linear probe spanning ±`half_span_um` along z."""
    return np.linspace(-half_span_um, half_span_um, N_CH)


def probe_positions(half_span_um, axis='z'):
    """(x, y, z) channel coordinates for a linear probe along `axis`.

    The probe runs along the dendritic axis, the direction the current dipole
    points, so it sees the sink/source pair as a depth profile. Perpendicular
    to it the probe would sample the tonotopic gradient and little dipole.
    """
    span = np.linspace(-half_span_um, half_span_um, N_CH)
    zero = np.zeros(N_CH)
    return {'x': (span, zero, zero),
            'y': (zero, span, zero),
            'z': (zero, zero, span)}[axis]


# ===========================================================================
# MSO, medial superior olive (binaural coincidence detector)
# ===========================================================================
N_MSO_TOTAL = BRAINSTEM.POP_NUM.n_MSOs
# Starting voltage = the cell's own rest: soma V_m after 300 ms without input at 37 degC and the
# network dt, measured by models/validate_cell_neuron.py (2026-12-10), rounded to 0.1 mV. It is
# only the initial condition, but it no longer borrows the LIF E_L (a point-network parameter).
# MSO -60.0: held by Ih against KLT (models/mso/mso_model.hoc, KLT + Ih, no Na), fitted to the
# measured -60 mV (Magnusson et al. 2005; the LIF E_L.MSO has the same value).
# Glycinergic reversal: the shared INH_REV.MSO, -90 mV (gramicidin, Magnusson et al. 2005).
MSO_V_INIT = -60.0
MSO_INH_REV = BRAINSTEM.INH_REV.MSO

# Pre-settle, ms: every MSO / LSO / GBC cell is integrated with no input for
# this long BEFORE t = 0, so it is at rest when recording starts
# (population.presettle; LFPy cannot take tstart < 0 at this DT). Shortest value
# of a 0-400 ms scan whose resting drift at the blank edge is <= 10 % of the
# unsettled one: MSO 10 ms (fast KLT/Ih), LSO 200 ms (slow Ih), GBC 10 ms (the
# nodal K+ leak holds the nodes at -82 mV against a -66 mV soma).
MSO_PRESETTLE_MS = 10.0
GBC_PRESETTLE_MS = 10.0

# Elliptic cylinder insertion volume.
MSO_RADIUS_X = 255.0     # µm  tonotopic half-axis
MSO_RADIUS_Y = 2845.0    # µm  rostrocaudal half-axis
MSO_PROBE_HALF_SPAN = 400.0   # µm

# Bipolar morphology: contra SBC on the medial dendrite, ipsi SBC on the
# lateral one, inhibition on the soma (Cant & Hyson 1992; Joris 1998).
# Placement is by section name (MSO_LAYER_SECTIONS); the z bands below only
# give hybridLFPy its layer count and indices.
MSO_LAYER_SECTIONS = ['dend_medial', 'dend_lateral', 'soma']
MSO_LAYERS = [
    [10., 160.],     # medial dendrite
    [-160., -10.],   # lateral dendrite
    [-10., 10.],     # soma
]

# Input band. The MSO is restricted to low CFs, mapped onto its tonotopic
# index through the ERB scale (see tonotopic_index).
MSO_FREQ_MIN = 200.0     # Hz
MSO_FREQ_MAX = 4000.0    # Hz

MSO_SYNAPSES = {
    'SBC': {
        'syntype': 'Exp2Syn',
        'tau1': BRAINSTEM.TAUS_EX_RISE.MSO,
        'tau2': BRAINSTEM.TAUS_EX_DECAY.MSO,
        'e': BRAINSTEM.EXC_REV.MSO,
        'weight': syn_weight('SBCs2MSO'),
    },
    'MNTBC': {
        'syntype': 'Exp2Syn',
        'tau1': BRAINSTEM.TAUS_IN_RISE.MSO,
        'tau2': BRAINSTEM.TAUS_IN_DECAY.MSO,
        'e': MSO_INH_REV,
        'weight': syn_weight('MNTBCs2MSO'),
    },
    'LNTBC': {
        'syntype': 'Exp2Syn',
        'tau1': BRAINSTEM.TAUS_IN_RISE.MSO,
        'tau2': BRAINSTEM.TAUS_IN_DECAY.MSO,
        'e': MSO_INH_REV,
        'weight': syn_weight('LNTBCs2MSO'),       # 0 in the NEST model
    },
}

# Synapses per presynaptic population per layer, matching MSO_LAYERS.
# Column order: SBC_contra, SBC_ipsi, MNTBC_ipsi, LNTBC_ipsi.
# One table for both pipelines, all counts from POP_CONV.
MSO_CONVERGENCE = [
    [BRAINSTEM.POP_CONV.SBCs2MSOs, 0, 0, 0],    # medial dendrite, contra SBC
    [0, BRAINSTEM.POP_CONV.SBCs2MSOs, 0, 0],    # lateral dendrite, ipsi SBC
    [0, 0, BRAINSTEM.POP_CONV.MNTBCs2MSOs,      # soma, inhibition
     BRAINSTEM.POP_CONV.LNTBCs2MSOs],
]

# --- MNTB -> MSO / LSO delay ------------------------------------------------
# NEST-driven pipeline: NEST's MNTBCs2MSO / MNTBCs2LSO delays. Chain: the
# axon-terminal spikes + MNTB_TARGET_SYNAPTIC_MS only.
# MNTB_{MSO,LSO}_CONDUCTION_MS: soma -> terminal transit measured by
# models/mntb/build_mntb_axon.py (hash-checked; reference only).
from recon_core.config import mntb_axon as _mntb_axon   # noqa: E402
if os.environ.get(_mntb_axon.BUILDING_ENV):
    _MNTB_TRANSIT = {'mso_ms': float('nan'), 'lso_ms': float('nan')}   # builder only
else:
    _MNTB_TRANSIT = _mntb_axon.load_transit()
MNTB_MSO_CONDUCTION_MS = _MNTB_TRANSIT['mso_ms']
MNTB_LSO_CONDUCTION_MS = _MNTB_TRANSIT['lso_ms']
# MNTB -> MSO/LSO synaptic delay (chain only), glycinergic bouton. No
# measurement found; 0.30 ms is an assumption.
MNTB_TARGET_SYNAPTIC_MS = 0.30

# --- SBC axon (NEURON chain only; models/avcn/build_sbc_axon.py) -------------
# Branched myelinated axon on the SBC_S113 cell: main axon to the contra MSO
# (continuing up the contra LL), ipsi MSO branch, LSO branch. It enters the
# chain as soma -> terminal transits and a dipole template; the NEST-driven
# pipeline keeps NEST's delays. Internodes are ratios to the GBC tract
# internode (the builder asserts they agree; params must not import NEURON).
# Nodes carry the GBC absolute nodal Na and KHT.
_GBC_INTERNODE_UM = 250.0          # axon_builder.INTERNODE_LEN_TRACT
# Ford et al. 2015 Nat Commun 6:8073 (gerbil): SBC vs GBC internode, um.
FORD_2015_SBC_INTERNODE_UM, FORD_2015_GBC_INTERNODE_UM = 164.8, 208.9
#: Main axon core: cat SBC trapezoid-body fibre 4.0 um (midpoint of 3-5 um;
#: Brownell 1975, "Organization of the cat trapezoid body and the discharge
#: characteristics of its fibers", Brain Res 94:413) x g-ratio 0.65. Its CV
#: (12.0 m/s) is reported, not targeted (gerbil CN -> contra MSO 18 m/s: Sierksma
#: & Borst 2026, "Dissection of the contribution of bushy cell delays to sound
#: localization in juvenile and adult Mongolian gerbils", bioRxiv).
BROWNELL_1975_SBC_FIBRE_UM = 4.0
SBC_MAIN_CORE_UM = round(0.65 * BROWNELL_1975_SBC_FIBRE_UM, 4)
#: Ipsi MSO branch core: main core x the ipsi / contra diameter ratio of Seidl &
#: Rubel 2016, "Systematic and differential myelination of axon collaterals in
#: the mammalian auditory brainstem" (Glia 64:487; gerbil P20, 1.00 vs 1.27 um).
#: CV 9.77 m/s, below Sierksma & Borst's ipsi 14 m/s (reported deviation).
SEIDL_RUBEL_2016_IPSI_CONTRA_DIAM_UM = (1.00, 1.27)
SBC_IPSI_CORE_UM = round(SBC_MAIN_CORE_UM * SEIDL_RUBEL_2016_IPSI_CONTRA_DIAM_UM[0]
                         / SEIDL_RUBEL_2016_IPSI_CONTRA_DIAM_UM[1], 4)
#: Calibre variants: every core x (1 + delta_m), delta_m = SD x
#: Phi^-1((m + 0.5) / N), SD/mean 0.16 (Beckius et al. 1999: SBC axon 2.09 +-
#: 0.33 um at the midline). Assigned by CF in N equal tonotopic bands, low CF
#: thick (sbc_axon.variant_of_cell): the GBC direction of Ford et al. 2015,
#: "Tuning of Ranvier node and internode properties in myelinated axons to
#: adjust action potential timing", applied to the SBC (assumption).
SBC_AXON_VARIANT_SD = 0.16
SBC_AXON_N_VARIANTS = 8
#: Floor on a variant's main core: below it the main axon fires twice at the
#: contra MSO arbor root. Measured, not sourced; branches are not floored.
SBC_AXON_VARIANT_MIN_CORE_UM = 1.97
#: Main internode: GBC tract internode x Ford 2015 SBC / GBC ratio = 197.2 um.
SBC_MAIN_INTERNODE_UM = round(_GBC_INTERNODE_UM * FORD_2015_SBC_INTERNODE_UM
                              / FORD_2015_GBC_INTERNODE_UM, 1)
# Seidl & Rubel 2016 (gerbil P20): ipsi vs contra SBC->MSO internodes, um.
SEIDL_RUBEL_2016_IPSI_INTERNODE_UM, SEIDL_RUBEL_2016_CONTRA_INTERNODE_UM = 51.0, 95.0
#: Both branches: main internode x 51 / 95 = 105.9 um (the LSO branch is taken
#: as an ipsilateral collateral; no LSO data).
SBC_BRANCH_INTERNODE_UM = round(SBC_MAIN_INTERNODE_UM
                                * SEIDL_RUBEL_2016_IPSI_INTERNODE_UM
                                / SEIDL_RUBEL_2016_CONTRA_INTERNODE_UM, 1)
#: LSO branch core solved for this CV (assumption, no LSO-branch data).
SBC_LSO_BRANCH_CV_M_S = 14.0
#: SBC -> MSO/LSO synaptic delay (chain only), added to each transit; equal to
#: MNTB_TARGET_SYNAPTIC_MS (no SBC-specific measurement).
SBC_TARGET_SYNAPTIC_MS = 0.30
#: Written on chain AVCN:SBC / AVCN:SBCaxon records as `sbc_axon_model`;
#: records of another version are stale. Bump whenever the SBC axon changes.
SBC_AXON_MODEL_VERSION = 8
#: GBC absolute nodal Na: REF_NS_II nacncoop 3000 nS x 0.1 / VCN_c09 soma area
#: (um2) x node scale 10. Literals because params must not import NEURON;
#: build_sbc_axon asserts equality with gbc_biophysics.
SBC_AXON_NODE_NACNCOOP_S_CM2 = 3000.0 * 0.1 / 1340.3595793439094 * 10.0
#: GBC absolute nodal KHT: REF_NS_II khtbc 58 nS x 0.1 / soma area x 3.
SBC_AXON_NODE_KHTBC_S_CM2 = 58.0 * 0.1 / 1340.3595793439094 * 3.0
#: Nodal K+ leak (pas, e_pas = E_K), the TRAAK/TREK-1-like nodal conductance
#: (Brohawn et al. 2019 eLife 8:e50403); without it the axon fires by itself.
#: Solved by build_sbc_axon so the median main-axon node rests at -82 mV
#: (Kanda et al. 2019 Neuron 104:960); the builder refuses a stale value.
SBC_AXON_NODE_K_LEAK_S_CM2 = 0.001722
# SBC_AXON_TRANSIT is loaded after SBC_SYNAPSES (AVCN section below).

# ANF_CN_CONDUCTION_MS is not added: MSO and LSO use the NEST delays as they are.
MSO_DELAYS = [BRAINSTEM.SYN_DELAYS.SBCs2MSOcontra,
              BRAINSTEM.SYN_DELAYS.SBCs2MSOipsi,
              BRAINSTEM.SYN_DELAYS.MNTBCs2MSO,
              BRAINSTEM.SYN_DELAYS.LNTBCs2MSO]

# hybridLFPy bookkeeping. J_yX and tau_yX go into the population metadata but
# never reach the cell: insert_all_synapses overrides both from the *_SYNAPSES
# tables above. Derived here so the metadata matches what was simulated.
def _bookkeeping(synapses, order):
    """(J_yX, tau_yX) for hybridLFPy, read off the synapse table."""
    return ([synapses[pop]['weight'] for pop in order],
            [synapses[pop]['tau2'] for pop in order])


MSO_J_YX, MSO_TAU_YX = _bookkeeping(
    MSO_SYNAPSES, ['SBC', 'SBC', 'MNTBC', 'LNTBC'])


# ===========================================================================
# LSO, lateral superior olive (ILD coder)
# ===========================================================================
N_LSO_TOTAL = BRAINSTEM.POP_NUM.n_LSOs
LSO_V_INIT = BRAINSTEM.E_L.LSO
LSO_PRESETTLE_MS = 200.0      # see MSO_PRESETTLE_MS for the rule and the scan

# Human dimensions, reoriented: long axis rostrocaudal, tonotopy mediolateral
# (lateral is low CF).
from recon_core.config.head_geometry import LSO_HALF_HEIGHT_Y   # noqa: E402  µm, defined there (crossed LSO route)
LSO_RADIUS_X = 400.0         # µm  dorsoventral semi-axis
LSO_RADIUS_Z = 600.0         # µm  mediolateral / tonotopic semi-axis
# LSO dendrites run along y, perpendicular to the tonotopic axis, so the probe
# runs along y as well. 500 µm brackets the 413.5 µm dendrite tips.
LSO_PROBE_AXIS = 'y'
LSO_PROBE_HALF_SPAN = 500.0  # µm

# One layer covering everything. hybridLFPy assigns synapses by absolute z but
# the reoriented nucleus spreads somas along z, so placement is by section name
# instead (see LSOPopulation).
LSO_LAYERS = [[-1.0e4, 1.0e4]]

LSO_SYNAPSES = {
    'SBC': {
        'syntype': 'Exp2Syn',
        'tau1': BRAINSTEM.TAUS_EX_RISE.LSO,
        'tau2': BRAINSTEM.TAUS_EX_DECAY.LSO,
        'e': BRAINSTEM.EXC_REV.LSO,
        'weight': syn_weight('SBCs2LSO'),
    },
    'MNTBC': {
        'syntype': 'Exp2Syn',
        'tau1': BRAINSTEM.TAUS_IN_RISE.LSO,
        'tau2': BRAINSTEM.TAUS_IN_DECAY.LSO,
        'e': BRAINSTEM.INH_REV.LSO,
        'weight': syn_weight('MNTBCs2LSO'),
    },
}
LSO_CONVERGENCE = [[BRAINSTEM.POP_CONV.SBCs2LSOs, BRAINSTEM.POP_CONV.MNTBCs2LSOs]]
LSO_DELAYS = [BRAINSTEM.SYN_DELAYS.SBCs2LSO, BRAINSTEM.SYN_DELAYS.MNTBCs2LSO]   # NEST, see MSO
LSO_J_YX, LSO_TAU_YX = _bookkeeping(LSO_SYNAPSES, ['SBC', 'MNTBC'])

# LSO principal-cell axon conduction velocity (models/mso/build_lso_axon.py):
# central myelinated fibre, 3.0-3.5 m/s per µm outer diameter at 2.3 µm.
LSO_AXON_CONDUCTION_VELOCITY_M_S = 7.4

# Lateral-lemniscus conduction velocity of the MSO/LSO ascending trunk
# (models/mso/lemniscal_axon.py): Moore et al. 1996 (Ear Hear 17:411), human
# adult, measured on the CN -> contralateral MSO segment and applied to the LL.
LL_CONDUCTION_VELOCITY_M_S = 20.0

# Trunk bins K of the MSO/LSO lemniscal-axon template (axon_template.py):
# K equal-arc trunk groups + 'dnll' + 'ic' per route. The smallest K whose
# doubling moves every Cz-M1 / Cz-avg peak by < 1 % is 4 (MSO, LSO uncrossed)
# and 8 (LSO crossed); the largest is taken.
AXON_TEMPLATE_TRUNK_BINS = 8

# Record-content versions. Every dipole record carries its nucleus's version;
# records of another version are stale. Bump on any change to that cell.
AXON_MODEL_VERSION = 1      # MSO / LSO (lemniscal axon)
MNTB_MODEL_VERSION = 4
GBC_MODEL_VERSION = 5       # GBCsoma / GBCaxon (the SBC has SBC_AXON_MODEL_VERSION)

# LSO output routes (main_reconstruct_lso.lso_route).
# Mellott et al. 2022 J Comp Neurol 530:506 (gerbil): LSO principal cells are
# 75.9% excitatory (ipsi-projecting 33.4%, contra 66.6%) and 24.1% inhibitory
# (ipsi 94.9%, contra 5.1%). Ipsi = 'uncrossed', contra = 'crossed'.
LSO_ROUTE_FRACTIONS = {
    'excitatory': {'fraction': 0.759, 'uncrossed': 0.334, 'crossed': 0.666},
    'inhibitory': {'fraction': 0.241, 'uncrossed': 0.949, 'crossed': 0.051},
}
# Tonotopic bias, per (class, route): the fraction of those cells in the LSO's
# low / middle / high CF limb. Mellott 2022: ipsi-projecting excitatory cells
# 52.6% low vs 15.2% high limb (middle = the remainder). Contra-projecting
# excitatory ("near-uniform, slight high bias", no number) and both inhibitory
# routes are taken uniform. Limbs map onto CF thirds by tonotopic index.
_UNIFORM = (1. / 3., 1. / 3., 1. / 3.)
LSO_ROUTE_CF_LIMBS = {
    ('excitatory', 'uncrossed'): (0.526, 1. - 0.526 - 0.152, 0.152),
    ('excitatory', 'crossed'): _UNIFORM,
    ('inhibitory', 'uncrossed'): _UNIFORM,
    ('inhibitory', 'crossed'): _UNIFORM,
}
# Bilateral cells (both routes fire): Glendenning & Masterton 1983 (<5%, cat),
# rounded; taken out of both pools proportionally (x 0.97), uniform in CF.
LSO_BILATERAL_FRACTION = 0.03
LSO_ROUTES = ('uncrossed', 'crossed', 'bilateral')


def lso_route_probabilities():
    """p(route | CF third) for thirds 0 (low), 1 (middle), 2 (high).

    Bayes on the tables above: p(route, third) = sum over classes of
    p(class) p(route | class) p(third | class, route); p(third) is its
    marginal over routes, so p(route | third) = p(route, third) / p(third).
    The bilateral fraction is then taken out of both routes proportionally.
    Returns ((p_uncrossed, p_crossed, p_bilateral),) * 3, each row sums to 1.
    """
    joint = np.zeros((2, 3))
    for cls, f in LSO_ROUTE_FRACTIONS.items():
        for j, route in enumerate(('uncrossed', 'crossed')):
            joint[j] += f['fraction'] * f[route] * np.asarray(
                LSO_ROUTE_CF_LIMBS[(cls, route)])
    cond = joint / joint.sum(axis=0)
    keep = 1. - LSO_BILATERAL_FRACTION
    return tuple((keep * cond[0, t], keep * cond[1, t], LSO_BILATERAL_FRACTION)
                 for t in range(3))


# ===========================================================================
# AVCN, bushy cells (globular and spherical)
# ===========================================================================
# Both are driven by ANF endbulbs of Held and share one Population class. They
# differ in morphology, channel densities and endbulb count.
GBC_V_INIT = -65.9    # mV  own rest (see MSO_V_INIT); was -65, the leak reversal
SBC_V_INIT = -62.0    # mV  own rest; was -65, the leak reversal

N_GBC_TOTAL = BRAINSTEM.POP_NUM.n_GBCs
N_SBC_TOTAL = BRAINSTEM.POP_NUM.n_SBCs
GBC_ENDBULBS = BRAINSTEM.POP_CONV.ANFs2GBCs   # 20 modified endbulbs
SBC_ENDBULBS = BRAINSTEM.POP_CONV.ANFs2SBCs   # 3 large axosomatic endbulbs

AVCN_RADIUS_X = 400.0    # µm  tonotopic half-axis
GBC_RADIUS_Y = 600.0     # µm  rostrocaudal half-axis (caudal AVCN)
SBC_RADIUS_Y = 875.0     # µm  the spherical-cell area spans the rostral ~1.75 mm
AVCN_PROBE_HALF_SPAN = 300.0   # µm  bushy cells are smaller than MSO/LSO

AVCN_LAYERS = [[-100.0, 100.0]]   # placement is by section name, not by depth

# Every GBC axon is aligned to one direction so their axial currents summate;
# see AVCN_AXON_HEAD_DIR in head_geometry.
# SBC endbulbs of Held are axosomatic (Keine et al. 2015 J Neurosci 35:8579).
SBC_ENDBULB_WEIGHTS = {'soma': 1.0}

GBC_SYNAPSES = {
    'ANF': {
        'syntype': 'Exp2Syn',
        'tau1': BRAINSTEM.TAUS_EX_RISE.GBC,
        'tau2': BRAINSTEM.TAUS_EX_DECAY.GBC,
        'e': BRAINSTEM.EXC_REV.GBC,
        'weight': syn_weight('ANFs2GBCs'),
    },
}
SBC_SYNAPSES = {
    'ANF': {
        'syntype': 'Exp2Syn',
        'tau1': BRAINSTEM.TAUS_EX_RISE.SBC,
        'tau2': BRAINSTEM.TAUS_EX_DECAY.SBC,
        'e': BRAINSTEM.EXC_REV.SBC,
        'weight': syn_weight('ANFs2SBCs'),
    },
}
GBC_CONVERGENCE = [[GBC_ENDBULBS]]
SBC_CONVERGENCE = [[SBC_ENDBULBS]]

# SBC_AXON_TRANSIT: soma -> terminal transits measured by
# models/avcn/build_sbc_axon.py (sbc_axon_transit.json). A missing file, a stale
# content hash or a drive measured under other live values raises here.
SBC_AXON_LIVE = {
    'weight_uS': SBC_ENDBULBS * SBC_SYNAPSES['ANF']['weight'],
    'tau1': SBC_SYNAPSES['ANF']['tau1'], 'tau2': SBC_SYNAPSES['ANF']['tau2'],
    'e': SBC_SYNAPSES['ANF']['e'], 'v_init': SBC_V_INIT,
    'celsius': BODY_TEMPERATURE_C,
    'node_nacncoop_S_cm2': SBC_AXON_NODE_NACNCOOP_S_CM2,
    'node_khtbc_S_cm2': SBC_AXON_NODE_KHTBC_S_CM2,
    'node_k_leak_S_cm2': SBC_AXON_NODE_K_LEAK_S_CM2,
    'ipsi_core_um': SBC_IPSI_CORE_UM,
    'lso_cv_m_s': SBC_LSO_BRANCH_CV_M_S,
    'main_core_um': SBC_MAIN_CORE_UM,
    'variant_sd': SBC_AXON_VARIANT_SD,
    'n_variants': SBC_AXON_N_VARIANTS,
    'variant_min_core_um': SBC_AXON_VARIANT_MIN_CORE_UM,
}
from recon_core.config import sbc_axon as _sbc_axon     # noqa: E402
if os.environ.get(_sbc_axon.BUILDING_ENV):
    SBC_AXON_TRANSIT = {'contra_mso_ms': float('nan'), 'ipsi_mso_ms': float('nan'),
                        'lso_ms': float('nan')}       # builder only
else:
    SBC_AXON_TRANSIT = _sbc_axon.load_transit(live=SBC_AXON_LIVE)
# GBC_DELAYS, SBC_DELAYS: NEST's ANFs2GBCs / ANFs2SBCs, defined with the ANF
# conduction below (the chain uses ANF_AVCN_DELAY_MS).
SYN_DELAY_SCALE = [None]      # no jitter on the endbulb delay

#: The GBC dipole groups: one run, recorded as two edge groups that partition
#: the cell (soma + dendrites + AIS, and the axon) and sum to the whole-cell moment.
GBC_GROUPED_GROUPS = ('GBCsoma', 'GBCaxon')


# ===========================================================================
# MNTB, medial nucleus of the trapezoid body
# ===========================================================================
N_MNTB_TOTAL = BRAINSTEM.POP_NUM.n_MNTBCs
MNTB_V_INIT = -66.5   # mV  own rest (see MSO_V_INIT); was the LIF E_L.MNTBC, -70

MNTB_RADIUS_X = 200.0     # µm  tonotopic (mediolateral) half-axis, high CF medial
MNTB_RADIUS_Y = 2000.0    # µm  rostrocaudal half-axis: the human MNTB spans 4 mm (Kulesza 2008)
MNTB_PROBE_HALF_SPAN = 300.0   # µm  brackets the ±67 µm dendrite tips

# Model-z bands of models/mntb/mntb_model_{right,left}.hoc (build_mntb_axon).
# The calyx is placed on soma segments by MNTBPopulation.select_synapse_idx,
# whatever else falls in the soma band (the hillock starts at the soma centre).
MNTB_LAYERS = [
    [10.0, 70.0],     # dend_A (+z)
    [-70.0, -10.0],   # dend_B (-z)
    [-10.0, 10.0],    # soma, where the axosomatic calyx lands
]

# The calyx of Held is the fastest synapse in the model.
MNTB_SYNAPSES = {
    'GBC': {
        'syntype': 'Exp2Syn',
        'tau1': BRAINSTEM.TAUS_EX_RISE.MNTBC,
        'tau2': BRAINSTEM.TAUS_EX_DECAY.MNTBC,
        'e': BRAINSTEM.EXC_REV.MNTBC,
        'weight': syn_weight('GBCs2MNTBCs'),
    },
}
MNTB_CONVERGENCE = [[0], [0], [BRAINSTEM.POP_CONV.GBCs2MNTBCs]]   # soma only

# --- GBC -> MNTB delay ------------------------------------------------------
# NEST-driven pipeline: NEST's GBCs2MNTBCs. The chain carries the crossing in
# NEURON and keeps only the synaptic delay: 0.20 ms, low end of the calyx of
# Held presynaptic current -> EPSC onset, 0.2-0.3 ms at 35 degC (Fedchyshyn &
# Wang 2007 J Physiol 581:581).
GBC_MNTB_SYNAPTIC_MS = 0.20

# --- NetCon spike-detection thresholds, one per recording site -------------
#   soma  -20 mV: bushy-cell and MNTB somatic APs (SBC soma APs peak near -9 mV,
#                 so 0 mV would miss most of them).
#   node  -10 mV: nodes of Ranvier on the GBC axon (peaks 40-50 mV).
SOMA_SPIKE_THRESHOLD_MV = -20.0
NODE_SPIKE_THRESHOLD_MV = -10.0

MNTB_DELAYS = [BRAINSTEM.SYN_DELAYS.GBCs2MNTBCs]   # NEST, see above
MNTB_J_YX, MNTB_TAU_YX = _bookkeeping(MNTB_SYNAPSES, ['GBC'])


# ===========================================================================
# Cochlear tonotopy
# ===========================================================================
# The cochlear model's CF range, from simulate/utils/cochlea_utils.py.
CF_MIN_HZ = 125.0
CF_MAX_HZ = 20000.0
N_ANF_TOTAL = BRAINSTEM.n_ANFs

# Auditory-nerve generator.
ANF_N_BINS = 25          # ~1 mm bins along the ~24 mm nerve
# Central axon diameter of the default fibre (human central process, Rattay et
# al. 2013); the myelin is derived from it (anf_biophysics.central_myelin_cm).
ANF_FIBER_DIAM = 3.5     # µm

#: Wave I representations of the auditory nerve. They are alternatives and are
#: never summed:
#:   'fibre'    every bin of the nerve (--anf-source full)
#:   'distal'   boundary reading: only the distal bins, collapsed to an
#:              aperture source at the modiolus (--anf-source boundary
#:              --wave1-source aperture). A travelling AP self-cancels in the
#:              far field; what reaches the scalp is the distal CAP plus the
#:              stationary potentials at conductivity junctions (Martin,
#:              Pratt & Schwegler 1995).
#:   'modiolus' boundary source at the canal entry (default;
#:              --anf-source boundary --wave1-source modiolus)
ANF_DISTRIBUTED_GROUP = 'fibre'
ANF_DISTAL_GROUP = 'distal'
ANF_MODIOLUS_GROUP = 'modiolus'
#: 'distal_bins' the distal bins of the nerve at their own positions and
#:              orientations, cut at boundary_dipole.DISTAL_END_UM
#:              (--anf-source product). The cut is itself the boundary that
#:              shapes wave I: dropping the fibre past it is a lead-field step
#:              to zero there.
ANF_DISTAL_BINS_GROUP = 'distal_bins'

#: Wave I representation -> the --anf-source mode that selects it. Any ANF
#: generator that is not a stationary junction must be listed here, or
#: main_abr_full refuses to assemble.
ANF_WAVE1_GROUPS = {
    ANF_DISTRIBUTED_GROUP: ('full',),            # --anf-source full
    ANF_DISTAL_BINS_GROUP: ('product',),         # --anf-source product
    ANF_DISTAL_GROUP:      ('boundary',),        # --anf-source boundary --wave1-source aperture
    ANF_MODIOLUS_GROUP:    ('boundary',),        # --anf-source boundary --wave1-source modiolus
}

#: Stationary junction potentials (Martin, Pratt & Schwegler 1995): porus = I_n,
#: brainstem entry = II_p.
ANF_STATIONARY_GROUPS = ('porus', 'brainstem')

#: The product mode writes its own junction records, p = alpha * L * I_ax with
#: no kappa and no transition kernel, under these names.
ANF_PRODUCT_SUFFIX = '_product'

#: Junction records each --anf-source assembles.
ANF_JUNCTION_GROUPS = {
    'boundary': ANF_STATIONARY_GROUPS,
    'full': ANF_STATIONARY_GROUPS,
    'product': tuple(g + ANF_PRODUCT_SUFFIX for g in ANF_STATIONARY_GROUPS),
}

# Inter-fibre dispersion: five central-axon diameters spanning the human range
# (2.0-3.75 µm), equally weighted.
ANF_DIAM_SET = (2.0, 2.4, 2.9, 3.35, 3.75)    # µm
ANF_DIAM_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 1.0)

#: Node diameter as a fraction of fibre diameter.
ANF_NODE_DIAM_RATIO = 2.0 / 3.0
ANF_PERIPH_DIAM = 1.5    # um  peripheral dendrite (human: 1.0-2.0 um)
ANF_NODE_DIAM = 2.0      # um
ANF_NODE_LEN = 1.0       # um
ANF_INTERNODE_LEN = 300.0  # um  ~100x fibre diameter
ANF_SOMA_DIAM = 22.0     # um  human SGN soma, unmyelinated

# Human peripheral dendrite: myelinated except for the terminal at the organ of
# Corti and short pre- and post-somatic segments; the soma is unmyelinated.
ANF_TERMINAL_LEN = 10.0     # um  unmyelinated terminal, organ of Corti
ANF_PRESOMA_LEN = 100.0     # um  unmyelinated pre-somatic segment
ANF_POSTSOMA_LEN = 5.0      # um  unmyelinated post-somatic segment
ANF_PERIPH_N_NODES = 6      # nodes on the myelinated peripheral dendrite
ANF_PERIPH_NODE_DIAM = 1.0  # um  node diameter there (fibre is 1.5 um)
ANF_V_INIT = -65.0       # mV
# Conduction velocity range of this repository's ANF cable, measured per fibre
# diameter in ANF_DIAM_SET over the 24 mm path (terminal to most central node):
#     diam µm   2.00    2.40    2.90    3.35    3.75
#     CV m/s    10.03   11.68   13.78   15.13   16.48
ANF_CV_RANGE_MS = (10.03, 16.48)   # m/s


def _erb_number(freq_hz):
    """Glasberg & Moore (1990) ERB-rate scale."""
    return 21.3 * np.log10(1.0 + freq_hz / 229.0)


def tonotopic_index(freq_hz, n_total):
    """Index of a characteristic frequency in a tonotopic population.

    Populations are laid out linearly on the ERB scale, as the cochlear model
    distributes its characteristic frequencies.
    """
    span = _erb_number(CF_MAX_HZ) - _erb_number(CF_MIN_HZ)
    frac = (_erb_number(freq_hz) - _erb_number(CF_MIN_HZ)) / span
    return int(round(float(np.clip(frac, 0.0, 1.0)) * (n_total - 1)))


# ===========================================================================
# Head model (re-exported; defined in recon_core/config/head_geometry.py)
# ===========================================================================
from recon_core.config.head_geometry import (          # noqa: E402,F401
    FOUR_SPHERE_RADII, FOUR_SPHERE_SIGMAS, ELECTRODE_POS,
    NUCLEUS_POS_UM, MSO_POS_UM, LSO_POS_UM, AVCN_POS_UM, SBC_POS_UM, MNTB_POS_UM,
    AVCN_AXON_TARGET, AVCN_AXON_HEAD_DIR,
    GBC_MNTB_CHORD_UM, GBC_AXON_LENGTH_UM,
    ROTATION_MSO, ROTATION_LSO, ROTATION_AVCN, ROTATION_MNTB,
    MNTB_CELL_AXIS,
    ANF_PATH_UM, MODIOLUS_POS_UM, anf_path_binned,
)


# ===========================================================================
# ANF -> cochlear-nucleus axonal conduction
# ===========================================================================
# NEST generates ANF spikes at the spiral ganglion and its point neurons have
# no spatial extent, so the nerve's conduction time to the cochlear nucleus is
# not in the network. ANF_PATH_UM ends at the cochlear nucleus.
def anf_path_length_mm(side='L'):
    """Arc length of the modelled auditory-nerve path, mm."""
    path = np.asarray(ANF_PATH_UM[side], dtype=float)
    return float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) / 1e3


def anf_mean_cv():
    """Mean conduction velocity over ANF_CV_RANGE_MS, m/s."""
    return sum(ANF_CV_RANGE_MS) / len(ANF_CV_RANGE_MS)


#: Cable-derived conduction time (path length / mean CV), for reference.
ANF_CN_CONDUCTION_DERIVED_MS = anf_path_length_mm() / anf_mean_cv()
#: Reference ANF -> cochlear-nucleus conduction time; no delay list applies it.
ANF_CN_CONDUCTION_MS = 1.538

# ANF -> GBC / SBC delay. NEST-driven pipeline: NEST's ANFs2GBCs / ANFs2SBCs.
# Chain: ANF_AVCN_DELAY_MS, the mean cable transit of the ANF fibre set.
ANF_AVCN_DELAY_MS = 1.846
GBC_DELAYS = [BRAINSTEM.SYN_DELAYS.ANFs2GBCs]
SBC_DELAYS = [BRAINSTEM.SYN_DELAYS.ANFs2SBCs]
