"""
Biophysical decoration for globular bushy cell (GBC) morphologies.

Ports the cnmodel XM13_nacncoop (mouse, Type II) channel densities onto a
NEURON morphology using the cnmodel SectionList naming convention (soma,
primarydendrite, secondarydendrite, hillock, unmyelinatedaxon, myelinatedaxon).
Works both standalone, after h.load_file('.../bushy_stick.hoc') for validation,
and inside LFPy, passed as LFPy.Cell(custom_fun=[decorate_gbc]).

Reference conductances are total nS (cnmodel data table XM13nacncoop_channels
and ..._compartments in external/cnmodel/cnmodel/data/ionchannels.py).
Following cnmodel they are converted to a somatic density (S/cm^2) using the
actual soma surface area of the loaded morphology, then scaled per compartment,
so the same function is valid for the stick stand-in and the real EM
reconstruction.

Channels (compiled in models/avcn/x86_64): klt, kht, ihvcn, leak, nacncoop.
"""

from neuron import h

# --- XM13_nacncoop reference (soma) conductances, mouse, in nS ---------------
#     source: ionchannels.py add_table_data('XM13nacncoop_channels', ...)
# klt/kht are renamed kltbc/khtbc (unique SUFFIX) so this mechanism set coexists
# with the MSO/LSO klt/kht that NEURON auto-loads from the repo-root x86_64.
# leak/ihvcn/nacncoop names are already unique.
#
# REF_NS_II: the cnmodel XM13nacncoop II totals, used only for the synthetic axon
# (node/internode, below), which was built and checked with them.
REF_NS_II = {
    'nacncoop': 3000.0,
    'khtbc':      58.0,
    'kltbc':      80.0,
    'ihvcn':      30.0,
    'leak':        2.0,
}
# Compartment-class groups for the grouped GBC dipole (see recon_core.physics.tree_dipole):
# GBCsoma = GBC_SPIKE_CLASSES, GBCaxon = GBC_TRUNK_CLASSES. An edge is assigned
# to its CHILD segment's class.
GBC_SYN_CLASSES = ('soma', 'primarydendrite', 'secondarydendrite')
#: 'calyxneck' / 'calyx': the calyx-equivalent terminal on the heminode
#: (axon_builder.append_calyx), part of the GBC's own axon.
#: 'arbor' is the SBC axon's terminal arbor class (no GBC section has it).
GBC_TRUNK_CLASSES = ('node', 'internode', 'calyxneck', 'calyx', 'arbor')
#: Everything that is not the axon trunk: soma, dendrites, hillock, AIS and the
#: myelinated stub (mostly somatodendritic return current of the AIS sink).
GBC_SPIKE_CLASSES = GBC_SYN_CLASSES + ('hillock', 'initialsegment',
                                       'myelinatedaxon', 'unmyelinatedaxon')

# Back-compatible default: unqualified REF_NS is the GBC (Type II) set.
REF_NS = REF_NS_II

# --- GBC (Type II): published densities of Spirou et al. 2023 -----------------
# Spirou et al. 2023 (eLife 12:e83393, "Conductance Scaling") fitted the whole
# compartmental cell (soma + half-active dendrites) so that a simulated somatic
# voltage clamp measures the mouse bushy-cell gKLT, 80 nS (Cao et al. 2007), and
# scaled Na, KHT and Ih by the same factor. Their published densities, S/cm^2:
# pbmanis/vcnmodel, src/vcnmodel/model_data/data_XM13A_nacncoop_normal.py, column II
# ("XM13A: reduce channel density to match input resistance with more complex cells
# from SBEM data"; normal = half-active dendrites, the model used in the paper).
# They refer to the .mod files' 22 degC reference: klt.mod and kht.mod multiply gbar
# by 2^((celsius-22)/10). With them the simulated clamp of VCN_c09 reads gKLT 85 nS
# at 34 degC (the temperature of the cnmodel XM13 table) and 99 nS at 37 degC
# (models/avcn/vclamp_gbc.py), so they need no further rescaling.
# The previous decoration (REF_NS_II divided by the soma area) treated the 33 degC
# whole-cell totals as 22 degC soma-only values: the clamp read gKLT 158 nS at 33 degC.
SOMA_DENSITY_II = {
    'nacncoop': 29.110e-3,
    'khtbc':     1.6884e-3,
    'kltbc':     2.3288e-3,
    'ihvcn':     0.8733e-3,
    'leak':      0.1385e-3,
}
# --- SBC (Type II-I): Spirou's II conversion applied to the cnmodel II-I cell ----
# No compartmental II-I densities are published: the vcnmodel table above rescaled only
# column II; its II-I column is still the point-model totals, nS (34 degC, mouse; Xie & Manis
# 2013): Na 1000, KHT 58, KLT 14, Ih 30, leak 2 (= cnmodel XM13_channels bushy-II-I). These
# equal the II totals (Na 1000, KHT 58, KLT 80, Ih 30, leak 2) except KLT. Spirou converted the
# II totals with one factor for Na, KHT, KLT and Ih (29.110 / 1000 = 2.3288 / 80 = 0.02911
# mS/cm^2 per nS) and set leak separately; the same conversion gives the II-I set below: the GBC
# densities with KLT x 14/80. Spread with SCALE_II, as the GBC.
# Was REF_NS_II_I (Na 1000, KLT 20, the I-II value, not II-I) divided by the soma area and
# spread with SCALE (AIS Na 5x): whole-cell totals at 34 degC read as 22 degC soma densities,
# the error corrected for the GBC on 2026-12-10.
SOMA_DENSITY_II_I = dict(SOMA_DENSITY_II, kltbc=SOMA_DENSITY_II['kltbc'] * 14.0 / 80.0)
SOMA_DENSITY = {'II': SOMA_DENSITY_II, 'II-I': SOMA_DENSITY_II_I}
# Relative densities of the same file (ChannelCompartments; unmyelinated axon and
# AIS are the same compartment there). Node and internode are not in it: the
# synthetic axon keeps its own SCALE (below) on the REF_NS_II soma density.
SCALE_II = {
    #             soma  hillock  initialsegment  unmyel  myel   primdend secdend
    'nacncoop': {'soma': 1.0, 'hillock': 5.0, 'initialsegment': 100.0, 'unmyelinatedaxon': 100.0,
                 'myelinatedaxon': 0.0, 'primarydendrite': 0.5, 'secondarydendrite': 0.5},
    'khtbc':    {'soma': 1.0, 'hillock': 1.0, 'initialsegment': 2.0, 'unmyelinatedaxon': 2.0,
                 'myelinatedaxon': 0.01, 'primarydendrite': 0.5, 'secondarydendrite': 0.5},
    'kltbc':    {'soma': 1.0, 'hillock': 1.0, 'initialsegment': 1.0, 'unmyelinatedaxon': 1.0,
                 'myelinatedaxon': 0.01, 'primarydendrite': 0.5, 'secondarydendrite': 0.5},
    'ihvcn':    {'soma': 1.0, 'hillock': 0.0, 'initialsegment': 0.5, 'unmyelinatedaxon': 0.5,
                 'myelinatedaxon': 0.0, 'primarydendrite': 0.5, 'secondarydendrite': 0.5},
    'leak':     {'soma': 1.0, 'hillock': 1.0, 'initialsegment': 1.0, 'unmyelinatedaxon': 1.0,
                 'myelinatedaxon': 0.25e-3, 'primarydendrite': 0.5, 'secondarydendrite': 0.5},
}

# --- Per-compartment scale factors relative to soma density --------------------
#     Used only for the node/internode classes of the synthetic axon. The soma,
#     dendrites and initial axon of the GBC and SBC use SCALE_II.
#     These soma-to-AIS values differ from the published vcnmodel table (AIS Na
#     5x and unmyelinated axon 3x instead of 100x, hillock KHT 2x instead of 1x,
#     secondary dendrites 0.25x instead of 0.5x); only the AIS change has a
#     documented reason (comment below), found with the earlier, too large GBC
#     somatic densities; they no longer decorate any of those compartments.
#
# 'node' and 'internode' are for the synthetic extended active axon (the GBC
# travelling wave, models/avcn/axon_builder.py), not from the cnmodel table:
#   node       active node of Ranvier: high Na plus fast Kv3 (khtbc), for
#              saltatory conduction.
#   internode  myelinated and passive: no active channels, a tiny leak (high
#              Rm) and the reduced capacitance CM_MYELIN (see below).
SCALE = {
    #             soma  hillock  initialsegment  unmyel  myel   primdend secdend  node internode
    # nacncoop: AIS 5x soma. With 100x the late asynchronous EPSPs of a loud
    # click re-trigger spikes for tens of ms and give a post-wave-III tail a
    # clinical ABR does not show; 5x keeps the GBC phasic against its KLT sink.
    # No measurement of the bushy-cell AIS:soma Na ratio exists.
    'nacncoop': {'soma': 1.0, 'hillock': 5.0, 'initialsegment': 5.0, 'unmyelinatedaxon': 3.0,
                 'myelinatedaxon': 0.0, 'primarydendrite': 0.50, 'secondarydendrite': 0.25,
                 'node': 10.0, 'calyxneck': 10.0, 'calyx': 10.0, 'arbor': 10.0,
                 'internode': 0.0},
    'khtbc':    {'soma': 1.0, 'hillock': 2.0, 'initialsegment': 2.0, 'unmyelinatedaxon': 2.0,
                 'myelinatedaxon': 0.01, 'primarydendrite': 0.5, 'secondarydendrite': 0.25,
                 'node': 3.0, 'calyxneck': 3.0, 'calyx': 3.0, 'arbor': 3.0,
                 'internode': 0.0},
    'kltbc':    {'soma': 1.0, 'hillock': 1.0, 'initialsegment': 1.0, 'unmyelinatedaxon': 1.0,
                 'myelinatedaxon': 0.01, 'primarydendrite': 0.5, 'secondarydendrite': 0.25,
                 'node': 0.0, 'calyxneck': 0.0, 'calyx': 0.0, 'arbor': 0.0,
                 'internode': 0.0},
    'ihvcn':    {'soma': 1.0, 'hillock': 0.0, 'initialsegment': 0.5, 'unmyelinatedaxon': 0.0,
                 'myelinatedaxon': 0.0, 'primarydendrite': 0.5, 'secondarydendrite': 0.5,
                 'node': 0.0, 'calyxneck': 0.0, 'calyx': 0.0, 'arbor': 0.0,
                 'internode': 0.0},
    'leak':     {'soma': 1.0, 'hillock': 1.0, 'initialsegment': 1.0, 'unmyelinatedaxon': 0.25,
                 'myelinatedaxon': 0.25e-3, 'primarydendrite': 0.5, 'secondarydendrite': 0.5,
                 'node': 1.0, 'calyxneck': 1.0, 'calyx': 1.0, 'arbor': 1.0,
                 'internode': 1e-3},
}

# Low-threshold K (kltbc) on the axon's terminal bare sections, relative to the
# soma's own kltbc density. Dodson et al. 2003 J Physiol 550:27 (rat calyx of
# Held, the GBC axon): Kv1.2 sits in "the transition zone between the axon and
# terminal (the last 20 um)" and suppresses aberrant extra APs. Their density is
# not given in the text: the soma's own density (x1.0) is used. Without it the
# heminode end of the synthetic axon fires by itself every ~55 ms (no input).
TERMINAL_KLT_SCALE = 1.0

# --- nodal K+ leak on the synthetic axon nodes -----------------------------------
# pas with e_pas = E_K on every 'node' section, as the SBC axon
# (build_sbc_axon): the leak-type K+ conductance that carries most mammalian
# nodal K+ (Brohawn et al. 2019 eLife 8:e50403). SOLVED (python
# models/avcn/axon_builder.py --solve-node-leak) so the median GBC axon node
# rests at KANDA_NODE_REST_MV after a NODE_LEAK_SETTLE_MS no-input settle
# (Kanda et al. 2019 Neuron 104:960: nodal rest ~ -82 mV; the calyx of Held
# terminal rests near -80 mV, Borst et al. 1995 J Physiol 489:825). Without it
# the nodes rest at -62 to -65 mV and, after a spike, the nodal KHT holds them
# 13-15 mV below rest for > 15 ms, the opposite sign of the depolarizing
# afterpotential measured at the calyx (Borst 1995; Kim et al. 2010 J Neurosci
# 30:15479), and that gradient along the axon is a slow far-field tail.
KANDA_NODE_REST_MV = -82.0
NODE_LEAK_SETTLE_MS = 250.0
NODE_K_LEAK_S_CM2 = 0.005689  # solved for the 9.5 um fibre (re-solved 2026-12-18 with the Spirou GBC soma; was 0.00598)

# --- Reversal potentials / passive (XM13_nacncoop table, RM03 kinetics) ---------
E_NA   = 50.0     # mV
E_K    = -84.0    # mV
E_H    = -43.0    # mV  (ihvcn.eh)
E_LEAK = -65.0    # mV  (leak.erev)
RA     = 150.0    # ohm*cm   somatodendritic (cnmodel bushy cell)
CM     = 0.9      # uF/cm^2  (cnmodel membrane cap for mouse bushy)

# --- axial resistivity of the myelinated axon --------------------------------
# 70 ohm*cm (large myelinated axons), on the node/internode classes only; applied
# to the soma and dendrites it raises the load at the initiation site and the AP
# does not enter the axon.
RA_AXON = 70.0    # ohm*cm

# --- myelin capacitance, from the lamella count ------------------------------
# Myelin thickness (D - gD)/2 at the CNS compact-myelin period of 15.6 nm gives
# n lamellae, two membranes each, in series:
#     D = 9.5 µm (core 6.175), g = 0.65 -> 106.6 lamellae -> CM_MYELIN = 0.9 / 213.1 = 0.00422 µF/cm²
MYELIN_LAMELLA_PERIOD_UM = 0.0156


def myelin_cm(outer_diam_um, g_ratio, cm=CM, period_um=MYELIN_LAMELLA_PERIOD_UM):
    """Internode capacitance uF/cm^2 from the fibre's own myelin thickness."""
    n_lamellae = (outer_diam_um * (1.0 - g_ratio) / 2.0) / period_um
    return cm / (2.0 * n_lamellae)


import axon_builder as _ab                                     # noqa: E402
CM_MYELIN = myelin_cm(_ab.FIBER_OUTER_DIAM, _ab.G_RATIO)

# Map every known hoc SectionList name to a cnmodel compartment class.
# Covers both the cnmodel stick (names equal classes) and the Dryad EM
# reconstructions (syGlass SectionList names such as Proximal_Dendrite).
COMPARTMENT_OF = {
    # cnmodel stick (identity)
    'soma': 'soma', 'hillock': 'hillock', 'unmyelinatedaxon': 'unmyelinatedaxon',
    'myelinatedaxon': 'myelinatedaxon', 'primarydendrite': 'primarydendrite',
    'secondarydendrite': 'secondarydendrite',
    # Dryad EM (syGlass) SectionLists
    'Axon_Hillock': 'hillock',
    'Axon_Initial_Segment': 'initialsegment',
    'Myelinated_Axon': 'myelinatedaxon',
    'Proximal_Dendrite': 'primarydendrite',
    'Dendritic_Hub': 'primarydendrite',
    'Distal_Dendrite': 'secondarydendrite',
    'Dendritic_Swelling': 'secondarydendrite',
    # Synthetic extended active axon (axon_builder.py)
    'Node_of_Ranvier': 'node',
    'Internode': 'internode',
    # Calyx-equivalent terminal on the heminode (axon_builder.append_calyx)
    'Calyx_Neck': 'calyxneck',
    'Calyx': 'calyx',
    # SBC axon terminal arbors (build_sbc_axon)
    'Terminal_Arbor': 'arbor',
}

# Fractional weights for realistic endbulb placement: 70% soma (large endbulbs
# engulf the cell body), 20% proximal dendrite and hubs, 10% hillock and AIS
# (at least one endbulb extends onto the initial segment).
ENDBULB_COMPARTMENT_WEIGHTS = {
    'soma':            0.70,
    'primarydendrite': 0.20,
    'hillock':         0.05,
    'initialsegment':  0.05,
}


def weighted_endbulb_idx(cell, n, weights=None, rng=None):
    """Return n segment indices for endbulb placement, weighted by compartment.

    weights : dict or None
        Compartment class to fraction. None uses the GBC default
        (ENDBULB_COMPARTMENT_WEIGHTS, 70/20/5/5). The SBC passes
        P.SBC_ENDBULB_WEIGHTS = {'soma': 1.0} (axosomatic endbulbs).
    rng : numpy Generator or None
        The populations pass the cell's own generator
        (ReconstructionPopulation.cell_rng); None draws from the global NumPy
        generator.
    """
    import numpy as np
    if rng is None:
        rng = np.random
    weights = dict(weights if weights is not None else ENDBULB_COMPARTMENT_WEIGHTS)
    segs = {cls: seg_idx_for_classes(cell, (cls,)) for cls in weights}
    # missing compartments: redistribute the fraction to soma
    for cls in list(weights):
        if len(segs.get(cls, [])) == 0 and cls != 'soma':
            weights['soma'] += weights.pop(cls)
    # integer counts, fix any rounding residual on soma
    counts = {cls: int(round(n * w)) for cls, w in weights.items() if len(segs.get(cls, []))}
    counts['soma'] = counts.get('soma', 0) + (n - sum(counts.values()))
    # sample per compartment class, then shuffle
    parts = [rng.choice(segs[cls], size=cnt, replace=True).astype('int32')
             for cls, cnt in counts.items() if cnt > 0]
    idx = np.concatenate(parts) if parts else np.arange(n, dtype='int32')
    rng.shuffle(idx)
    return idx


def _section_area_um2(sec):
    return sum(seg.area() for seg in sec)


def _classify_sections():
    """Map each Section to its cnmodel compartment class via the hoc SectionLists.

    Returns {sec_hoc_name: compartment_class}. Sections not in any list default
    to 'soma', which is safe since it gets full density.
    """
    cls = {}
    for name, comp in COMPARTMENT_OF.items():
        sl = getattr(h, name, None)
        # A hoc name may be a Section rather than a SectionList (the MSO cell's
        # `soma` section shadows the 'soma' list name): skip anything else.
        if sl is None or not sl.hname().startswith('SectionList'):
            continue
        for sec in sl:
            cls[sec.name()] = comp
    return cls


def seg_idx_for_classes(cell, classes):
    """LFPy segment indices whose section is in one of the compartment classes."""
    import numpy as np
    compartment_of = _classify_sections()
    idx = []
    for sec in h.allsec():
        if compartment_of.get(sec.name(), 'soma') in classes:
            seg = cell.get_idx(section=sec.name())
            if len(seg):
                idx.append(seg)
    return (np.concatenate(idx).astype('int32') if idx
            else np.array([], dtype='int32'))


# Axon compartment classes in priority order. 'internode' first: when a
# synthetic extended axon is present (axon_builder) that mm-scale tract is the
# physically meaningful long axis and gives a far more robust direction than the
# ~18 um EM stub. Otherwise the myelinated axon, then AIS, then hillock, for
# cells lacking a myelinated segment such as VCN_c02 or the truncated SBC.
_AXON_CLASS_PRIORITY = ('internode', 'myelinatedaxon', 'initialsegment', 'hillock')


def native_axon_direction(cell):
    """Unit vector from soma centroid to axon centroid, in LFPy coordinates.

    Uses the highest-priority axon compartment class present. Returns None if
    the morphology has no axon compartment at all.
    """
    import numpy as np
    soma_idx = seg_idx_for_classes(cell, ('soma',))
    if len(soma_idx) == 0:
        soma_idx = cell.get_idx('soma')
    soma_c = np.array([cell.x[soma_idx].mean(), cell.y[soma_idx].mean(),
                       cell.z[soma_idx].mean()])
    for cls in _AXON_CLASS_PRIORITY:
        ax_idx = seg_idx_for_classes(cell, (cls,))
        if len(ax_idx):
            ax_c = np.array([cell.x[ax_idx].mean(), cell.y[ax_idx].mean(),
                             cell.z[ax_idx].mean()])
            v = ax_c - soma_c
            n = np.linalg.norm(v)
            if n > 0:
                return v / n
    return None


def lfpy_align_angles(v_native, v_target):
    """LFPy set_rotation angles {'x','y','z'} rotating v_native onto v_target.

    LFPy set_rotation(order='xyz') transforms row-vector coords as pos.Rx.Ry.Rz
    with each elementary angle negated (LFPy/cell.py). So for column vectors the
    applied matrix is M = (Rx.Ry.Rz)^T and we need M.v_native = v_target. M is
    built with Rodrigues (aligning v_native to v_target), then (Rx.Ry.Rz) = M^T
    is decomposed with scipy 'XYZ' intrinsic Euler and negated to give LFPy's
    (x, y, z).
    """
    import numpy as np
    from scipy.spatial.transform import Rotation
    a = np.asarray(v_native, float); a /= np.linalg.norm(a)
    b = np.asarray(v_target, float); b /= np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:            # parallel or anti-parallel
        if c > 0:
            M = np.eye(3)
        else:                                 # 180 deg: rotate about any perpendicular axis
            perp = np.array([1., 0., 0.]) if abs(a[0]) < 0.9 else np.array([0., 1., 0.])
            axis = np.cross(a, perp); axis /= np.linalg.norm(axis)
            M = Rotation.from_rotvec(np.pi * axis).as_matrix()
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        M = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
    # M applies to column vectors: M.a = b. LFPy applies (Rx.Ry.Rz) = M^T.
    ax, ay, az = Rotation.from_matrix(M.T).as_euler('XYZ')
    return {'x': -ax, 'y': -ay, 'z': -az}


def decorate_gbc(cell=None, set_nseg=True, verbose=False, cell_type='II'):
    """Insert cnmodel bushy-cell channels with XM13_nacncoop densities.

    Parameters
    ----------
    cell : LFPy.Cell or None
        Unused placeholder so this can be passed as an LFPy custom_fun, which
        LFPy calls with the cell instance. Decoration acts on all NEURON
        sections currently instantiated.
    set_nseg : bool
        If True, set an odd nseg per section via the d_lambda rule (100 Hz).
    cell_type : 'II' or 'II-I'
        'II': GBC, the published densities of Spirou et al. 2023 (SOMA_DENSITY_II).
        'II-I': SBC, the same conversion applied to the cnmodel II-I cell
        (SOMA_DENSITY_II_I). Both spread with SCALE_II on the soma, dendrites and
        initial axon; the synthetic axon (node/internode) uses SCALE.
    """
    compartment_of = _classify_sections()

    # 1) somatic densities (S/cm^2)
    soma_area = sum(_section_area_um2(sec)
                    for sec in getattr(h, 'soma', []))
    if soma_area <= 0:
        raise RuntimeError('decorate_gbc: soma SectionList empty or zero area')
    # nS / um^2  ->  S/cm^2  is  * 0.1
    # The synthetic axon (node/internode) keeps the REF_NS_II-based densities it
    # was built and checked with (30 m/s conduction).
    trunk_density = {mech: REF_NS_II[mech] * 0.1 / soma_area for mech in REF_NS_II}
    soma_density = dict(SOMA_DENSITY[cell_type])

    # 2) decorate every section
    for sec in h.allsec():
        comp = compartment_of.get(sec.name(), 'soma')

        sec.Ra = RA_AXON if comp in GBC_TRUNK_CLASSES else RA
        sec.cm = CM_MYELIN if comp == 'internode' else CM
        if set_nseg:
            sec.nseg = int((sec.L / (0.1 * h.lambda_f(100, sec=sec)) + 0.9) / 2) * 2 + 1

        for mech in ('leak', 'kltbc', 'khtbc', 'ihvcn', 'nacncoop'):
            if comp in GBC_TRUNK_CLASSES:
                gbar = trunk_density[mech] * SCALE[mech][comp]
            else:
                gbar = soma_density[mech] * SCALE_II[mech][comp]
            if gbar <= 0.0:
                continue
            sec.insert(mech)
            for seg in sec:
                setattr(seg, 'gbar_%s' % mech, gbar)

        # reversals (only meaningful where the ion is used)
        for seg in sec:
            if h.ismembrane('na_ion', sec=sec):
                seg.ena = E_NA
            if h.ismembrane('k_ion', sec=sec):
                seg.ek = E_K
            if hasattr(seg, 'eh_ihvcn'):
                seg.eh_ihvcn = E_H
            if hasattr(seg, 'erev_leak'):
                seg.erev_leak = E_LEAK

    # 3) Kv1 in the axon -> terminal transition zone (TERMINAL_KLT_SCALE)
    for sec in terminal_bare_sections(compartment_of):
        if not h.ismembrane('kltbc', sec=sec):
            sec.insert('kltbc')
        for seg in sec:
            seg.gbar_kltbc = soma_density['kltbc'] * TERMINAL_KLT_SCALE
            seg.ek = E_K

    # 4) nodal K+ leak (NODE_K_LEAK_S_CM2)
    for sec in h.allsec():
        if (compartment_of.get(sec.name(), 'soma') in ('node', 'calyxneck', 'calyx', 'arbor')
                and NODE_K_LEAK_S_CM2 > 0):
            sec.insert('pas')
            for seg in sec:
                seg.g_pas, seg.e_pas = NODE_K_LEAK_S_CM2, E_K

    if verbose:
        n_sec = len(list(h.allsec()))
        tot_area = sum(_section_area_um2(s) for s in h.allsec())
        print(f'[decorate_gbc] sections={n_sec}  soma_area={soma_area:.1f} um^2  '
              f'total_area={tot_area:.1f} um^2')
        print('[decorate_gbc] soma densities (S/cm^2): ' +
              ', '.join(f'{m}={soma_density[m]:.3e}' for m in soma_density))
    return soma_density


def terminal_bare_sections(compartment_of):
    """The axon -> terminal transition zone that carries Kv1 (Dodson et al.
    2003: "the last 20 um"): every calyx neck plus the heminode it hangs from.
    Empty for a cell without a calyx (the SBC)."""
    out = []
    for sec in h.allsec():
        if compartment_of.get(sec.name(), 'soma') == 'calyxneck':
            parent = sec.parentseg()
            if parent is not None and compartment_of.get(parent.sec.name(), 'soma') == 'node':
                out.append(parent.sec)
            out.append(sec)
    return out


def segment_compartment_classes(cell):
    """(n_seg,) compartment-class label per LFPy segment.

    The vectorised sibling of seg_idx_for_classes, for recon_core.physics.tree_dipole.
    Segment order is `cell.allseclist`, matching cell.imem / cell.x / y / z.
    """
    import numpy as np
    compartment_of = _classify_sections()
    out = []
    for sec in cell.allseclist:
        out.extend([compartment_of.get(sec.name(), 'soma')] * sec.nseg)
    return np.array(out, dtype=object)
