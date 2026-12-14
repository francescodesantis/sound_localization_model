"""Append a synthetic myelinated node/internode axon to a loaded bushy cell.

The EM globular bushy cell carries only ~18 µm of myelinated axon, too short
to propagate an action potential. The axon is extended to the contralateral
MNTB with a node/internode cable, appended to the SectionLists Node_of_Ranvier
and Internode, which gbc_biophysics maps to the 'node' and 'internode'
classes. Geometry and topology only; biophysics in gbc_biophysics.

    python models/avcn/axon_builder.py      # bake VCN_c09_extended_axon.hoc
"""

import os
from collections import defaultdict

import numpy as np
from neuron import h

# --- calibre of the crossing GBC axon ----------------------------------------
# Fibre (axon + myelin) 9.5 µm: the mode of the cat GBC fibres in the trapezoid
# body -- Spangler, Warr & Henkel 1985, "The projections of principal cells of
# the medial nucleus of the trapezoid body in the cat", J Comp Neurol, Fig. 11
# (light microscopy, fixed tissue, myelin included; MNTB fibres 5.5 µm in the
# same cats). Within the cat GBC range 8-15 µm (Brownell 1975; Spangler 1985)
# and 8-12 µm (van Noort 1969), as quoted by Joris & Yin 1998. Core = G_RATIO x
# 9.5 = 6.175 µm; measured CV ~29 m/s. The tract internode (250 µm) gives
# L/d = 40 on this core (gerbil GBC ~60-73, Ford 2015 / Nabel 2024; no cat
# internode data found).
# NEURON `diam` is the conducting core, G_RATIO x outer; myelin enters through
# the internode capacitance (gbc_biophysics.CM_MYELIN).
SPANGLER_1985_GBC_FIBRE_UM = 9.5
G_RATIO           = 0.65     #     inner/outer, within the 0.60-0.76 measured
                             #     for large auditory-brainstem CNS fibre
FIBER_OUTER_DIAM  = SPANGLER_1985_GBC_FIBRE_UM          # µm  axon + myelin
FIBER_DIAM    = G_RATIO * FIBER_OUTER_DIAM        # µm  conducting core (NEURON diam)
NODE_LEN      = 1.0                               # µm

# --- internodes ---------------------------------------------------------------
# GBC trapezoid-body axons have L/d ~ 60 (sheath lengths stay fixed while the
# axon thickens after hearing onset); measured internodes 200-250 µm.
INTERNODE_LEN_TRACT    = 250.0   # µm  steady state, far from the terminal
INTERNODE_LEN_TERMINAL = 100.0   # µm  final internodes before the heminode

# --- nodes ---------------------------------------------------------------------
# ~1.9 µm in the tract, widening toward the terminal; the larger nodal area
# keeps the safety factor against the calyx's capacitive load (the terminal
# itself is not modelled).
NODE_DIAM_TRACT    = 1.9     # µm
NODE_DIAM_TERMINAL = 3.0     # µm  at the heminode

# --- distal taper --------------------------------------------------------------
# Internodes shorten and nodes widen together over the last 1.2 mm.
TAPER_LEN = 1200.0   # µm  graded, not stepped

# --- length --------------------------------------------------------------------
# head_geometry.GBC_AXON_LENGTH_UM: atlas chord to the contralateral MNTB.
def _default_axon_length():
    import os as _os, sys as _sys
    _root = _os.path.dirname(_os.path.dirname(_os.path.dirname(
        _os.path.abspath(__file__))))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    from recon_core.config.head_geometry import GBC_AXON_LENGTH_UM
    return float(GBC_AXON_LENGTH_UM)


AXON_LENGTH = _default_axon_length()   # µm  toward the contralateral MNTB

# The trunk ends at the heminode. The post-heminode neck and the calyx
# terminal are not modelled (no axon terminal is).


def internode_len_at(dist_from_start, total_length, taper_len=TAPER_LEN):
    """Internode length µm at `dist_from_start`, graded across the taper."""
    f = (dist_from_start - (total_length - taper_len)) / taper_len
    f = min(1.0, max(0.0, f))
    return INTERNODE_LEN_TRACT + f * (INTERNODE_LEN_TERMINAL - INTERNODE_LEN_TRACT)


def node_diam_at(dist_from_start, total_length, taper_len=TAPER_LEN):
    """Node diameter µm at `dist_from_start`, graded across the taper."""
    f = (dist_from_start - (total_length - taper_len)) / taper_len
    f = min(1.0, max(0.0, f))
    return NODE_DIAM_TRACT + f * (NODE_DIAM_TERMINAL - NODE_DIAM_TRACT)


SL_NODE  = 'Node_of_Ranvier'
SL_INTER = 'Internode'
SL_CALYX_NECK = 'Calyx_Neck'
SL_CALYX = 'Calyx'

# --- calyx-equivalent terminal on the heminode ----------------------------------
# The geometry of the former MNTB calyx cell, attached to the
# GBC's own heminode: an unmyelinated neck, then 6 digits around the
# postsynaptic soma position. UNSOURCED: the total area (~1400 um2, chosen in
# the old model from an unsourced "human 1000-1800 um2"), the neck size and the
# digit layout. Supporting, not sizing: Beckius et al. 1999 (cat calyceal field
# 30-40 um across, many bouton-like swellings); Kulesza 2014 (human finger-like
# endings and large boutons around MNTB somata). Channels: the GBC node set
# (gbc_biophysics SCALE 'calyxneck' / 'calyx').
CALYX_NECK_LEN = 15.0       # um
CALYX_NECK_DIAM = 4.0       # um
CALYX_DIGIT_LEN = 20.0      # um, each digit, along the cup's transverse axis
CALYX_DIGIT_DIAM = 3.71     # um
CALYX_RADIUS = 11.0         # um, digits around the neck end (the soma centre)
#: digit angles (deg) from the incoming-axon side, 240 deg of the perimeter
CALYX_DIGIT_ANGLES_DEG = (240.0, 288.0, 336.0, 24.0, 72.0, 120.0)


def _ensure_sectionlists():
    for nm in (SL_NODE, SL_INTER, SL_CALYX_NECK, SL_CALYX):
        existing = getattr(h, nm, None)
        if existing is None:
            h('objref %s' % nm)
            h('%s = new SectionList()' % nm)


def _append(sl_name, sec):
    """Append a Python-created Section to the named hoc SectionList."""
    sec.push()
    getattr(h, sl_name).append()
    h.pop_section()


def _distal_axon_end(direction=None):
    """Return (terminal_section, end_point_xyz, unit_direction) of the axon.

    Prefers the myelinated axon, falling back to the AIS then the hillock. The
    terminal is the axon-list section with no child; the direction comes from
    its last two 3-D points unless overridden.
    """
    axon_secs = []
    for slname in ('Myelinated_Axon', 'Axon_Initial_Segment', 'Axon_Hillock'):
        sl = getattr(h, slname, None)
        if sl is not None:
            axon_secs = list(sl)
            if axon_secs:
                break
    if not axon_secs:
        raise RuntimeError('no axon (Myelinated_Axon/AIS/hillock) to extend')

    parents = set()
    for s in h.allsec():
        ps = s.parentseg()
        if ps is not None:
            parents.add(ps.sec.name())
    tips = [s for s in axon_secs if s.name() not in parents]
    term = tips[-1] if tips else axon_secs[-1]

    n = int(h.n3d(sec=term))
    p_last = np.array([h.x3d(n - 1, sec=term), h.y3d(n - 1, sec=term),
                       h.z3d(n - 1, sec=term)])
    if direction is not None:
        d = np.asarray(direction, float)
    else:
        p_prev = np.array([h.x3d(n - 2, sec=term), h.y3d(n - 2, sec=term),
                           h.z3d(n - 2, sec=term)])
        d = p_last - p_prev
    d = d / np.linalg.norm(d)
    return term, p_last, d


def build_extended_axon(length=AXON_LENGTH, node_len=NODE_LEN,
                        fiber_diam=FIBER_DIAM, taper_len=TAPER_LEN,
                        direction=None, verbose=False):
    """Append a graded node/internode cable, ending at the heminode.

    Returns (nodes, internodes), the created Sections in order. The cable
    begins at the existing axon's distal tip and runs STRAIGHT along `direction`
    (the atlas chord to the contralateral MNTB, supplied by the caller), or
    along the existing axon's exit direction if none is given.

    Internode length and node diameter are constant over the first
    length - taper_len, then graded to the terminal values across the taper
    (see internode_len_at / node_diam_at). The last section created is a node:
    the HEMINODE, where saltatory conduction ends. Nothing distal to it is built
    here: the calyx-equivalent terminal is appended by append_calyx.

    Geometry only; call gbc_biophysics.decorate_gbc afterwards to make the nodes
    active.
    """
    _ensure_sectionlists()
    term, pos, d = _distal_axon_end(direction)

    nodes, internodes = [], []
    prev, prev_loc = term, 1.0
    pos = pos.astype(float).copy()
    dist, i = 0.0, 0

    while True:
        inter_len = internode_len_at(dist, length, taper_len)
        # stop before overrunning: the heminode has to fit too
        if dist + inter_len + node_len > length:
            break

        inter = h.Section(name='internode_%d' % i)
        p0 = pos.copy()
        p1 = pos + d * inter_len
        h.pt3dadd(p0[0], p0[1], p0[2], fiber_diam, sec=inter)
        h.pt3dadd(p1[0], p1[1], p1[2], fiber_diam, sec=inter)
        inter.connect(prev(prev_loc), 0)
        _append(SL_INTER, inter)
        internodes.append(inter)
        pos, dist = p1, dist + inter_len
        prev, prev_loc = inter, 1.0

        nd = node_diam_at(dist, length, taper_len)
        node = h.Section(name='node_%d' % i)
        p1n = pos + d * node_len
        h.pt3dadd(pos[0], pos[1], pos[2], nd, sec=node)
        h.pt3dadd(p1n[0], p1n[1], p1n[2], nd, sec=node)
        node.connect(prev(1.0), 0)
        _append(SL_NODE, node)
        nodes.append(node)
        pos, dist = p1n, dist + node_len
        prev, prev_loc = node, 1.0
        i += 1

    # The heminode: the terminal node, widened, where the trunk stops.
    hemi = h.Section(name='heminode')
    p1n = pos + d * node_len
    h.pt3dadd(pos[0], pos[1], pos[2], NODE_DIAM_TERMINAL, sec=hemi)
    h.pt3dadd(p1n[0], p1n[1], p1n[2], NODE_DIAM_TERMINAL, sec=hemi)
    hemi.connect(prev(1.0), 0)
    _append(SL_NODE, hemi)
    nodes.append(hemi)
    dist += node_len

    if verbose:
        print(f'[axon_builder] appended {len(internodes)} internodes + '
              f'{len(nodes)} nodes (last = heminode) = {dist:.0f} \u00b5m of a '
              f'requested {length:.0f} \u00b5m from {term.name()} '
              f'along {np.round(d, 3)}')
        print(f'[axon_builder]   internode {internodes[0].L:.0f} -> '
              f'{internodes[-1].L:.0f} \u00b5m, node diam '
              f'{nodes[0].diam:.2f} -> {nodes[-1].diam:.2f} \u00b5m')
    return nodes, internodes


def append_calyx(heminode):
    """Append the calyx-equivalent terminal to `heminode`: a neck continuing
    the axon direction d, ending at the postsynaptic soma centre C, and
    CALYX_DIGIT_ANGLES_DEG digits on a CALYX_RADIUS circle around C in the
    plane (-d, e1), each CALYX_DIGIT_LEN long along e2 (as the removed calyx
    model, whose neck arrived along -x and whose digits ran along z).
    Returns [neck, digit_0, ...]."""
    _ensure_sectionlists()
    n = int(h.n3d(sec=heminode))
    p0 = np.array([h.x3d(0, sec=heminode), h.y3d(0, sec=heminode), h.z3d(0, sec=heminode)])
    p1 = np.array([h.x3d(n - 1, sec=heminode), h.y3d(n - 1, sec=heminode), h.z3d(n - 1, sec=heminode)])
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    ref = np.array([0., 0., 1.]) if abs(d[2]) < 0.9 else np.array([1., 0., 0.])
    e1 = np.cross(d, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    neck = h.Section(name='calyx_neck')
    c = p1 + d * CALYX_NECK_LEN
    h.pt3dadd(*p1, CALYX_NECK_DIAM, sec=neck)
    h.pt3dadd(*c, CALYX_NECK_DIAM, sec=neck)
    neck.connect(heminode(1.0), 0)
    _append(SL_CALYX_NECK, neck)
    out = [neck]
    for k, ang in enumerate(CALYX_DIGIT_ANGLES_DEG):
        th = np.radians(ang)
        m = c + CALYX_RADIUS * (np.cos(th) * (-d) + np.sin(th) * e1)
        dg = h.Section(name=f'calyx_digit_{k}')
        h.pt3dadd(*(m - 0.5 * CALYX_DIGIT_LEN * e2), CALYX_DIGIT_DIAM, sec=dg)
        h.pt3dadd(*(m + 0.5 * CALYX_DIGIT_LEN * e2), CALYX_DIGIT_DIAM, sec=dg)
        dg.connect(neck(1.0), 0)
        _append(SL_CALYX, dg)
        out.append(dg)
    return out


# ---------------------------------------------------------------------------
# Bake the current NEURON cell (original morphology + extended axon) to .hoc
# ---------------------------------------------------------------------------
# LFPy.Cell(morphology=file) rebuilds the cell from the file and only tracks
# the sections it finds there, so sections added programmatically afterwards
# are invisible to its imem and dipole bookkeeping. For the population pipeline
# the extended axon therefore has to live in the morphology file itself. This
# dumps the live cell to a self-contained syGlass-style hoc, the same
# convention as morphology/dryad/*.hoc and SBC_S113.hoc, which LFPy loads.
CLASS_TO_SECTIONLIST = {
    'soma':              'soma',
    'hillock':           'Axon_Hillock',
    'initialsegment':    'Axon_Initial_Segment',
    'myelinatedaxon':    'Myelinated_Axon',
    'unmyelinatedaxon':  'unmyelinatedaxon',
    'primarydendrite':   'Proximal_Dendrite',
    'secondarydendrite': 'Distal_Dendrite',
    'node':              SL_NODE,
    'internode':         SL_INTER,
    'calyxneck':         SL_CALYX_NECK,
    'calyx':             SL_CALYX,
}


def write_cell_hoc(out_path, source_note=''):
    """Dump every currently instantiated section to a self-contained hoc file.

    Section identity is preserved by re-emitting each section into the
    SectionList its compartment class maps to (gbc_biophysics.COMPARTMENT_OF),
    so the written file decorates identically to the live cell.
    Geometry only (pt3dadd), no mechanisms.
    """
    import gbc_biophysics as gb
    comp = gb._classify_sections()
    secs = list(h.allsec())

    parent_of, children = {}, defaultdict(list)
    for s in secs:
        ps = s.parentseg()
        if ps is not None:
            parent_of[s.name()] = (ps.sec.name(), float(ps.x))
            children[ps.sec.name()].append(s)

    # topological order: roots first, then breadth-first
    order, queue = [], [s for s in secs if s.name() not in parent_of]
    while queue:
        cur = queue.pop(0)
        order.append(cur)
        queue.extend(children[cur.name()])
    idx_of = {s.name(): i for i, s in enumerate(order)}

    used = sorted({CLASS_TO_SECTIONLIST[comp.get(s.name(), 'soma')] for s in order})
    L = ['//', '//  Generated by models/avcn/axon_builder.write_cell_hoc',
         f'//    {source_note}',
         '//    Original morphology + synthetic node/internode active axon.',
         '//    Geometry only; biophysics via gbc_biophysics.decorate_gbc', '//', '']
    for sl in used:
        L.append(f'objref {sl}')
        L.append(f'{sl} = new SectionList()')
    L.append(f'create sections[{len(order)}]')
    L.append('')

    for i, sec in enumerate(order):
        sl = CLASS_TO_SECTIONLIST[comp.get(sec.name(), 'soma')]
        L.append(f'access sections[{i}]')
        L.append(f'{sl}.append()')
        if sec.name() in parent_of:
            pname, ploc = parent_of[sec.name()]
            loc = '0' if ploc == 0.0 else '1' if ploc == 1.0 else f'{ploc:g}'
            L.append(f'connect sections[{i}](0), sections[{idx_of[pname]}]({loc})')
        L.append(f'sections[{i}] {{')
        for k in range(int(h.n3d(sec=sec))):
            L.append('    pt3dadd(%.6f, %.6f, %.6f, %.6f)' % (
                h.x3d(k, sec=sec), h.y3d(k, sec=sec),
                h.z3d(k, sec=sec), h.diam3d(k, sec=sec)))
        L.append('}')
        L.append('')
    L.append('access sections[0]')
    L.append('')

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        f.write('\n'.join(L))
    return len(order)


def make_extended_morphology(src_hoc, out_hoc, **kwargs):
    """Load a bushy morphology, append the active axon, bake it to out_hoc."""
    h.load_file('stdlib.hoc')
    h.load_file('import3d.hoc')
    h.load_file(src_hoc)
    nodes, inters = build_extended_axon(verbose=True, **kwargs)
    calyx = append_calyx(nodes[-1])
    area = sum(s(0.5).area() * s.nseg for s in calyx[1:])
    print(f'[axon_builder] calyx: neck + {len(calyx) - 1} digits, digit area {area:.0f} um2')
    n = write_cell_hoc(out_hoc, source_note=f'source = {os.path.basename(src_hoc)}')
    print(f'Wrote {n} sections ({len(nodes)} nodes + {len(inters)} internodes) '
          f'-> {out_hoc}')
    return n


def solve_node_k_leak(hoc, lo=1e-5, hi=0.05):
    """gbc_biophysics.NODE_K_LEAK_S_CM2 (S/cm2) giving the median node rest
    gbc_biophysics.KANDA_NODE_REST_MV after a NODE_LEAK_SETTLE_MS no-input settle
    of the decorated GBC (LFPy, lambda_f 100, params.DT, 37 degC, GBC_V_INIT):
    bisection in log g, rounded to 1e-6. A settle with any node crossing -10 mV
    counts as too depolarised."""
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE_)))
    os.environ.setdefault('RECON_SBC_AXON_BUILDING', '1')
    import neuron
    try:
        neuron.load_mechanisms(HERE_)
    except RuntimeError as exc:
        if 'already' not in str(exc):
            raise
    import LFPy
    import gbc_biophysics as gb
    from recon_core.config import params as P

    def rest(g):
        gb.NODE_K_LEAK_S_CM2 = g
        cell = LFPy.Cell(morphology=hoc, passive=False, v_init=P.GBC_V_INIT, dt=P.DT,
                         tstart=0., tstop=gb.NODE_LEAK_SETTLE_MS, nsegs_method='lambda_f',
                         lambda_f=100, delete_sections=True,
                         custom_fun=[lambda c: gb.decorate_gbc(c, set_nseg=False,
                                                               ref_ns=gb.REF_NS_II)],
                         custom_fun_args=[{}])
        h.celsius = P.BODY_TEMPERATURE_C
        cls = gb._classify_sections()
        nodes = [s for s in h.allsec() if cls.get(s.name(), 'soma') == 'node']
        vs = [h.Vector().record(s(0.5)._ref_v) for s in nodes]
        cell.simulate()
        V = np.array([np.array(v) for v in vs])
        spont = int(sum(np.any((x[:-1] < -10) & (x[1:] >= -10)) for x in V))
        med = float(np.median(V[:, -1]))
        del cell
        return (None if spont else med - gb.KANDA_NODE_REST_MV), med, spont

    a, b = np.log(lo), np.log(hi)
    for _ in range(40):
        m = 0.5 * (a + b)
        e, med, spont = rest(np.exp(m))
        print(f'  node K leak {np.exp(m):.6g} S/cm2 -> median node rest {med:.3f} mV, '
              f'spontaneous nodes {spont}')
        if e is None or e > 0:
            a = m
        else:
            b = m
        if np.exp(b) - np.exp(a) < 1e-7:
            break
    return round(float(np.exp(0.5 * (a + b))), 6)


HERE_ = os.path.dirname(os.path.abspath(__file__))

if __name__ == '__main__':
    import argparse
    import sys
    if '--solve-node-leak' in sys.argv:
        g = solve_node_k_leak(os.path.join(HERE_, 'morphology', 'extended',
                                           'VCN_c09_extended_axon.hoc'))
        print(f'solved gbc_biophysics.NODE_K_LEAK_S_CM2 = {g}')
        sys.exit(0)
    ap = argparse.ArgumentParser(description='Bake an extended active axon into a hoc')
    HERE = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument('--src', default=os.path.join(
        HERE, 'morphology', 'dryad', 'VCN_c09_Full_MeshInflate.hoc'))
    ap.add_argument('--out', default=os.path.join(
        HERE, 'morphology', 'extended', 'VCN_c09_extended_axon.hoc'))
    ap.add_argument('--length', type=float, default=AXON_LENGTH,
                    help='total axon length in um (default: the atlas chord to '
                         'the contralateral MNTB)')
    ap.add_argument('--outer-diam', type=float, default=FIBER_OUTER_DIAM,
                    dest='outer_diam',
                    help='quoted fibre diameter (axon + myelin) in um; the '
                         'conducting core is G_RATIO x this. Internode length '
                         'is NOT derived from it -- see INTERNODE_LEN_TRACT.')
    ap.add_argument('--taper-len', type=float, default=TAPER_LEN,
                    dest='taper_len',
                    help='length of the distal taper in um')
    a = ap.parse_args()
    make_extended_morphology(
        a.src, a.out, length=a.length, taper_len=a.taper_len,
        fiber_diam=G_RATIO * a.outer_diam)
