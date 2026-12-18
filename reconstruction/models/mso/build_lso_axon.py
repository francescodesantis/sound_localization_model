"""
Generate the LSO principal-cell morphologies: per side and route, the CUT
cell the pipelines load (lso_model_active_{right,left}.hoc uncrossed,
lso_crossed_{right,left}.hoc crossed) and the FULL cell of the axon template
(lso_full_{uncrossed,crossed}_{right,left}.hoc). Soma + two 400 um dendrites
+ a short myelinated proximal axon that leaves the nucleus (and, uncrossed,
bends toward the lateral lemniscus), continued by the lemniscal axon of
models/mso/lemniscal_axon.py (see Routes below).

All biophysics are inline so LFPy.Cell(morphology=file) loads a self-contained
cell and the CurrentDipoleMoment tracks every section. Every pipeline (LFP, ABR,
NEURON_chain) reads the four CUT hocs (route x side) through
main_reconstruct_lso.ROUTE_HOC; the FULL hocs feed only the axon template.

Model axes, right cell (recon_core.config.head_geometry.ROTATION_LSO maps them onto
the measured brainstem axes):  +x dorsal, +y rostral (the neuraxis), +z medial.

Axon: the AIS (20-30 um, Na ~1 S/cm2) leaves the medial soma margin and the
axon runs MEDIALLY + DORSALLY through the marginal fibre tract for 150-300 um,
with short first internodes (50-100 um); it then loops ROSTRALLY + DORSALLY to
join the lateral lemniscus. Modelled:

    AIS 25 um            along (dorsal + medial)/sqrt2
    3 x (75 um internode + 1 um node)                -- the exit, ~253 um
    -- bend at the last exit node --
    N_POST x (150 um internode + 1 um node)          along (dorsal + rostral)/sqrt2

N_POST = 1. In the pipelines' hocs the lemniscal taper starts at the last
post-bend node. build() writes this proximal cell alone, ending sealed there.

Fibre: 1.5 um core. The myelin is DERIVED from each segment's own geometry as
for the GBC (gbc_biophysics.myelin_cm): the lamella count divides both the
capacitance and the leak of the bare membrane. The exit internodes next to the
AIS carry thinner myelin, g 0.79 (1.90 um outer), the lemniscal one g 0.65
(2.31 um outer). Ra 70 ohm.cm on the myelinated axon only (applied globally it
changes the initiation-site load).

Nodes: Na 2.0 S/cm2 (node >= AIS, MRG-type 1-3 S/cm2), Kv3 (KHT), and
NO KLT -- Kv1.1/1.2 sit in the juxtaparanode under the myelin, not in the node.
All channels run at 37 degC (Q10 3 on rates, in the .mod files); the resulting
CV is checked against params.LSO_AXON_CONDUCTION_VELOCITY_M_S.

The left cell is the mirror image of the right one (model x negated), not the
same cell rotated: R_L = M R_R M in head_geometry then makes it the head-frame
mirror of the right cell, which a proper rotation of one shared morphology
cannot do.

Routes. build() writes the PROXIMAL cell described above (the uncrossed one;
route 'crossed' stops at the exit run, with no bend: it runs horizontally to
the midline from the exit end). The FULL cells (HOC_FULL) are the proximal cell
+ the lemniscal axon, whose taper starts at the last proximal node. The
pipelines' CUT cells (HOC, HOC_CROSSED; write_cut_hoc) are the proximal cell +
the whole taper + the trunk up to trunk_node[lemniscal_axon.CUT_TRUNK_NODE],
sealed there; spikes are read at lemniscal_axon.SPIKE_NODE and everything
beyond the cut is the axon template (recon_core/physics/axon_template.py).

Usage:
  python models/mso/build_lso_axon.py            # writes every hoc file
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def _gbc():
    """models/avcn/gbc_biophysics (myelin_cm, RA_AXON), imported on first use:
    it imports NEURON, and the pipelines import this module only for the hoc
    names (HOC_CUT)."""
    avcn = os.path.join(os.path.dirname(HERE), 'avcn')
    if avcn not in sys.path:
        sys.path.insert(0, avcn)
    import gbc_biophysics
    return gbc_biophysics

#: CUT cell of the UNCROSSED route (write_cut_hoc): the proximal cell (AIS, exit
#: run, bend, post-bend internode) + taper + trunk to trunk_node[CUT_TRUNK_NODE].
HOC = {'R': 'lso_model_active_right.hoc', 'L': 'lso_model_active_left.hoc'}
#: CUT cell of the CROSSED route: soma, dendrites, AIS and the exit run (no
#: bend), then the crossed route's taper + trunk to trunk_node[CUT_TRUNK_NODE];
#: the route leaves horizontally toward the midline from the exit end
#: (head_geometry._crossed_lso_waypoints W1).
HOC_CROSSED = {'R': 'lso_crossed_right.hoc', 'L': 'lso_crossed_left.hoc'}
#: Cut hoc per route. Bilateral cells (both templates fire) use the uncrossed
#: cut cell.
HOC_CUT = {'uncrossed': HOC, 'crossed': HOC_CROSSED, 'bilateral': HOC}
#: The FULL cells = cut cell + lemniscal axon (taper, trunk, collateral, DNLL
#: and IC arbors), per route and side. Not used by the pipelines, which load
#: HOC_CUT.
HOC_FULL = {'uncrossed': {'R': 'lso_full_uncrossed_right.hoc',
                          'L': 'lso_full_uncrossed_left.hoc'},
            'crossed': {'R': 'lso_full_crossed_right.hoc',
                        'L': 'lso_full_crossed_left.hoc'}}
ROUTES = ('uncrossed', 'crossed')

# --- orientation and exit-run geometry: lso_axon_geometry (NEURON-free, so the
# --- head model can read the exit end without importing NEURON) ---------------
from lso_axon_geometry import (                        # noqa: E402,F401
    DORSAL, ROSTRAL, MEDIAL, EXIT_DIR, POST_DIR, SOMA_DIA, AIS_LEN, NODE_LEN,
    N_EXIT, EXIT_INTERNODE_LEN, mirror_x, exit_end_model_um)

# --- soma and dendrites: unchanged from the hand-written cell ---------------
SOMA_HALF = 13.5      # um  soma half-length, along y (the dendritic axis)
DEND_LEN = 400.0
DEND_DIAM0, DEND_DIAM1 = 3.5, 1.5   # um  linear taper, soma end -> tip

# --- axon geometry (um) -----------------------------------------------------
AIS_DIAM = 1.5
FIBER_DIAM = 1.5                     # conducting core (NEURON diam)
G_RATIO_EXIT = 0.79                  # thin proximal myelin (0.75-0.85)
G_RATIO = 0.65                       # lemniscal, the optimal g-ratio
NODE_DIAM = 1.0
N_POST = 1
POST_INTERNODE_LEN = 150.0

# --- biophysics -------------------------------------------------------------
RA = 150.0            # ohm.cm  somatodendritic and AIS
CM = 1.0              # uF/cm2
# Leak of the whole LSO cell (soma, dendrites, AIS, nodes; the myelin leak is
# derived from it in myelin()). SOLVED, not typed from a source: the value at
# which the uncrossed CUT cell's whole-cell time constant (37 degC, every
# channel present, somatic -0.1 nA step, single-exponential fit) equals NEST's
# LSO tau = MEMB_CAPS.LSO / G_LEAK.LSO = 12.0 pF / 18.75 nS = 0.640 ms. Result:
# tau 0.640 ms, Rin 17.5 MOhm, V_rest -65.8 mV; the resting conductances (mostly
# KLT) shorten tau ~3x below the passive Rm*Cm. Cross-check: Sanes 1990 (gerbil,
# 31-32 degC) tau 1.1 +- 0.4 ms. Tied to lemniscal_axon.CUT_TRUNK_NODE:
# re-solve it whenever the cut moves.
G_PAS = 4.90e-4       # S/cm2   Rm = 2041 ohm.cm2
ENA, EK, EPAS = 55.0, -77.0, -63.0

AIS_CH = dict(nax=1.0, klt=0.010, kht=0.015, ih=0.0005)    # Na ~1 S/cm2
NODE_CH = dict(nax=2.0, kht=0.015, ih=0.0005)              # no KLT: juxtaparanodal


def myelin(g_ratio):
    """(cm uF/cm2, g_pas S/cm2) of an internode with this g-ratio: the bare
    membrane divided by its 2 x lamella-count membranes in series."""
    cm = _gbc().myelin_cm(FIBER_DIAM / g_ratio, g_ratio, cm=CM)
    return cm, G_PAS * cm / CM

HEADER = '''// LSO principal cell: soma, two 400 um dendrites, short myelinated axon.
// GENERATED by models/mso/build_lso_axon.py -- do not edit by hand.
//
// Morphology (human):
//   Primary dendrites traceable to 400 um from the soma.
//   Soma sizes, transverse plane (major x minor axis, % of population):
//     stellate ~50%   27 x 13 um   (ellipse area 278 +/- 11 um2)
//     fusiform ~25%   34 x  9 um   (ellipse area 241 +/-  9 um2)
//     round    ~25%   21 x 14 um   (ellipse area 231 +/- 13 um2)
//   The soma here is the 50/25/25 weighted mean (27.25 x 12.25, so L=27,
//   dia=12), as a NEURON cylinder with length = major axis, diameter = minor.
//
// Channel kinetics: Rothman & Manis 2003 (klt, kht, nax, ih); AHP (ahp.mod).
// Conductance densities are gerbil-derived (Helfert & Schwartz 1987;
// Haragopal & Winters 2023), the "fast" LSO class of human LSO models.
//
// Sections (model axes: x dorsal, y rostral, z medial on the right cell):
//   soma:     L = 27 um, dia = 12 um, along y, the dendritic axis
//   dend_A/B: primary dendrites, +y / -y, 400 um, 3.5 -> 1.5 um
//   ais, internode[], node[]: the axon, see build_lso_axon.py
//
// Every cell is of the bipolar (fusiform) type. Its two dendrites receive the
// same SBC excitation, so their dipoles largely cancel and the far field is
// dominated by the axon.
//
// The 400 um dendrites are electrotonically long (lambda ~ {LAMBDA_UM:.0f} um at
// Rm = {RM:.0f} ohm.cm2, mean diameter {D_MEAN:g} um).
'''.format(
    LAMBDA_UM=1e4 * np.sqrt((1.0 / G_PAS) * (0.5 * (DEND_DIAM0 + DEND_DIAM1) * 1e-4)
                            / (4.0 * RA)),
    RM=1.0 / G_PAS, D_MEAN=0.5 * (DEND_DIAM0 + DEND_DIAM1))


def _pt3d(p0, p1, d0, d1):
    return [f'    pt3dadd({p0[0]:.4f}, {p0[1]:.4f}, {p0[2]:.4f}, {d0:g})',
            f'    pt3dadd({p1[0]:.4f}, {p1[1]:.4f}, {p1[2]:.4f}, {d1:g})']


def _active(ch, ra):
    L = [f'    Ra = {ra:g}', f'    cm = {CM:g}',
         f'    insert pas   g_pas = {G_PAS:g}   e_pas = {EPAS:g}',
         f'    insert nax   gbar_nax = {ch["nax"]:g}   ena = {ENA:g}']
    L += [f'    insert {m}   gbar_{m} = {ch[m]:g}'
          for m in ('klt', 'kht', 'ih') if ch.get(m, 0.0) > 0.0]
    return L + [f'    ek = {EK:g}']


def _myelin(g_ratio):
    cm, g = myelin(g_ratio)
    return [f'    Ra = {_gbc().RA_AXON:g}', f'    cm = {cm:.6g}',
            f'    insert pas   g_pas = {g:.6g}   e_pas = {EPAS:g}']


def _dend(name, sign, connect):
    p0 = np.array([0., sign * SOMA_HALF, 0.])
    p1 = np.array([0., sign * (SOMA_HALF + DEND_LEN), 0.])
    return ([f'{name} {{', '    nseg = 29', f'    Ra = {RA:g}', f'    cm = {CM:g}',
             f'    insert pas   g_pas = {G_PAS:g}   e_pas = {EPAS:g}',
             '    insert klt   gbar_klt = 0.002',
             '    insert ih    gbar_ih = 0.0001',
             f'    ek = {EK:g}'] + _pt3d(p0, p1, DEND_DIAM0, DEND_DIAM1) + ['}', ''], connect)


def _build(side='R', n_exit=N_EXIT, n_post=N_POST,
           post_internode_len=POST_INTERNODE_LEN, route='uncrossed', full=False):
    """(hoc lines, distal end of the last node in the model frame).

    route 'uncrossed': the exit run, the bend and n_post post-bend internodes
    (the as-built cell). route 'crossed': the exit run only (n_post must be
    0); the crossed lemniscal route continues from the exit end. full: the
    axon continues into the lemniscal axon (the header says so instead of
    "sealed end")."""
    exit_dir, post_dir = mirror_x(EXIT_DIR, side), mirror_x(POST_DIR, side)
    n = n_exit + n_post
    if route == 'crossed':
        assert n_post == 0, 'the crossed cut cell has no post-bend internodes'
        axon_txt = (f'// This file: {side} cell, CROSSED route. Axon: AIS '
                    f'{AIS_LEN:g} um + {n_exit} x ({EXIT_INTERNODE_LEN:g} um '
                    f'internode + node) along {np.round(exit_dir, 3).tolist()}; '
                    f'no bend: node[{n - 1}] is the last proximal node, the '
                    f'crossed lemniscal route continues toward the midline '
                    f'from it.')
    else:
        axon_txt = (f'// This file: {side} cell. Axon: AIS {AIS_LEN:g} um + {n_exit} x '
                    f'({EXIT_INTERNODE_LEN:g} um internode + node) along '
                    f'{np.round(exit_dir, 3).tolist()}, bend, {n_post} x '
                    f'({post_internode_len:g} um internode + node) along '
                    f'{np.round(post_dir, 3).tolist()}, '
                    + (f'then the lemniscal axon from node[{n - 1}].' if full
                       else 'sealed end.'))
    post_txt = ('' if n_post == 0 else
                f'post-bend g {G_RATIO:g} cm = {myelin(G_RATIO)[0]:.5f}, ')
    L = [HEADER, axon_txt,
         f'// Myelin (derived): exit g {G_RATIO_EXIT:g} cm = {myelin(G_RATIO_EXIT)[0]:.5f}, '
         f'{post_txt}'.rstrip(', ') + ' uF/cm2; '
         f'Ra = {_gbc().RA_AXON:g} ohm.cm. Node: {NODE_CH}.',
         '',
         'create soma, dend_A, dend_B, ais',
         f'create internode[{n}], node[{n}]',
         'access soma', '']

    sp0, sp1 = np.array([0., -SOMA_HALF, 0.]), np.array([0., SOMA_HALF, 0.])
    L += ['soma {', '    nseg = 1', f'    Ra = {RA:g}', f'    cm = {CM:g}',
          f'    insert pas   g_pas = {G_PAS:g}   e_pas = {EPAS:g}',
          '    insert klt   gbar_klt = 0.010',
          '    insert kht   gbar_kht = 0.010',
          '    insert ih    gbar_ih = 0.0005',
          f'    insert nax   gbar_nax = 0.10   ena = {ENA:g}',
          f'    ek = {EK:g}',
          '    insert lso_ahp   gbar_lso_ahp = 0.002']
    L += _pt3d(sp0, sp1, SOMA_DIA, SOMA_DIA) + ['}', '']

    dends = [_dend('dend_A', +1, 'connect dend_A(0), soma(1)'),
             _dend('dend_B', -1, 'connect dend_B(0), soma(0)')]
    for block, _ in dends:
        L += block

    # AIS from the medial soma surface, then the exit run, the bend, the post run
    pos = MEDIAL * (SOMA_DIA / 2.)
    L += ['ais {', '    nseg = 5'] + _active(AIS_CH, RA)
    L += _pt3d(pos, pos + exit_dir * AIS_LEN, AIS_DIAM, AIS_DIAM) + ['}', '']
    pos = pos + exit_dir * AIS_LEN
    for i in range(n):
        d, length, g = ((exit_dir, EXIT_INTERNODE_LEN, G_RATIO_EXIT) if i < n_exit
                        else (post_dir, post_internode_len, G_RATIO))
        L += [f'internode[{i}] {{', '    nseg = 5'] + _myelin(g)
        L += _pt3d(pos, pos + d * length, FIBER_DIAM, FIBER_DIAM) + ['}']
        pos = pos + d * length
        L += [f'node[{i}] {{', '    nseg = 1'] + _active(NODE_CH, _gbc().RA_AXON)
        L += _pt3d(pos, pos + d * NODE_LEN, NODE_DIAM, NODE_DIAM) + ['}', '']
        pos = pos + d * NODE_LEN
        if i == N_EXIT - 1 and n_exit == N_EXIT:     # the head model reads this point
            assert np.linalg.norm(pos - exit_end_model_um(side)) < 1e-6, \
                'exit end drifted from lso_axon_geometry.exit_end_model_um'

    L += [c for _, c in dends]
    L += ['connect ais(0), soma(0.5)',
          'connect internode[0](0), ais(1)',
          'connect node[0](0), internode[0](1)',
          f'for i = 1, {n - 1} {{',
          '    connect internode[i](0), node[i-1](1)',
          '    connect node[i](0), internode[i](1)',
          '}', '', 'access soma', '']
    return L, pos


def build(out_path, side='R', n_exit=N_EXIT, n_post=N_POST,
          post_internode_len=POST_INTERNODE_LEN, verbose=True, route='uncrossed'):
    """Write one side's cut hoc. n_post / post_internode_len are exposed so the
    validator can lengthen the post-bend cable (sealed-end test, CV); route
    'crossed' writes the crossed cut cell (pass n_post=0)."""
    L, _ = _build(side, n_exit, n_post, post_internode_len, route)
    with open(out_path, 'w') as f:
        f.write('\n'.join(L))
    if verbose:
        total = AIS_LEN + n_exit * (EXIT_INTERNODE_LEN + NODE_LEN) \
            + n_post * (post_internode_len + NODE_LEN)
        print(f'Wrote {out_path}: {side} cell, axon {total:.0f} um '
              f'({n_exit} exit + {n_post} post-bend internodes)')
    return out_path


# ===========================================================================
# Full cells: cut cell + lemniscal axon
# ===========================================================================
def cut_n_post(route):
    """Post-bend internodes of the proximal cell of `route`."""
    return 0 if route == 'crossed' else N_POST


def proximal_node(route):
    """hoc name of the last proximal node of `route` (the taper starts there)."""
    return f'node[{N_EXIT + cut_n_post(route) - 1}]'


def proximal_end_um(side='R', route='uncrossed'):
    """Distal end of the last proximal node of `route`, model frame (the walk
    of _build)."""
    return _build(side, n_post=cut_n_post(route), route=route)[1]


def taper_start(route):
    """Builder dict for lemniscal_axon: the SAME trunk as the MSO, membrane
    included (one trunk model), with only the taper's PROXIMAL END taken
    from this cell's own proximal axon: core FIBER_DIAM, the g-ratio of the
    last proximal internode (post-bend G_RATIO uncrossed, exit G_RATIO_EXIT
    crossed), that internode's length and the LSO node diameter."""
    import lemniscal_axon as LA
    crossed = route == 'crossed'
    return dict(LA.MSO_MEMBRANE, name='LSO',
                start_core=FIBER_DIAM,
                start_g=G_RATIO_EXIT if crossed else G_RATIO,
                start_internode=EXIT_INTERNODE_LEN if crossed else POST_INTERNODE_LEN,
                start_node_diam=NODE_DIAM)


def _with_lemniscal(side, route, title, stop_after_trunk_node=None):
    """Proximal cell of (side, route) + its lemniscal axon (whole, or cut)."""
    import re
    import lemniscal_axon as LA
    lines, end = _build(side, n_post=cut_n_post(route), route=route, full=True)
    lines = list(lines)
    lines[0] = HEADER.replace(
        '// LSO principal cell: soma, two 400 um dendrites, short myelinated axon.',
        title)
    assert lines[0] != HEADER
    lem = LA.lemniscal_hoc_lines_for('LSO', side, route, proximal_node(route), end,
                                     membrane=taper_start(route),
                                     stop_after_trunk_node=stop_after_trunk_node)
    # the taper must start where the last proximal node ends
    i = next(k for k, l in enumerate(lem) if l.startswith('taper_inter[0] {'))
    first = next(l for l in lem[i:] if 'pt3dadd' in l)
    start = np.array([float(x) for x in re.search(r'pt3dadd\(([^)]*)\)', first)
                      .group(1).split(',')[:3]])
    assert np.abs(start - np.round(end, 4)).max() < 1e-6, (start, end)
    return lines + lem


def full_lines(side='R', route='uncrossed'):
    """hoc lines of the full cell of (side, route)."""
    return _with_lemniscal(
        side, route,
        f'// LSO principal cell, FULL model ({route} route): the cut cell plus the\n'
        '// lemniscal axon (models/mso/lemniscal_axon.py).')


def cut_lines(side='R', route='uncrossed'):
    """hoc lines of the pipelines' CUT cell of (side, route): the proximal
    cell + taper + trunk to trunk_node[CUT_TRUNK_NODE], sealed there."""
    import lemniscal_axon as LA
    return _with_lemniscal(
        side, route,
        f'// LSO principal cell, CUT model ({route} route): the proximal cell plus\n'
        f'// the lemniscal taper and trunk to trunk_node[{LA.CUT_TRUNK_NODE}] '
        '(models/mso/lemniscal_axon.py).',
        stop_after_trunk_node=LA.CUT_TRUNK_NODE)


def write_full_hoc(path, side='R', route='uncrossed'):
    with open(path, 'w') as f:
        f.write('\n'.join(full_lines(side, route)))


def write_cut_hoc(path, side='R', route='uncrossed'):
    with open(path, 'w') as f:
        f.write('\n'.join(cut_lines(side, route)))


if __name__ == '__main__':
    # cut hocs (uncrossed = HOC, crossed = HOC_CROSSED) and the full hocs
    for s in ('R', 'L'):
        for r in ROUTES:
            write_cut_hoc(os.path.join(HERE, HOC_CUT[r][s]), side=s, route=r)
            write_full_hoc(os.path.join(HERE, HOC_FULL[r][s]), side=s, route=r)
            print(f'Wrote {HOC_CUT[r][s]} + {HOC_FULL[r][s]}')
