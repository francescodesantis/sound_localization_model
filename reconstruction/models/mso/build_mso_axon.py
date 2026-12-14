"""
Generate the MSO principal-cell morphologies used by every pipeline (LFP,
NEST-driven ABR, NEURON chain): the CUT cell, soma + two dendrites + AIS + the
first N_PROX proximal internodes/nodes of the axon (the PROXIMAL cell,
build_lines) + the lemniscal axon's whole taper and its trunk up to
trunk_node[lemniscal_axon.CUT_TRUNK_NODE], sealed there (cut_lines).
Spikes are read at the interior node lemniscal_axon.SPIKE_NODE
(trunk_node[0]); everything beyond the cut is the axon template
(recon_core/physics/axon_template.py), simulated on the FULL cell
(write_full_hoc -> HOC_FULL).

    mso_model.hoc        right cell
    mso_model_left.hoc   left cell = right cell with model y negated

Why two files. ROTATION_MSO['L'] = M ROTATION_MSO['R'] N with M the head-frame
mid-sagittal mirror and N = diag(1, -1, 1) a model-frame y flip. The axon breaks
the y symmetry (its model-frame direction toward the LL entry is (+0.08, -0.83,
-0.55) on the right and (+0.08, +0.83, -0.55) on the left), so the left cell is
the y-mirror of the right one, as the LSO's is its x-mirror.

Model axes: z = dendritic axis, +z medial dendrite (contralateral SBC), -z
lateral dendrite (ipsilateral SBC).

Soma, dendrites and their passive / KLT / Ih membrane: rest -60 mV, Rin
16.2 MOhm, tau 0.45 ms. Added, each value from the source named beside it:

  soma Na      na_mso (Scott, Mathews & Golding 2010 kinetics, ported from
               the Golding lab's scott_na.mod, see na_mso.mod),
               gbar 0.02 S/cm2                          Lehnert et al. 2014, Table 2
               ENa 62.1 mV                              Brughera 2013 Table II / Scott 2010
  dendrites    no Na                                    Scott 2010; Brughera 2013 ("n/a")
  AIS origin   75% along the soma from the contralateral
               to the ipsilateral end, i.e. soma(0.25)  Brughera 2013
  AIS          tapering part 10 um, 1.64 -> 0.66 um,
               constant part 10 um, 0.66 um             Lehnert et al. 2014, Table 1
  internode    100 um, inner (core) diameter 0.66 um,
               g-ratio 0.7                              Lehnert 2014, Table 1
  node         1 um x 0.66 um                           Lehnert 2014, Table 1
  axon Ra      100 ohm.cm                               Lehnert 2014
  AIS channels Na 0.4, h 0.002, leak 5e-5               Lehnert 2014, Table 2
  node channels Na 0.4, leak 0.005 (S/cm2)              Lehnert 2014, Table 2
               (Table 2 is in nS/um2; x 0.1 -> S/cm2)
  AIS/node KLT Lehnert's 0.155 S/cm2 of Mathews et al. 2010 KLT, converted to
               this cell's klt kinetics by equal open conductance at rest
               (-60 mV), see KLT_AXON below
  myelin       cm 0.0111 uF/cm2 (0.1 uF/cm2 per lamella, 9 lamellae, g 0.7)
               and leak 2e-5 S/cm2                        Lehnert 2014, text + Table 2
               (gbc_biophysics.myelin_cm would give 0.055 uF/cm2, and Lehnert
               report that >= 3x their value fails to propagate)

Mechanism substitution, stated: Lehnert's h is Baumann et al. 2013; here the
AIS h is this cell's own Rothman & Manis ih at Lehnert's density, and the KLT
is this cell's klt (density converted, above), so that one cell has one KLT
and one h. ek, eh, e_pas are the cell's own (-90, -35, -70 mV; Lehnert:
EK -90, Eh -35).

Axon direction (model frame): the first lemniscal waypoint, MSO -> LL entry,
recon_core.config.head_geometry.lemniscal_waypoints_um('MSO', side,
'uncrossed') rows 0 -> 1, rotated into the model frame by ROTATION_MSO[side].T.
The build asserts the left direction is the y-mirror of the right one.

Usage:
  python reconstruction/models/mso/build_mso_axon.py      # writes both hoc files
"""

import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, PACKAGE_ROOT)

HOC = {'R': 'mso_model.hoc', 'L': 'mso_model_left.hoc'}
#: The FULL cell = the cut cell + the lemniscal axon (taper, trunk, collateral,
#: DNLL and IC arbors). Not used by the pipelines, which load HOC.
HOC_FULL = {'R': 'mso_axon_full_right.hoc', 'L': 'mso_axon_full_left.hoc'}

# --- soma and dendrites: verbatim from the hand-written mso_model.hoc --------
SOMA_HALF = 10.0          # um, soma 20 x 20 um along z
SOMA_DIA = 20.0
DEND_LEN = 150.0
DEND_DIA = 3.5
RA = 150.0                # ohm.cm
CM = 1.0                  # uF/cm2
G_PAS = 3.33e-5           # S/cm2
E_PAS = -70.0             # mV
EK = -90.0                # mV
EH = -35.0                # mV
SOMA_CH = dict(klt=0.00293, ih=0.00463)
DEND_CH = dict(klt=0.00062, ih=0.00097)

# --- soma sodium --------------------------------------------------------------
SOMA_GNA = 0.02           # S/cm2, Lehnert et al. 2014 (PMC6609007) Table 2: soma
                          # 0.2 nS/um2
ENA = 62.1                # mV (Scott et al. 2010 measured reversal)

# --- axon: Lehnert et al. 2014, Tables 1 and 2 -------------------------------
AIS_X = 0.25              # Brughera 2013: 75% from the contralateral (+z) end
TAIS_LEN, TAIS_D0, TAIS_D1 = 10.0, 1.64, 0.66
CAIS_LEN = 10.0
FIBER_DIAM = 0.66         # um, conducting core (NEURON diam) of AIS end, internode, node
G_RATIO = 0.7
INTERNODE_LEN = 100.0
NODE_LEN, NODE_DIAM = 1.0, 0.66
RA_AXON = 100.0           # ohm.cm
# KLT in the AIS and nodes. Lehnert give 0.155 S/cm2 (Table 2: 1.55 nS/um2)
# of Mathews et al. 2010 KLT; this cell's klt has other kinetics, so the
# density is converted to the SAME OPEN CONDUCTANCE AT REST, V_MATCH = -60 mV
# (params.MSO_V_INIT):
#     gbar_klt = 0.155 * P_mathews(-60) / P_klt(-60)
#     P_mathews(v) = m_inf^4 * h_inf   (Mathews 2010 as in the Golding lab's
#         mathews_klt.mod: m_inf V1/2 -57.34, k -11.7; h_inf = 0.27 + 0.73 /
#         (1 + exp((v+67)/6.16)), which gives Brughera 2013's quoted z_inf 0.45
#         at -60 and 0.27 at -40 mV)
#     P_klt(v) = winf^4 * hinf   (models/mso/klt.mod)
LEHNERT_KLT = 0.155       # S/cm2
V_MATCH = -60.0           # mV


def _p_open_mathews(v):
    m = 1. / (1. + np.exp((v + 57.34) / -11.7))
    return m ** 4 * (0.27 + 0.73 / (1. + np.exp((v + 67.) / 6.16)))


def _p_open_klt(v):
    w4 = 1. / (1. + np.exp(-(v + 48.) / 6.))          # winf^4
    return w4 / (1. + np.exp((v + 43.) / 6.))


KLT_AXON = LEHNERT_KLT * _p_open_mathews(V_MATCH) / _p_open_klt(V_MATCH)

AIS_CH = dict(na_mso=0.4, klt=KLT_AXON, ih=0.002)
AIS_G_PAS = 5e-5
NODE_CH = dict(na_mso=0.4, klt=KLT_AXON)
NODE_G_PAS = 0.005
CM_MYELIN = 0.0111        # uF/cm2, Lehnert 2014
G_PAS_MYELIN = 2e-5       # S/cm2,  Lehnert 2014 Table 2 (internode glk)

#: Proximal (Lehnert) internodes/nodes before the lemniscal taper. The cut
#: itself is further out, at lemniscal_axon.CUT_TRUNK_NODE.
N_PROX = 3


def myelin():
    """(cm uF/cm2, g_pas S/cm2) of an internode, Lehnert 2014."""
    return CM_MYELIN, G_PAS_MYELIN


def axon_direction(side):
    """Unit vector MSO -> LL entry in the model frame of `side`."""
    from recon_core.config import head_geometry as G
    w = np.asarray(G.lemniscal_waypoints_um('MSO', side, 'uncrossed'), float)
    d = (w[1] - w[0]) / np.linalg.norm(w[1] - w[0])
    return G.ROTATION_MSO[side].T @ d


def _mirror_y(v):
    v = np.array(v, float)
    v[1] = -v[1]
    return v


def checked_direction(side):
    """Model-frame axon direction, asserting the two sides are y-mirrors."""
    d_r, d_l = axon_direction('R'), axon_direction('L')
    assert np.allclose(d_l, _mirror_y(d_r), atol=1e-9), (
        f'MSO axon directions are not model-y mirrors: R {d_r}, L {d_l}')
    return d_r if side == 'R' else d_l


def _pt3d(points):
    return [f'    pt3dadd({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}, {d:g})'
            for p, d in points]


def _somadend(ch, nseg, gna=0.0):
    L = [f'    nseg = {nseg}', f'    Ra   = {RA:g}', f'    cm   = {CM:g}',
         '    insert pas', f'    g_pas = {G_PAS:g}', f'    e_pas = {E_PAS:g}',
         '    insert klt', f'    gbar_klt = {ch["klt"]:g}',
         '    insert ih', f'    gbar_ih = {ch["ih"]:g}', f'    eh_ih = {EH:g}',
         f'    ek = {EK:g}']
    if gna > 0.0:
        L += ['    insert na_mso', f'    gbar_na_mso = {gna:g}', f'    ena = {ENA:g}']
    return L


def _axon_active(ch, g_pas):
    L = [f'    Ra = {RA_AXON:g}', f'    cm = {CM:g}',
         f'    insert pas   g_pas = {g_pas:g}   e_pas = {E_PAS:g}',
         f'    insert na_mso   gbar_na_mso = {ch["na_mso"]:g}   ena = {ENA:g}',
         f'    insert klt   gbar_klt = {ch["klt"]:g}   ek = {EK:g}']
    if ch.get('ih', 0.0) > 0.0:
        L += [f'    insert ih   gbar_ih = {ch["ih"]:g}   eh_ih = {EH:g}']
    return L


HEADER = '''// MSO principal cell, CUT model: soma, two dendrites, AIS and the first
// proximal internodes/nodes. GENERATED by models/mso/build_mso_axon.py -- do
// not edit by hand; sources for every value are in that file.
//
// Soma 20 x 20 um along z; dend_medial (+z) and dend_lateral (-z), 150 x 3.5 um.
// Somatodendritic membrane unchanged from the hand-written cell (rest -60 mV,
// Rin 16.2 MOhm): cm 1, leak 3.33e-5 S/cm2 at -70 mV, KLT (E_K -90) and Ih
// (E_h -35), soma klt 0.00293 / ih 0.00463, dendrites klt 0.00062 / ih 0.00097.
// Soma Na (na_mso, Scott et al. 2010 kinetics) 0.02 S/cm2 (Lehnert et al.
// 2014), ENa 62.1 mV (Scott 2010 / Brughera et al. 2013). Axon geometry and channels: Lehnert et al. 2014.
'''


def _build(side, n_prox):
    """(hoc lines of the proximal cell, distal end of its last proximal node
    in the model frame)."""
    d = checked_direction(side)
    cm_my, g_my = myelin()
    L = [HEADER,
         f'// This file: {side} cell. Axon from soma({AIS_X:g}) along '
         f'{np.round(d, 4).tolist()} (model frame, toward the LL entry): AIS '
         f'{TAIS_LEN + CAIS_LEN:g} um + {n_prox} x ({INTERNODE_LEN:g} um internode '
         f'+ {NODE_LEN:g} um node); node[{n_prox - 1}] is the last proximal node.',
         f'// Myelin (Lehnert 2014): cm {cm_my:g} uF/cm2, g_pas {g_my:g} S/cm2. '
         f'AIS/node klt {KLT_AXON:.5f} S/cm2 (Lehnert 0.155 Mathews, matched '
         f'at {V_MATCH:g} mV).',
         '',
         'create soma, dend_medial, dend_lateral, ais',
         f'create internode[{n_prox}], node[{n_prox}]',
         'objref Proximal_Dendrite, Axon_Initial_Segment, Internode, Node_of_Ranvier',
         'Proximal_Dendrite = new SectionList()',
         'Axon_Initial_Segment = new SectionList()',
         'Internode = new SectionList()',
         'Node_of_Ranvier = new SectionList()',
         '', 'access soma', '']

    L += ['soma {'] + _somadend(SOMA_CH, 1, gna=SOMA_GNA)
    L += _pt3d([((0., 0., -SOMA_HALF), SOMA_DIA), ((0., 0., SOMA_HALF), SOMA_DIA)])
    L += ['}', '']
    for name, sign in (('dend_medial', +1), ('dend_lateral', -1)):
        L += [f'{name} {{'] + _somadend(DEND_CH, 11)
        L += _pt3d([((0., 0., sign * SOMA_HALF), DEND_DIA),
                    ((0., 0., sign * (SOMA_HALF + DEND_LEN)), DEND_DIA)])
        L += ['}', '']

    # AIS leaves the soma surface at soma(AIS_X), on the side the axon heads to
    d_perp = np.array([d[0], d[1], 0.]) / np.linalg.norm(d[:2])
    z0 = -SOMA_HALF + AIS_X * 2. * SOMA_HALF
    pos = d_perp * (SOMA_DIA / 2.) + np.array([0., 0., z0])
    L += ['ais {', '    nseg = 5'] + _axon_active(AIS_CH, AIS_G_PAS)
    L += _pt3d([(pos, TAIS_D0), (pos + d * TAIS_LEN, TAIS_D1),
                (pos + d * (TAIS_LEN + CAIS_LEN), FIBER_DIAM)])
    L += ['}', '']
    pos = pos + d * (TAIS_LEN + CAIS_LEN)
    for i in range(n_prox):
        L += [f'internode[{i}] {{', '    nseg = 5', f'    Ra = {RA_AXON:g}',
              f'    cm = {cm_my:.6g}',
              f'    insert pas   g_pas = {g_my:.6g}   e_pas = {E_PAS:g}']
        L += _pt3d([(pos, FIBER_DIAM), (pos + d * INTERNODE_LEN, FIBER_DIAM)]) + ['}']
        pos = pos + d * INTERNODE_LEN
        L += [f'node[{i}] {{', '    nseg = 1'] + _axon_active(NODE_CH, NODE_G_PAS)
        L += _pt3d([(pos, NODE_DIAM), (pos + d * NODE_LEN, NODE_DIAM)]) + ['}', '']
        pos = pos + d * NODE_LEN

    L += ['connect dend_medial(0), soma(1)',
          'connect dend_lateral(0), soma(0)',
          # The soma has nseg = 1, so ais(0) attaches electrically at the
          # single soma node wherever AIS_X is: Brughera's 75% position exists
          # only in the pt3d geometry (where the AIS starts), not in the cable.
          f'connect ais(0), soma({AIS_X:g})',
          'connect internode[0](0), ais(1)',
          'connect node[0](0), internode[0](1)',
          f'for i = 1, {n_prox - 1} {{',
          '    connect internode[i](0), node[i-1](1)',
          '    connect node[i](0), internode[i](1)',
          '}', '',
          'dend_medial Proximal_Dendrite.append()',
          'dend_lateral Proximal_Dendrite.append()',
          'ais Axon_Initial_Segment.append()',
          f'for i = 0, {n_prox - 1} {{',
          '    internode[i] Internode.append()',
          '    node[i] Node_of_Ranvier.append()',
          '}', '', 'access soma', '']
    return L, pos


def build_lines(side='R', n_prox=N_PROX):
    """hoc lines of the PROXIMAL cell (soma, dendrites, AIS, N_PROX nodes)."""
    return _build(side, n_prox)[0]


def proximal_end_um(side='R', n_prox=N_PROX):
    """Distal end of the last proximal node, model frame (the walk of
    build_lines): where the lemniscal taper starts."""
    return _build(side, n_prox)[1]


def _lemniscal(side, n_prox, end, stop_after_trunk_node=None):
    import lemniscal_axon as LA
    lem = LA.lemniscal_hoc_lines_for(
        'MSO', side, 'uncrossed', f'node[{n_prox - 1}]', end,
        stop_after_trunk_node=stop_after_trunk_node)
    # the taper must start where the last proximal node ends
    i = next(k for k, l in enumerate(lem) if l.startswith('taper_inter[0] {'))
    first = next(l for l in lem[i:] if 'pt3dadd' in l)
    start = np.array([float(x) for x in re.search(r'pt3dadd\(([^)]*)\)', first)
                      .group(1).split(',')[:3]])
    assert np.abs(start - np.round(end, 4)).max() < 1e-6, (start, end)  # pt3dadd prints 4 decimals
    return lem


CUT_HEADER = HEADER.replace(
    'CUT model: soma, two dendrites, AIS and the first\n// proximal internodes/nodes.',
    'CUT model: soma, two dendrites, AIS, the first\n// proximal internodes/nodes, '
    'the lemniscal taper and the trunk up to the cut node.')


def cut_lines(side='R', n_prox=N_PROX):
    """hoc lines of the pipelines' CUT cell: the proximal cell + the lemniscal
    taper + trunk to trunk_node[CUT_TRUNK_NODE], sealed there."""
    import lemniscal_axon as LA
    lines, end = _build(side, n_prox)
    assert CUT_HEADER != HEADER and lines[0] == HEADER
    lines[0] = CUT_HEADER
    return lines + _lemniscal(side, n_prox, end, LA.CUT_TRUNK_NODE)


def write_cut_hoc(path, side='R', n_prox=N_PROX):
    """Write the cut MSO cell of `side` to `path`."""
    with open(path, 'w') as f:
        f.write('\n'.join(cut_lines(side, n_prox)))


FULL_HEADER = HEADER.replace(
    'CUT model: soma, two dendrites, AIS and the first\n// proximal internodes/nodes.',
    'FULL model: the cut cell (soma, two dendrites, AIS,\n// first proximal internodes/nodes) plus the lemniscal axon.')


def write_full_hoc(path, side='R', n_prox=N_PROX):
    """Write the full MSO cell of `side` (proximal cell + whole lemniscal
    axon) to `path`."""
    lines, end = _build(side, n_prox)
    assert FULL_HEADER != HEADER and lines[0] == HEADER
    lines[0] = FULL_HEADER
    lines = lines + _lemniscal(side, n_prox, end)
    with open(path, 'w') as f:
        f.write('\n'.join(lines))


if __name__ == '__main__':
    # writes the cut hocs and the full hocs (HOC_FULL) of both sides
    for s in ('R', 'L'):
        out = os.path.join(HERE, HOC[s])
        write_cut_hoc(out, side=s)
        write_full_hoc(os.path.join(HERE, HOC_FULL[s]), side=s)
        print(f'Wrote {out} + {HOC_FULL[s]}: {s} cell, axon dir {np.round(checked_direction(s), 4)}')
