"""
Ascending lateral-lemniscus axon of an MSO or LSO principal cell, shared by
both nuclei: hoc text appended to a CUT cell (build_mso_axon / build_lso_axon)
to give the FULL cell the lemniscal-axon template is simulated on.

    start_section -> Taper -> Trunk ... DNLL node ... Trunk -> IC node
                                          |                     |
                                      Collateral             ICArbor
                                          |
                                      DNLLArbor

SectionLists created: 'Taper', 'Trunk', 'Collateral', 'DNLLArbor', 'ICArbor'.
Cut and full cells read their spikes at the interior node SPIKE_NODE
(trunk_node[0]); the cut cells end at trunk_node[CUT_TRUNK_NODE].

Literature values:
  trunk CV           20 m/s, params.LL_CONDUCTION_VELOCITY_M_S (Moore et al.
                     1996, applied to the LL); TRUNK_FIBER_OUTER_DIAM conducts
                     at it
  topology           one trunk, right-angle DNLL collateral, parent continues
                     to the ICC                                    Henkel 1997
  collateral core    0.6 um, midrange of Henkel's 0.25-1.0 um
  DNLL arbor         two main branches on parallel horizontal courses; domain
                     600 (ML) x 55 (DV) x 300 (RC) um (midranges of Henkel's
                     500-700 and 40-70 um, his <= 300 um for the length);
                     unmyelinated                                  Henkel 1997
  IC arbor           the same shape, laid along the ICC lamina at 45 deg
                     (lower bound of the 45-60 deg 2-DG sheets of Serviere,
                     Webster & Calford 1984, cited by Gonzalez-Hernandez 1989)
  trunk g-ratio      0.76    Ford et al. 2015 (gerbil GBC 0.748-0.764);
                             Chomiak & Hu 2009 (CNS optimum 0.76-0.77)
  trunk internode    208.9 um, fixed (Ford et al. 2015: internode length is
                     not proportional to diameter)

Henkel 1997 Fig. 4 estimates (frontal projection, so lengths are lower bounds):
  collateral stem 134 um (median of 13/134/328); 5 twigs per arbor (median of
  4/5/11), each one unbranched 25 um segment (middle of 7-44 um) on the distal
  two-thirds of the main branches.

Assumptions (no literature value):
  trunk node      the GBC tract's 1 um x 1.9 um
  taper           the GBC's 1.2 mm distal taper, graded linearly in core
                  diameter, g-ratio (0.70 -> 0.76), internode (100 -> 208.9 um)
                  and node diameter
  trunk ends      a node exactly on the DNLL waypoint (the collateral leaves it)
                  and on the IC waypoint; internodes stretched uniformly to land
                  there (<= MAX_STRETCH)
  membrane        the cell's own nodal membrane on every node and on the
                  unmyelinated collateral and arbors; myelin per the cell's rule
  arbor layout    each domain centred on its waypoint; fork limbs to the near
                  edge at +-L/4; twigs (TWIG_SPLIT) point outward, tilted 45 deg
                  in the thickness/length plane
  arbor axes      DNLL: width = medial (orthogonal to the trunk), thickness =
                  dorsal, length = rostral. IC: width = (dorsal + medial)/sqrt 2,
                  length = rostral, thickness = the lamina normal.

Usage (atlas route):
    lines = build_mso_axon.build_lines(side) + lemniscal_hoc_lines_for(
        'MSO', side, 'uncrossed', start_section, start_point_model_um)
lemniscal_hoc_lines takes two REQUIRED keyword-only arguments, start_point_um
and arbor_axes; without them the call raises.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (PACKAGE_ROOT, HERE, os.path.join(PACKAGE_ROOT, 'models', 'avcn')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_mso_axon as _mso                                   # noqa: E402
from gbc_biophysics import MYELIN_LAMELLA_PERIOD_UM             # noqa: E402
from axon_builder import NODE_DIAM_TRACT, NODE_LEN, TAPER_LEN   # noqa: E402

# --- trunk ---------------------------------------------------------------------
# g-ratio: Ford et al. 2015 Nat Commun 6:8073 (doi 10.1038/ncomms9073), gerbil
# GBC axons 0.748 (medial) - 0.764 (lateral); Chomiak & Hu 2009 PLoS One
# 4:e7754 (doi 10.1371/journal.pone.0007754), CNS optimum 0.76-0.77.
TRUNK_G_RATIO = 0.76
# Internode: Ford et al. 2015, GBC internode far from the terminal,
# 208.9 +- 7.0 um. Fixed: Ford show internode length is not proportional to
# axon diameter, so it does not follow the swept calibre.
TRUNK_INTERNODE_LEN = 208.9
#: Outer (axon + myelin) diameter um: the calibre at which the measured CV (fit
#: over all trunk nodes) equals params.LL_CONDUCTION_VELOCITY_M_S, with Lehnert
#: myelin. Henkel 1997's cat 1.0-2.5 um is the lower bound.
TRUNK_FIBER_OUTER_DIAM = 5.12
TRUNK_CORE_DIAM = TRUNK_G_RATIO * TRUNK_FIBER_OUTER_DIAM     # um conducting core (NEURON diam)
#: Largest allowed uniform stretch of a trunk internode to land on a waypoint.
MAX_STRETCH = 0.02
TRUNK_NODE_DIAM = NODE_DIAM_TRACT                            # 1.9 um, GBC tract
TRUNK_NODE_LEN = NODE_LEN                                    # 1 um
TAPER_LENGTH = TAPER_LEN                                     # 1200 um, GBC taper

# --- collateral and arbors (Henkel 1997) -----------------------------------------
COLLATERAL_DIAM = 0.6        # um, midrange of 0.25-1.0
ARBOR_DIAM = COLLATERAL_DIAM
ARBOR_WIDTH = 600.0          # um, ML (DNLL) / along the lamina (IC)
ARBOR_THICK = 55.0           # um, DV (DNLL) / across the lamina (IC)
ARBOR_LENGTH = 300.0         # um, RC
# Henkel 1997 Fig. 4 figure estimates (frontal projection, lower bounds):
COLLATERAL_STEM = 134.0      # um trunk -> first fork, median of 13, 134, 328 um
ARBOR_TWIGS = 5              # per arbor, median of 4, 5, 11
TWIG_LEN = 25.0              # um, middle of the measured 7-44 um
TWIG_ZONE = (1. / 3., 1.)    # fraction along a main branch: its distal 2/3
# 3 twigs on main branch 0, 2 on branch 1 (assumption).
TWIG_SPLIT = (3, 2)
assert sum(TWIG_SPLIT) == ARBOR_TWIGS

#: ELECTRICAL cut of the pipelines' CUT cells: soma + proximal axon + the whole
#: taper + trunk up to trunk_node[CUT_TRUNK_NODE], sealed there. The stub
#: beyond the taper only makes trunk_node[0] spike as in the full cell; its
#: dipole is not recorded (axon_template supplies everything distal). At 14,
#: cut vs full spike times at trunk_node[0] differ by a median 0.002-0.003 ms;
#: the crossed LSO cut cell fires ~3.6 % extra spikes (known deviation; the
#: scalp trace agrees). Never cut inside the taper (a sealed thin taper node is
#: a hot spot that fires the LSO below its convergence).
CUT_TRUNK_NODE = 14
#: Interior node where cut and full cells read their spikes (the sealed node
#: fires 0.045-0.06 ms early at any depth, so it is never the read-out).
SPIKE_NODE = 'trunk_node[0]'

LISTS = ('Taper', 'Trunk', 'Collateral', 'DNLLArbor', 'ICArbor')
SEG_UNMYEL = 10.0            # um per segment on unmyelinated cable


# ===========================================================================
# Membrane of the host cell
# ===========================================================================
def _lamellae(core_um, g):
    return (core_um / g) * (1.0 - g) / 2.0 / MYELIN_LAMELLA_PERIOD_UM


def lehnert_myelin(core_um, g):
    """(cm uF/cm2, g_pas S/cm2) of an MSO internode of this core and g-ratio.

    Lehnert et al. 2014 give 0.1 uF/cm2 per lamella (9 lamellae -> 0.0111).
    The per-lamella value is taken from the MSO proximal axon itself, so at
    its geometry this returns build_mso_axon's CM_MYELIN / G_PAS_MYELIN
    exactly; leak scales with capacitance (the same myelin time constant),
    as in build_lso_axon.myelin."""
    per_lamella = _mso.CM_MYELIN * _lamellae(_mso.FIBER_DIAM, _mso.G_RATIO)
    cm = per_lamella / _lamellae(core_um, g)
    return cm, _mso.G_PAS_MYELIN * cm / _mso.CM_MYELIN


#: Everything the builder needs from the host cell. The LSO passes its own dict
#: with the same keys.
MSO_MEMBRANE = dict(
    name='MSO',
    start_core=_mso.FIBER_DIAM, start_g=_mso.G_RATIO,
    start_internode=_mso.INTERNODE_LEN, start_node_diam=_mso.NODE_DIAM,
    ra=_mso.RA_AXON, e_pas=_mso.E_PAS,
    myelin=lehnert_myelin,
    active=lambda: _mso._axon_active(_mso.NODE_CH, _mso.NODE_G_PAS),
)


# ===========================================================================
# Head frame <-> model frame (for the consumers)
# ===========================================================================
def _rotation(nucleus, side):
    from recon_core.config import head_geometry as G
    return {'MSO': G.ROTATION_MSO, 'LSO': G.ROTATION_LSO}[nucleus][side]


def head_to_model(points_head_um, nucleus, side):
    """Head-frame points (n, 3) um -> the model frame of `nucleus` on `side`
    (inverse of the nucleus ROTATION about its position)."""
    from recon_core.config import head_geometry as G
    R = _rotation(nucleus, side)
    p = np.atleast_2d(np.asarray(points_head_um, float))
    return (p - G.NUCLEUS_POS_UM[nucleus][side]) @ R


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def arbor_axes_head(side):
    """{'DNLL': (w, t, l), 'IC': (w, t, l)} unit head-frame axes (before the
    DNLL width is made orthogonal to the trunk). Built on the right side and
    mirrored (head x -> -x) for the left, so the two arbors are mirror images."""
    from recon_core.config import head_geometry as G
    lateral = G.BRAINSTEM_LATERAL_MNI
    dorsal, rostral = _unit(G.BRAINSTEM_DORSAL_MNI), _unit(G.BRAINSTEM_ROSTRAL_MNI)
    medial = _unit(-lateral)
    w_ic = _unit(dorsal + medial)                 # ventrolateral -> dorsomedial
    l_ic = _unit(rostral - (rostral @ w_ic) * w_ic)
    out = {'DNLL': (medial, dorsal, rostral),
           'IC': (w_ic, _unit(np.cross(l_ic, w_ic)), l_ic)}
    if side == 'L':
        m = np.diag([-1., 1., 1.])
        out = {k: tuple(m @ a for a in v) for k, v in out.items()}
    return out


def arbor_axes_model(nucleus, side):
    """arbor_axes_head(side) rotated into the model frame of `nucleus`."""
    R = _rotation(nucleus, side)
    return {k: tuple(R.T @ a for a in v) for k, v in arbor_axes_head(side).items()}


# ===========================================================================
# Geometry along the polyline
# ===========================================================================
class _Path:
    def __init__(self, pts):
        self.p = np.asarray(pts, float)
        seg = np.linalg.norm(np.diff(self.p, axis=0), axis=1)
        self.s = np.concatenate([[0.], np.cumsum(seg)])
        self.length = float(self.s[-1])

    def at(self, s):
        s = min(max(s, 0.), self.length)
        i = min(int(np.searchsorted(self.s, s, side='right')) - 1, len(self.p) - 2)
        f = (s - self.s[i]) / (self.s[i + 1] - self.s[i])
        return self.p[i] + f * (self.p[i + 1] - self.p[i])

    def tangent(self, s):
        i = min(int(np.searchsorted(self.s, s, side='right')) - 1, len(self.p) - 2)
        return _unit(self.p[i + 1] - self.p[i])

    #: Vertices closer than this (um) to s0 or s1 are dropped from points(),
    #: so a waypoint that coincides with the start point (the crossed LSO's
    #: W1 = the cut end) gives no zero-length 3D segment.
    VERTEX_TOL = 1e-6

    def points(self, s0, s1):
        """pt3d points from s0 to s1, including any vertex in between."""
        tol = self.VERTEX_TOL
        inner = [self.p[i] for i in range(len(self.s))
                 if s0 + tol < self.s[i] < s1 - tol]
        return [self.at(s0)] + inner + [self.at(s1)]


def _pt3d(pts, d0, d1=None):
    """pt3dadd lines; diameter linear in arc length from d0 to d1."""
    d1 = d0 if d1 is None else d1
    pts = [np.asarray(p, float) for p in pts]
    cum = np.concatenate([[0.], np.cumsum([np.linalg.norm(b - a)
                                           for a, b in zip(pts, pts[1:])])])
    tot = cum[-1] if cum[-1] > 0 else 1.
    return [f'    pt3dadd({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f}, '
            f'{d0 + (d1 - d0) * c / tot:.5g})' for p, c in zip(pts, cum)]


def _nseg_unmyel(length):
    return max(1, int(np.ceil(length / SEG_UNMYEL))) | 1


# ===========================================================================
# The builder
# ===========================================================================
def _cable_plan(path, s_dnll, trunk_core, mem):
    """[(kind, s0, s1, d0, d1, g)] for taper then trunk; kind 'inter'/'node'.

    The DNLL and IC nodes are the last node of their stretch."""
    plan, s = [], 0.0
    # taper: graded from the proximal axon to the trunk over TAPER_LENGTH
    def grade(a, b, f):
        return a + (b - a) * min(1., max(0., f))
    while s < TAPER_LENGTH:
        f0 = s / TAPER_LENGTH
        L = grade(mem['start_internode'], TRUNK_INTERNODE_LEN, f0)
        f1 = (s + L) / TAPER_LENGTH
        plan.append(('taper_inter', s, s + L,
                     grade(mem['start_core'], trunk_core, f0),
                     grade(mem['start_core'], trunk_core, f1),
                     grade(mem['start_g'], TRUNK_G_RATIO, 0.5 * (f0 + f1))))
        s += L
        nd = grade(mem['start_node_diam'], TRUNK_NODE_DIAM, f1)
        plan.append(('taper_node', s, s + TRUNK_NODE_LEN, nd, nd, None))
        s += TRUNK_NODE_LEN
    if s >= s_dnll:
        raise ValueError(f'taper ({s:.0f} um) reaches past the DNLL waypoint '
                         f'({s_dnll:.0f} um)')
    # trunk: two stretches, each ending in a node ON its waypoint
    for s_end in (s_dnll, path.length):
        span = s_end - s
        unit = TRUNK_INTERNODE_LEN + TRUNK_NODE_LEN
        n = max(1, int(round(span / unit)))
        step = span / n
        L = step - TRUNK_NODE_LEN
        if abs(L / TRUNK_INTERNODE_LEN - 1.) > MAX_STRETCH:
            raise ValueError(f'trunk internode stretched to {L:.1f} um '
                             f'({L / TRUNK_INTERNODE_LEN - 1:+.2%}), over '
                             f'MAX_STRETCH {MAX_STRETCH:.0%}')
        for k in range(n):
            a = s + k * step
            b = s_end if k == n - 1 else a + step   # last node ENDS on the waypoint
            plan.append(('trunk_inter', a, a + L, trunk_core, trunk_core,
                         TRUNK_G_RATIO))
            plan.append(('trunk_node', a + L, b,
                         TRUNK_NODE_DIAM, TRUNK_NODE_DIAM, None))
        s = s_end
    return plan


def _arbor(prefix, origin, centre, axes, parent, list_stem, list_arbor):
    """Stem + two parallel main branches carrying ARBOR_TWIGS single twigs,
    the W x T x L domain centred on `centre` (the waypoint). The stem leaves
    `origin` along the width axis; the fork limbs run from its end back to
    the domain's near edge (-W/2)."""
    w, t, l = (np.asarray(a, float) for a in axes)
    W, Lr = ARBOR_WIDTH, ARBOR_LENGTH
    d = ARBOR_DIAM
    secs = []                     # (name, parent_ref, pts, list)
    F = origin + COLLATERAL_STEM * w
    stem = f'{prefix}_stem' if list_stem != 'Collateral' else f'{prefix}_collateral'
    secs.append((stem, parent, [origin, F], list_stem))
    for k, sgn in enumerate((+1., -1.)):
        B = centre - (W / 2.) * w + sgn * (Lr / 4.) * l
        secs.append((f'{prefix}_fork[{k}]', f'{stem}(1)', [F, B], list_arbor))
        secs.append((f'{prefix}_branch[{k}]', f'{prefix}_fork[{k}](1)',
                     [B, B + W * w], list_arbor))
        n = TWIG_SPLIT[k]
        z0, z1 = TWIG_ZONE
        for j in range(n):
            x = z0 + (z1 - z0) * (j + 0.5) / n          # centre of sub-interval j
            P0 = B + x * W * w
            tilt = +1. if j % 2 == 0 else -1.
            u = (sgn * l + tilt * t) / np.sqrt(2.)
            secs.append((f'{prefix}_twig[{sum(TWIG_SPLIT[:k]) + j}]',
                         f'{prefix}_branch[{k}]({x:.6g})',
                         [P0, P0 + TWIG_LEN * u], list_arbor))
    return secs, d


def _path(waypoints_model_um, start_point_um):
    wp = np.array(waypoints_model_um, float)
    wp[0] = np.asarray(start_point_um, float)
    return _Path(wp)


def arbor_frames(waypoints_model_um, dnll_index, arbor_axes, start_point_um):
    """The (w, t, l) frames the builder lays each arbor in, model frame.

    DNLL: arbor_axes['DNLL'] Gram-Schmidt-orthogonalised with the width made
    normal to the incoming trunk (the right-angle collateral); Gram-Schmidt,
    not cross products, so mirrored inputs give mirrored axes. IC: as given."""
    path = _path(waypoints_model_um, start_point_um)
    tan = path.tangent(float(path.s[dnll_index]) - 1e-6)
    a = [np.asarray(v, float) for v in arbor_axes['DNLL']]
    w = _unit(a[0] - (a[0] @ tan) * tan)
    t = _unit(a[1] - (a[1] @ w) * w)
    l = _unit(a[2] - (a[2] @ w) * w - (a[2] @ t) * t)
    return {'DNLL': (w, t, l),
            'IC': tuple(_unit(v) for v in arbor_axes['IC'])}


def lemniscal_hoc_lines(waypoints_model_um, dnll_index, start_section, side_tag, *,
                        start_point_um, arbor_axes,
                        trunk_outer_diam=None, membrane=None,
                        stop_after_trunk_node=None):
    """Hoc lines that append the lemniscal axon to a loaded cut cell.

    waypoints_model_um  (n, 3) model-frame polyline nucleus -> ... -> IC; row
                        0 (the nucleus) is replaced by start_point_um
    dnll_index          row of the DNLL waypoint
    start_section       hoc name of the cut cell's last section, e.g. 'node[2]'
    side_tag            'R'/'L', written into the header
    start_point_um      REQUIRED: distal end of start_section, model frame,
                        where the taper starts
    arbor_axes          REQUIRED: {'DNLL': (w, t, l), 'IC': (w, t, l)}
                        model-frame unit axes (arbor_axes_model)
    trunk_outer_diam    um, default TRUNK_FIBER_OUTER_DIAM (the gate sweeps it)
    membrane            host-cell dict like MSO_MEMBRANE (default)
    stop_after_trunk_node  None: the whole axon. An int j: the CUT cell's axon,
                        i.e. the whole taper + trunk_inter/trunk_node[0..j],
                        sealed at trunk_node[j], no collateral and no arbors.
                        The geometry is that of the full axon (same plan),
                        so the cut hoc is a prefix of the full one.
    """
    mem = MSO_MEMBRANE if membrane is None else membrane
    outer = TRUNK_FIBER_OUTER_DIAM if trunk_outer_diam is None else trunk_outer_diam
    trunk_core = TRUNK_G_RATIO * outer
    path = _path(waypoints_model_um, start_point_um)
    s_dnll = float(path.s[dnll_index])
    plan = _cable_plan(path, s_dnll, trunk_core, mem)
    frames = arbor_frames(waypoints_model_um, dnll_index, arbor_axes, start_point_um)
    axes_d, axes_i = frames['DNLL'], frames['IC']

    cut = stop_after_trunk_node
    if cut is not None:
        # index of the DNLL node in the full plan: the cut must come before it
        trunk_ends = [s1 for k, _, s1, *_ in plan if k == 'trunk_node']
        i_dnll_full = trunk_ends.index(s_dnll)
        if not 0 <= cut < i_dnll_full:
            raise ValueError(f'stop_after_trunk_node {cut} must lie in '
                             f'[0, {i_dnll_full}) (before the DNLL node)')
        n_keep, seen = 0, 0
        for n_keep, (k, *_) in enumerate(plan, 1):
            seen += k == 'trunk_node'
            if seen == cut + 1:
                break
        plan = plan[:n_keep]
    n_tap = sum(k == 'taper_inter' for k, *_ in plan)
    n_tr = sum(k == 'trunk_inter' for k, *_ in plan)
    count = dict.fromkeys(('taper_inter', 'taper_node', 'trunk_inter',
                           'trunk_node'), 0)
    i_dnll_node = None

    lists = LISTS if cut is None else ('Taper', 'Trunk')
    L = ['', f'// ---- lemniscal axon ({mem["name"]}, side {side_tag}) -- '
         'GENERATED by models/mso/lemniscal_axon.py; sources there.',
         f'// trunk outer {outer:g} um, core {trunk_core:.4g} um, g {TRUNK_G_RATIO:g}; '
         f'taper {TAPER_LENGTH:g} um ({n_tap} internodes); trunk {n_tr} internodes; '
         f'path {path.length:.1f} um, DNLL at {s_dnll:.1f} um.']
    if cut is not None:
        L += [f'// CUT cell: the axon stops (sealed) at trunk_node[{cut}]; the '
              'rest is the axon template (recon_core/physics/axon_template.py).']
    L += [f'create taper_inter[{n_tap}], taper_node[{n_tap}]',
          f'create trunk_inter[{n_tr}], trunk_node[{n_tr}]']
    if cut is None:
        L += ['create dnll_collateral, dnll_fork[2], dnll_branch[2], '
              f'dnll_twig[{ARBOR_TWIGS}]',
              'create ic_stem, ic_fork[2], ic_branch[2], '
              f'ic_twig[{ARBOR_TWIGS}]']
    L += ['objref ' + ', '.join(lists)]
    L += [f'{nm} = new SectionList()' for nm in lists]

    prev = f'{start_section}(1)'
    for kind, s0, s1, d0, d1, g in plan:
        i = count[kind]
        count[kind] += 1
        name = f'{kind}[{i}]'
        lst = 'Taper' if kind.startswith('taper') else 'Trunk'
        L += [f'{name} {{']
        if kind.endswith('inter'):
            cm, gp = mem['myelin'](0.5 * (d0 + d1), g)
            L += ['    nseg = 5', f'    Ra = {mem["ra"]:g}', f'    cm = {cm:.6g}',
                  f'    insert pas   g_pas = {gp:.6g}   e_pas = {mem["e_pas"]:g}']
        else:
            L += ['    nseg = 1'] + mem['active']()
        L += _pt3d(path.points(s0, s1), d0, d1) + ['}',
                                                     f'connect {name}(0), {prev}',
                                                     f'{name} {lst}.append()']
        prev = f'{name}(1)'
        if kind == 'trunk_node' and s1 == s_dnll:
            i_dnll_node = i
    if cut is not None:
        assert count['trunk_node'] == cut + 1
        return L + ['', 'access soma', '']
    assert i_dnll_node is not None
    last_node = count['trunk_node'] - 1

    # --- collateral + DNLL arbor; IC arbor
    s_nd = s_dnll - 0.5 * TRUNK_NODE_LEN     # mid DNLL node
    secs_d, d = _arbor('dnll', path.at(s_nd), path.at(s_dnll), axes_d,
                       f'trunk_node[{i_dnll_node}](0.5)', 'Collateral', 'DNLLArbor')
    secs_i, _ = _arbor('ic', path.at(path.length), path.at(path.length), axes_i,
                       f'trunk_node[{last_node}](1)', 'ICArbor', 'ICArbor')
    for name, parent, pts, lst in secs_d + secs_i:
        length = sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:]))
        L += [f'{name} {{', f'    nseg = {_nseg_unmyel(length)}'] + mem['active']()
        L += _pt3d(pts, d) + ['}', f'connect {name}(0), {parent}',
                              f'{name} {lst}.append()']
    L += ['', 'access soma', '']
    return L


def lemniscal_hoc_lines_for(nucleus, side, route, start_section, start_point_model_um,
                            membrane=None, trunk_outer_diam=None,
                            stop_after_trunk_node=None):
    """lemniscal_hoc_lines on the atlas waypoints of (nucleus, side, route)."""
    from recon_core.config import head_geometry as G
    wp = head_to_model(G.lemniscal_waypoints_um(nucleus, side, route), nucleus, side)
    return lemniscal_hoc_lines(
        wp, G.DNLL_WAYPOINT_INDEX[(nucleus, side, route)], start_section, side,
        start_point_um=start_point_model_um,
        arbor_axes=arbor_axes_model(nucleus, side),
        trunk_outer_diam=trunk_outer_diam, membrane=membrane,
        stop_after_trunk_node=stop_after_trunk_node)
