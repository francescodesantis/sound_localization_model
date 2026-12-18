"""
Generate the MNTB principal-cell morphologies used by every pipeline (LFP,
NEST-driven ABR, NEURON chain): soma + dendrites + AIS plus a myelinated axon
with one main branch to the ipsilateral LSO and one collateral to the MSO, then
measure the soma -> terminal transit times (reference constants; the
NEST-driven pipeline uses NEST's delays, the chain carries the AP in NEURON).

    mntb_model_right.hoc     right cell
    mntb_model_left.hoc      left cell = right cell with model z negated
    mntb_axon_transit.json   measured soma -> MSO / LSO terminal transit (ms)

Why two files: ROTATION_MNTB['L'] = S ROTATION_MNTB['R'] diag(1, 1, -1) (S =
mid-sagittal mirror). LFPy can only rotate, so the mirror image needs a mirrored
morphology: the left hoc is the right one with model z negated.

Topology and geometry:

  route        ONE main axon to the ipsilateral LSO; the MSO receives
               collaterals of it          Kuwabara & Zook 1991, 1992; Smith 1998
  main axon    straight atlas chord MNTB -> LSO        head_geometry
  MSO branch   from the chord point nearest the MSO centroid, straight to it,
               on EVERY cell (simplification: Smith 1998 found it in 3 of 6
               cat cells, Kuwabara & Zook in about half)
  hillock      passive, soma -> AIS start 8.3 um past the soma surface (HF 10.4 /
               LF 6.2 um, midpoint); 2 um wide (Kim 2019 model geometry)
  AIS          17.5 um (HF 15.1 / LF 19.9, midpoint), 0.60 um wide
               (beta4-spectrin, P20 mouse)                    Kim et al. 2019
  myelin       starts where the AIS ends
  ends         sealed; no terminal arbors

Calibre. Spangler et al. 1985 measured cat MNTB fibres (with myelin) just
lateral to the MSO: mode 5.5 um, against 9.5 um for the GBC fibres in the same
cats. That ratio is applied to the GBC fibre (axon_builder.FIBER_OUTER_DIAM,
Spangler's 9.5 um):

  distal main  (branch point -> LSO)   outer 5.5 um, g 0.65 -> core 3.575 um
  proximal     (myelin start -> branch point; Smith 1998: thicker before the
               first collaterals, 4-6 um, than the major collaterals, 3-4.5 um)
               core = 3.575 x 5.0/3.75 = 4.77 um
  AIS          0.60 um (Kim et al. 2019 Front Cell Neurosci 13:456, mouse). Rat
               MNTB axons are 1.3 um (Dodson et al. 2002 Fig. 7D).
  MSO branch   core = 3.575 x 2.25/3.75 = 2.15 um (Smith 1998 secondary
               branches 1.5-3 um against major collaterals 3-4.5 um)

Internode length and node diameter follow the GBC recipe's ratios to the core
(L/d = 40.5, node/core = 0.308); node length 1 um. Smith's diameters are
axoplasm, Spangler's include the myelin; both are light-microscope measurements
on fixed tissue.

Biophysics. Kv1, Kv3 and the soma/AIS Na are Wang et al. 1998 J Physiol
509:183 (ILT, IHT, INa; ModelDB 3454); Ih has the ih_mntb kinetics. Kv1/Kv3
Q10s are unsourced. Na (nawang.mod): ModelDB 3454 nach.mod, whose kbm =
6.930852 /ms corrects the paper's 0.0381 ("typo in paper", personal
communication from L. Kaczmarek); ENa = 50 mV. Wang fitted at 20-22 degC with no
temperature scaling; here q10 = 3.0 from 21 degC (unsourced, matches Kv1). The
nodes keep namntb: Wang's model is somatic, and at the nodes it would cut the
transit to 0.073 ms (MSO) / 0.098 ms (LSO), which no MNTB measurement supports.
Distribution (Dodson et al. 2002 J Neurosci 22:6953; Kim et al. 2019):

  Kv1           soma + AIS, KV1_TOTAL_NS split half and half (Dodson: I_LTS
                (Kv1.1/1.2, AIS) ~ I_LTR (Kv1.1/1.6, soma))
  Kv3           soma only (Kim 2019 model)
  dendrites     leak + Ih only
  hillock       passive (Kim 2019 model)
  soma, AIS     nawang SOMA_NA / AIS_NA; AIS + Kv1

Densities:
  KV1_TOTAL_NS  90 nS. Wang 1998 report rat I_LT > 1 nA at -20 mV (Brew &
                Forsythe 1995); l*r(-20 mV) = 0.257 and V - E_K = 57 mV give
                > 68 nS. 90 nS -> 1.32 nA, the smallest grid value that fires
                1-3 spikes to DC (Roberts 2014); below it the cell is tonic.
  KV3_SOMA      0.012 S/cm2. Wang 1998: total K > 15 nA at +60 mV, 36.1% left
                in 1 mM TEA -> I_HT >= 9.6 nA -> >= 0.0075 S/cm2 here.
  Ih            fitted (x1.65, soma / dendrite ratio kept) to the Roberts et
                al. 2014 sag ratio 0.70 +- 0.04.

cm and g_pas are those NEST's C_m / g_L give over the somatodendritic cell (soma,
dendrites, AIS, 100 um stub); the axon's area is not included. The axon:

  node          namntb 0.4 S/cm2 (Lehnert et al. 2014 Table 2) + leak 1x soma;
                no K channel (none sourced for MNTB nodes)
  internode     passive, leak 1e-3 x soma, cm from the lamella count
                (gbc_biophysics.myelin_cm of each segment's own fibre)
  Ra            100 ohm.cm on nodes and internodes (Lehnert 2014)

  CV is set by node Na and Ra, not by the calibre: the GBC's node Na (1.2 S/cm2)
  and Ra 70 give 64-71 m/s, ~2x the Hursh 6 m/s per um of fibre.

Transit: one right cell at TRANSIT_DT = 1 us (at the pipeline DT backward Euler
inflates a node-to-node delay << DT) and body temperature, driven by one calyx
EPSG at the params weight: interpolated NODE_SPIKE_THRESHOLD_MV crossings at the
soma and at each terminal node. The JSON records a hash of both hocs, every .mod
the cell loads and the drive; recon_core.config.mntb_axon.load_transit refuses a
stale file.

Usage:
  python reconstruction/models/mntb/build_mntb_axon.py
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(os.path.dirname(HERE))
AVCN_DIR = os.path.join(PACKAGE_ROOT, 'models', 'avcn')
for _p in (PACKAGE_ROOT, AVCN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from recon_core.config.head_geometry import MNTB_AXON_GEOMETRY   # noqa: E402
from recon_core.config.mntb_axon import (                         # noqa: E402,F401
    BUILDING_ENV, HOC, TRANSIT_JSON, content_hash)

# --- sources ----------------------------------------------------------------
SPANGLER_MNTB_FIBRE_MODE_UM = 5.5    # Spangler, Warr & Henkel 1985, Fig. 11
SPANGLER_GBC_FIBRE_MODE_UM = 9.5     # idem, GBC fibres of the same cats
SMITH_MAIN_AXON_UM = (4.0, 6.0)      # Smith, Joris & Yin 1998, before collaterals
SMITH_MAJOR_COLLATERAL_UM = (3.0, 4.5)
SMITH_SECONDARY_BRANCH_UM = (1.5, 3.0)
KIM_AIS_DIST_UM = (10.4, 6.2)        # Kim et al. 2019, soma surface -> AIS, HF / LF
KIM_AIS_LEN_UM = (15.1, 19.9)        # idem, AIS length, HF / LF
KIM_AIS_DIAM_UM = 0.60               # idem, beta4-spectrin width
KIM_HILLOCK_DIAM_UM = 2.0            # Kim 2019 model geometry (not measured)

# --- GBC recipe (ratios to the GBC fibre; axon_builder / gbc_biophysics) -----------
import gbc_biophysics as _gb                                      # noqa: E402
import axon_builder as _ab                                        # noqa: E402

# The GBC fibre is Spangler's 9.5 um mode, so DISTAL_OUTER below is Spangler's
# MNTB mode, 5.5 um, directly.
G_RATIO = _ab.G_RATIO
NODE_LEN = _ab.NODE_LEN
GBC_CORE = _ab.G_RATIO * _ab.FIBER_OUTER_DIAM
L_OVER_D = _ab.INTERNODE_LEN_TRACT / GBC_CORE
NODE_OVER_CORE = _ab.NODE_DIAM_TRACT / GBC_CORE
def _mid(r):
    return 0.5 * (r[0] + r[1])


DISTAL_OUTER = _ab.FIBER_OUTER_DIAM * SPANGLER_MNTB_FIBRE_MODE_UM / SPANGLER_GBC_FIBRE_MODE_UM
DISTAL_CORE = G_RATIO * DISTAL_OUTER
PROXIMAL_CORE = DISTAL_CORE * _mid(SMITH_MAIN_AXON_UM) / _mid(SMITH_MAJOR_COLLATERAL_UM)
BRANCH_CORE = DISTAL_CORE * _mid(SMITH_SECONDARY_BRANCH_UM) / _mid(SMITH_MAJOR_COLLATERAL_UM)
SOMA_DIAM = SOMA_LEN = 20.0          # um, the hand-written cell (cylinder along z)
AIS_DIAM = KIM_AIS_DIAM_UM
AIS_LEN = _mid(KIM_AIS_LEN_UM)
HILLOCK_DIAM = KIM_HILLOCK_DIAM_UM


def _soma_exit(u):
    """Distance from the soma centre to its surface along unit vector u."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    perp = np.hypot(u[0], u[1])
    return min(0.5 * SOMA_DIAM / perp if perp else np.inf,
               0.5 * SOMA_LEN / abs(u[2]) if u[2] else np.inf)


SOMA_EXIT_UM = _soma_exit(MNTB_AXON_GEOMETRY['R']['main_dir_model'])
assert abs(SOMA_EXIT_UM - _soma_exit(MNTB_AXON_GEOMETRY['L']['main_dir_model'])) < 1e-9
HILLOCK_END_UM = SOMA_EXIT_UM + _mid(KIM_AIS_DIST_UM)   # from the soma centre
MYELIN_START_UM = HILLOCK_END_UM + AIS_LEN

# --- membrane (hand-written cell) ---------------------------------------------
CM = 0.636
G_PAS = 0.0003028
E_PAS = -70.0
RA = 150.0
ENA = 55.0          # nodes (namntb)
ENA_WANG = 50.0     # soma + AIS (nawang; Wang 1998: 50 - V)
EK = -77.0
SOMA_NA = 0.12
AIS_NA = 0.40

# --- K and Ih (see the docstring) ---------------------------------------------
KV1_TOTAL_NS = 90.0
KV3_SOMA = 0.012                   # S/cm2
IH_SOMA = 0.000363                 # S/cm2, fitted to Roberts 2014 sag
IH_DEND = 0.000132
SOMA_AREA_UM2 = np.pi * SOMA_DIAM * SOMA_LEN
AIS_AREA_UM2 = np.pi * AIS_DIAM * AIS_LEN
# half the total on each (nS / um2 -> S/cm2: 1e-9 / 1e-8 = 0.1)
KV1_SOMA = 0.1 * 0.5 * KV1_TOTAL_NS / SOMA_AREA_UM2
KV1_AIS = 0.1 * 0.5 * KV1_TOTAL_NS / AIS_AREA_UM2

# --- axon membrane (GBC rule) ------------------------------------------------
RA_AXON = 100.0                    # Lehnert 2014
NODE_NA = 0.4                      # S/cm2, Lehnert 2014 Table 2
NODE_LEAK_X = _gb.SCALE['leak']['node']
INTERNODE_LEAK_X = _gb.SCALE['leak']['internode']


def myelin_cm(outer_diam_um, g_ratio=G_RATIO):
    """gbc_biophysics.myelin_cm: lamella membranes (0.9 uF/cm2 each) in series."""
    return _gb.myelin_cm(outer_diam_um, g_ratio)


SEGMENTS = {
    name: dict(core=core, outer=core / G_RATIO, internode=core * L_OVER_D,
               node_diam=core * NODE_OVER_CORE, cm_myelin=myelin_cm(core / G_RATIO))
    for name, core in (('proximal', PROXIMAL_CORE), ('distal', DISTAL_CORE),
                       ('branch', BRANCH_CORE))
}


def _nseg(length, diam, cm, ra):
    """NEURON d_lambda rule at 100 Hz (0.1 lambda_f)."""
    lam = 1e5 * np.sqrt(diam / (4 * np.pi * 100.0 * ra * cm))
    return int((length / (0.1 * lam) + 0.9) / 2) * 2 + 1


def _units(span, seg):
    """Internode + node units laying `span` µm with the segment's nominal
    internode; the last node ends exactly at the span end."""
    n = max(1, int(round(span / (seg['internode'] + NODE_LEN))))
    return n, span / n - NODE_LEN


def layout(side='R'):
    """Sections in build order: dicts with name, parent, p0, p1, diam, kind,
    seg (segment class or None)."""
    g = MNTB_AXON_GEOMETRY[side]
    u = np.asarray(g['main_dir_model'], float)
    b = np.asarray(g['branch_dir_model'], float)
    secs = [dict(name='hillock', parent='soma(0.5)', p0=0 * u, p1=HILLOCK_END_UM * u,
                 diam=HILLOCK_DIAM, kind='hillock', seg=None),
            dict(name='ais', parent='hillock(1)', p0=HILLOCK_END_UM * u,
                 p1=MYELIN_START_UM * u, diam=AIS_DIAM, kind='ais', seg=None)]
    pos, parent, k = MYELIN_START_UM, 'ais(1)', 0

    def run(span, seg, origin, direction, start, parent, prefix, k0):
        n, lint = _units(span, SEGMENTS[seg])
        s, k = start, k0
        for _ in range(n):
            for kind, length in (('internode', lint), ('node', NODE_LEN)):
                nm = f'{prefix}{kind}[{k}]'
                diam = (SEGMENTS[seg]['core'] if kind == 'internode'
                        else SEGMENTS[seg]['node_diam'])
                secs.append(dict(name=nm, parent=parent,
                                 p0=origin + s * direction,
                                 p1=origin + (s + length) * direction,
                                 diam=diam, kind=kind, seg=seg))
                parent, s = f'{nm}(1)', s + length
            k += 1
        return parent, k

    parent, k = run(g['branch_point_um'] - pos, 'proximal', 0 * u, u, pos,
                    parent, '', 0)
    branch_parent = parent
    parent, k = run(g['lso_chord_um'] - g['branch_point_um'], 'distal', 0 * u, u,
                    g['branch_point_um'], parent, '', k)
    run(g['mso_branch_um'], 'branch', g['branch_point_um'] * u, b, 0.0,
        branch_parent, 'mso_', 0)
    return secs


def terminals(side='R'):
    """(lso_terminal_node, mso_terminal_node, branch_node) section names."""
    secs = layout(side)
    main = [s['name'] for s in secs if s['kind'] == 'node' and not s['name'].startswith('mso_')]
    mso = [s['name'] for s in secs if s['kind'] == 'node' and s['name'].startswith('mso_')]
    first_branch = next(s for s in secs if s['name'].startswith('mso_'))
    return main[-1], mso[-1], first_branch['parent'][:-3]


# --- hoc text -----------------------------------------------------------------
SOMA_DEND = '''soma {{
    nseg = 1
    Ra   = 150
    cm   = 0.636
    insert pas
    g_pas = 0.0003028
    e_pas = -70.0
    insert klt_mntb
    gbar_klt_mntb = {kv1:.6g}
    insert kht_mntb
    gbar_kht_mntb = {kv3:.6g}
    insert ih_mntb
    gbar_ih_mntb = {ih_soma:.6g}
    insert nawang
    gbar_nawang = {na:.6g}
    ena = {ena:g}
    ek  = -77.0
    pt3dadd(0, 0, {zm10}, 20)
    pt3dadd(0, 0, {zp10}, 20)
}}

// Primary-dendrite branch A  (+z, splayed +x, 60 um, dia 3 um)
//   60 um includes the two ~10 um distal tufts. Both branches leave the same pole.
dend_A {{
    nseg = 5
    Ra   = 150
    cm   = 0.636
    insert pas
    g_pas = 0.0003028
    e_pas = -70.0
    insert ih_mntb
    gbar_ih_mntb = {ih_dend:.6g}
    pt3dadd(0, 0, {zp10}, 3)
    pt3dadd(20, 0, {zp666}, 3)
}}

// Primary-dendrite branch B  (+z, splayed -x, 60 um, dia 3 um)
dend_B {{
    nseg = 5
    Ra   = 150
    cm   = 0.636
    insert pas
    g_pas = 0.0003028
    e_pas = -70.0
    insert ih_mntb
    gbar_ih_mntb = {ih_dend:.6g}
    pt3dadd(0, 0, {zp10}, 3)
    pt3dadd(-20, 0, {zp666}, 3)
}}
'''


def _fmt(v):
    return f'{v:.4f}'


def _mech_lines(ch):
    out = []
    for m, gbar in ch.items():
        out += [f'    insert {m}', f'    gbar_{m} = {gbar:.6g}']
    return out


def _section_body(s):
    kind = s['kind']
    ra = RA_AXON if kind in ('node', 'internode') else RA
    if kind == 'internode':
        cm = SEGMENTS[s['seg']]['cm_myelin']
        g = G_PAS * INTERNODE_LEAK_X
        ch = {}
    elif kind == 'node':
        cm, g = CM, G_PAS * NODE_LEAK_X
        ch = dict(namntb=NODE_NA)
    elif kind == 'ais':
        cm, g, ch = CM, G_PAS, dict(nawang=AIS_NA, klt_mntb=KV1_AIS)
    else:                                   # hillock: passive (Kim 2019)
        cm, g, ch = CM, G_PAS, {}
    length = float(np.linalg.norm(s['p1'] - s['p0']))
    lines = [f'    nseg = {_nseg(length, s["diam"], cm, ra)}', f'    Ra   = {ra:g}',
             f'    cm   = {cm:.6g}', '    insert pas', f'    g_pas = {g:.6g}',
             f'    e_pas = {E_PAS:g}']
    lines += _mech_lines(ch)
    if 'namntb' in ch:
        lines.append(f'    ena = {ENA:g}')
    if 'nawang' in ch:
        lines.append(f'    ena = {ENA_WANG:g}')
    if any(m.startswith(('kht', 'klt')) for m in ch):
        lines.append(f'    ek = {EK:g}')
    for p in (s['p0'], s['p1']):
        lines.append(f'    pt3dadd({_fmt(p[0])}, {_fmt(p[1])}, {_fmt(p[2])}, {s["diam"]:.4f})')
    return lines


def _header(side):
    g = MNTB_AXON_GEOMETRY[side]
    lso, mso, br = terminals(side)
    rows = '\n'.join(
        f'//   {k:8s} core {v["core"]:.2f} um, outer {v["outer"]:.2f} um, internode '
        f'{v["internode"]:.1f} um, node {v["node_diam"]:.2f} um, myelin cm {v["cm_myelin"]:.5f}'
        for k, v in SEGMENTS.items())
    return f'''// MNTB principal cell, {'RIGHT' if side == 'R' else 'LEFT (model z mirrored)'} side.
// GENERATED by models/mntb/build_mntb_axon.py -- do not edit; the sources and
// every value are documented there.
//
// soma 20 um, two 60 um dendrites (+z on the right cell), passive hillock to
// {HILLOCK_END_UM:.2f} um ({HILLOCK_DIAM:g} um), AIS to {MYELIN_START_UM:.2f} um ({AIS_DIAM:g} um), then a myelinated axon:
//   main axon to the LSO   {g["lso_chord_um"]:.1f} um (straight chord), terminal {lso}
//   MSO collateral         {g["mso_branch_um"]:.1f} um from {br} at {g["branch_point_um"]:.1f} um, terminal {mso}
{rows}
//
// Channels: soma/AIS Na nawang, klt_mntb, kht_mntb = Wang et al. 1998 (37 degC);
// ih_mntb; nodes namntb + leak. Kv1 {KV1_TOTAL_NS:g} nS split soma / AIS, Kv3 soma only. cm 0.636 / g_pas
// 0.0003028 from the NEST C_m / g_L over the 2026-10 cell (axon area excluded).
'''


def hoc_text(side='R'):
    secs = layout(side)
    zs = -1.0 if side == 'L' else 1.0     # axon dirs are already mirrored
    names = ['soma', 'dend_A', 'dend_B'] + [s['name'] for s in secs]
    arrays, scalars = {}, []
    for nm in names:
        if '[' in nm:
            base, idx = nm[:-1].split('[')
            arrays[base] = max(arrays.get(base, 0), int(idx) + 1)
        else:
            scalars.append(nm)
    out = [_header(side),
           'create ' + ', '.join(scalars + [f'{b}[{n}]' for b, n in arrays.items()]),
           '', 'objref Node_of_Ranvier, Internode',
           'Node_of_Ranvier = new SectionList()', 'Internode = new SectionList()', '',
           'access soma', '',
           SOMA_DEND.format(zm10=_fmt(-10 * zs), zp10=_fmt(10 * zs), zp666=_fmt(66.6 * zs),
                            kv1=KV1_SOMA, kv3=KV3_SOMA, ih_soma=IH_SOMA, ih_dend=IH_DEND,
                            na=SOMA_NA, ena=ENA_WANG)]
    for s in secs:
        out.append(f'{s["name"]} {{')
        out += _section_body(s)
        if s['kind'] == 'node':
            out.append('    Node_of_Ranvier.append()')
        elif s['kind'] == 'internode':
            out.append('    Internode.append()')
        out += ['}', '']
    out += ['connect dend_A(0), soma(1)', 'connect dend_B(0), soma(1)']
    out += [f'connect {s["name"]}(0), {s["parent"]}' for s in secs]
    return '\n'.join(out) + '\n'


def write_hocs():
    paths = {}
    for side in ('R', 'L'):
        p = os.path.join(HERE, HOC[side])
        with open(p, 'w') as f:
            f.write(hoc_text(side))
        paths[side] = p
    return paths


# --- transit --------------------------------------------------------------------
MOD_DIRS = (HERE,)                   # nawang, namntb, klt/kht/ih_mntb


def _crossing(t, v, thr, t_after=0.0):
    i = np.where((v[:-1] < thr) & (v[1:] >= thr) & (t[:-1] >= t_after))[0]
    if len(i) == 0:
        return None
    i = i[0]
    return float(t[i] + (thr - v[i]) * (t[i + 1] - t[i]) / (v[i + 1] - v[i]))


TRANSIT_DT = 0.001                 # ms


def measure_transit(side='R', verbose=True, dt=TRANSIT_DT):
    """Simulate one cell; return the transit dict (ms) and the per-node first
    crossing times (for the propagation gate)."""
    import neuron
    from neuron import h
    from recon_core.config import params as P
    for d in MOD_DIRS:
        try:
            neuron.load_mechanisms(d)
        except RuntimeError:
            pass
    h.load_file('stdrun.hoc')
    h.load_file(os.path.join(HERE, HOC[side]))
    h.celsius = P.BODY_TEMPERATURE_C
    h.dt = dt
    syn_p = P.MNTB_SYNAPSES['GBC']
    syn = h.Exp2Syn(h.soma(0.5))
    syn.tau1, syn.tau2, syn.e = syn_p['tau1'], syn_p['tau2'], syn_p['e']
    ns = h.NetStim()
    ns.number, ns.start = 1, 5.0
    nc = h.NetCon(ns, syn)
    nc.weight[0] = syn_p['weight']
    thr = P.NODE_SPIKE_THRESHOLD_MV
    rec_t = h.Vector().record(h._ref_t)
    secs = [h.soma] + [s for s in h.allsec() if s.name() != 'soma']
    recs = {s.name(): h.Vector().record(s(1.0 if s.name() != 'soma' else 0.5)._ref_v)
            for s in secs}
    h.finitialize(P.MNTB_V_INIT)
    h.continuerun(15.0)
    t = np.array(rec_t)
    cross = {nm: _crossing(t, np.array(v), thr, ns.start) for nm, v in recs.items()}
    lso, mso, _br = terminals(side)
    t0 = cross['soma']
    if t0 is None or cross[lso] is None or cross[mso] is None:
        raise RuntimeError(f'MNTB axon: no spike at soma/terminal ({t0}, '
                           f'{cross[lso]}, {cross[mso]}); weight {syn_p["weight"]} uS')
    out = {'mso_ms': cross[mso] - t0, 'lso_ms': cross[lso] - t0}
    if verbose:
        print(f'[transit {side}] soma -> MSO terminal {out["mso_ms"]:.4f} ms, '
              f'-> LSO terminal {out["lso_ms"]:.4f} ms (dt {h.dt}, {h.celsius} degC)')
    drive = {'weight_uS': syn_p['weight'], 'tau1': syn_p['tau1'], 'tau2': syn_p['tau2'],
             'e': syn_p['e'], 'dt': dt, 'celsius': P.BODY_TEMPERATURE_C,
             'v_init': P.MNTB_V_INIT, 'threshold_mV': thr}
    return out, drive, cross


def P_DT():
    from recon_core.config import params as P
    return P.DT


def write_transit():
    out, drive, _ = measure_transit('R')
    at_dt, _, _ = measure_transit('R', dt=P_DT())
    out.update({'at_pipeline_dt': at_dt,'drive': drive, 'hash': content_hash(),
                'generator': 'models/mntb/build_mntb_axon.py'})
    p = os.path.join(HERE, TRANSIT_JSON)
    with open(p, 'w') as f:
        json.dump(out, f, indent=2)
    return p


if __name__ == '__main__':
    os.environ[BUILDING_ENV] = '1'      # params must not refuse the stale file
    for side, p in write_hocs().items():
        print(f'wrote {p}')
    for k, v in SEGMENTS.items():
        print(f'  {k:8s} core {v["core"]:.3f} outer {v["outer"]:.3f} internode '
              f'{v["internode"]:.1f} node {v["node_diam"]:.3f} cm_myelin {v["cm_myelin"]:.5f}')
    print(f'wrote {write_transit()}')
