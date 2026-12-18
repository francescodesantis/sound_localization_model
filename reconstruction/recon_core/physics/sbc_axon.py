"""SBC axon template for the NEURON chain (generator `AVCN:SBCaxon`).

One AP of the SBC template cell (SBC_S113 + the synthetic branched axon of
models/avcn/build_sbc_axon.py), grouped into head-frame dipole bins and
convolved with the SBC population's spike times.

Cell and drive: the builder's own decoration and segmentation at params.DT,
37 degC, settled for build_sbc_axon.SETTLE_MS before t = 0 (presettle). One
soma Exp2Syn event at T_STIM_MS carries the three endbulbs at once. The
template is debiased: (volley run) - (same cell, no volley). A spike during the
settle, or a terminal crossing without a volley, raises.

Spike reference: spike_time_ms is the soma NetCon crossing of
params.SOMA_SPIKE_THRESHOLD_MV, the convention of the chain SBC recorder, so a
chain spike at t places the template's soma crossing at t.

Edge partition (Naess et al. 2021 edge grouping; an edge belongs to its child
segment):
  PROXIMAL (-1)  classes not in TEMPLATE_CLASSES: soma, dendrites, AIS. This is
                 the chain's per-cell AVCN:SBC record.
  main_0..K-1    the NeuroMorpho myelinated stub + every sbc_main_* section,
                 in K equal arcs from the AIS end to the contra terminal.
  ipsi_mso, lso  the whole ipsi MSO and LSO branches.
Proximal + all bins == the whole-cell dipole (asserted at build).

Frame: bins are stored in the head frame, placed as the centroid chain SBC
(build_sbc_axon.chain_placement). The build checks that the terminals land on
the atlas targets and that the transits at params.DT match the builder's.

NEURON state: chain_placement deletes every section in the process, so a
missing template is built in a SUBPROCESS (ensure_sbc_template, before the
population exists); write_sbc_records only reads the cache.
"""

import hashlib
import os
import sys
from dataclasses import dataclass, field

import numpy as np

from recon_core.physics.axon_template import (BIN_SUM_RTOL, ProximalDipoleMoment,
                                              fractional_histogram, population_dipole)

_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(os.path.dirname(_HERE))
_AVCN_DIR = os.path.join(_PACKAGE_ROOT, 'models', 'avcn')

#: Bump when the template's content changes in a way the key cannot see.
TEMPLATE_CONTENT_VERSION = 'sbc_axon_v1'

#: Volley time in the template run, ms (as axon_template.T_STIM_MS).
T_STIM_MS = 5.0
#: No-input settle before t = 0, ms: the builder's (its transit and the
#: at_pipeline_dt reference are measured after it).
def _settle_ms():
    return float(_builder().SETTLE_MS)
#: Window around the soma crossing, ms. PRE covers the volley itself (the soma
#: crosses ~0.82 ms after it at params.DT), so the passive EPSP spread into the
#: axon and the AIS-led axon current before the soma crossing are inside it,
#: and a few pre-volley samples (zero after debiasing) are kept. POST covers the
#: last terminal (~1.5 ms after the crossing) and the afterpotential; the energy
#: left outside the window is reported.
PRE_MS = 1.0
POST_MS = 10.0
TSTOP_MS = T_STIM_MS + 3.0 + POST_MS

#: Compartment classes whose edges belong to the template (see the docstring).
TEMPLATE_CLASSES = ('myelinatedaxon', 'node', 'internode', 'arbor')
PROXIMAL = -1
#: Arbor keys (build_sbc_axon.ARBOR_KEYS): a key's transit is the mean crossing
#: over its arbor's boutons, its placement the arbor root.
TERMINAL_KEYS = ('contra', 'ipsi', 'lso', 'll')
_TRANSIT_KEY = {'contra': 'contra_mso_ms', 'ipsi': 'ipsi_mso_ms', 'lso': 'lso_ms', 'll': 'll_ms'}
#: Build checks: terminal node end vs atlas target (um), transit at params.DT vs
#: the builder's at_pipeline_dt (ms).
PLACEMENT_TOL_UM = 2.0
TRANSIT_TOL_MS = 5e-3


def variant_deltas():
    """recon_core.config.sbc_axon.variant_deltas (params SD and N)."""
    from recon_core.config import sbc_axon as _SA
    return _SA.variant_deltas()


def labels(n_bins):
    return tuple(f'main_{k}' for k in range(n_bins)) + ('ipsi_mso', 'lso', 'contra_mso')


@dataclass
class SbcTemplate:
    """One AP of the SBC template cell, template edges only, HEAD frame.

    d              (K+3, 3, T) nA·um, debiased; bins `labels`
    r              (K+3, 3) um, head-frame bin centroids
    spike_sample   sample of d at the soma NetCon crossing
    spike_time_ms  that crossing in template time (spike_sample*dt + remainder)
    stim_sample    last sample of d before the volley (<= it: zero by debiasing)
    p_axon         (3, T) all template edges together
    p_proximal     (3, T) the proximal edges (soma, dendrites, AIS)
    p_whole        (3, T) whole cell, edge form (tree_dipole.whole_cell_dipole)
    p_whole_pos    (3, T) whole cell, sum_k r_k i_k
    terminals_head (4, 3) um, distal ends of the TERMINAL_KEYS arbor root nodes
    """
    d: np.ndarray
    r: np.ndarray
    labels: tuple
    spike_sample: int
    spike_time_ms: float
    dt_ms: float
    side: str
    key: str = ''
    stim_sample: int = -1
    p_axon: np.ndarray = field(default=None, repr=False)
    p_proximal: np.ndarray = field(default=None, repr=False)
    p_whole: np.ndarray = field(default=None, repr=False)
    p_whole_pos: np.ndarray = field(default=None, repr=False)
    terminals_head: np.ndarray = field(default=None, repr=False)
    bin_edges_um: np.ndarray = field(default=None, repr=False)
    info: dict = field(default_factory=dict)


def _params():
    from recon_core.config import params as P
    return P


def _builder():
    for p in (_PACKAGE_ROOT, _AVCN_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
    import build_sbc_axon as B
    return B


def _gb():
    _builder()
    import gbc_biophysics as gb
    return gb


def _hoc_path(side, variant=None):
    from recon_core.config import sbc_axon as SA
    return SA.hoc_path(side, variant=variant)


def _neuron():
    from neuron import h
    from recon_core.utils import paths
    from recon_core.utils.mpi_utils import load_mechanisms, set_temperature
    load_mechanisms(paths.AVCN_MODELS_DIR)
    set_temperature(_params().BODY_TEMPERATURE_C)
    h.load_file('stdrun.hoc')
    return h


# ---------------------------------------------------------------------------
# key and cache
# ---------------------------------------------------------------------------
def template_key(side, n_bins, avcn_dir=None, variant=None):
    """Hash of every input of the template: sbc_axon.content_hash (both hocs,
    every models/avcn .mod, gbc_biophysics / build_sbc_axon / axon_builder),
    the side's hoc text, the plain SBC_S113 hoc and the placement inputs
    (ROTATION_AVCN, SBC_POS_UM, AVCN_AXON_TARGET), DT, temperature, drive,
    v_init, thresholds, window, segmentation and partition rule."""
    from recon_core.config import sbc_axon as SA
    P = _params()
    avcn_dir = SA.AVCN_DIR if avcn_dir is None else avcn_dir
    with open(SA.hoc_path(side, avcn_dir, variant=variant)) as f:
        hoc_text = f.read()
    with open(os.path.join(_AVCN_DIR, 'morphology', 'neuromorpho', 'SBC_S113.hoc')) as f:
        plain = f.read()
    rnd = lambda a: repr(np.round(np.asarray(a, float), 9).tolist())   # noqa: E731
    parts = [TEMPLATE_CONTENT_VERSION, side, str(int(n_bins)), repr(variant), SA.content_hash(avcn_dir),
             hoc_text, plain, rnd(P.ROTATION_AVCN[side]), rnd(P.SBC_POS_UM[side]),
             rnd(P.AVCN_AXON_TARGET[side]), repr(P.DT), repr(P.BODY_TEMPERATURE_C),
             repr(sorted(P.SBC_SYNAPSES['ANF'].items())), repr(P.SBC_ENDBULBS),
             repr(P.SBC_V_INIT), repr(P.SOMA_SPIKE_THRESHOLD_MV),
             repr(P.NODE_SPIKE_THRESHOLD_MV), repr(TEMPLATE_CLASSES), 'nseg=builder',
             repr(P.SBC_AXON_NODE_K_LEAK_S_CM2), repr(_settle_ms()),
             repr((T_STIM_MS, PRE_MS, POST_MS, TSTOP_MS))]
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()[:16]


def template_path(side, n_bins, variant=None):
    from recon_core.utils import paths
    d = os.path.join(paths.ABR_TMP_DIR, 'axon_template')
    os.makedirs(d, exist_ok=True)
    v = '' if variant is None else f'v{int(variant)}_'
    return os.path.join(d, f'template_SBC_{side}_{v}K{int(n_bins)}_'
                           f'{template_key(side, n_bins, variant=variant)}.h5')


_ARRAYS = ('d', 'r', 'p_axon', 'p_proximal', 'p_whole', 'p_whole_pos',
           'terminals_head', 'bin_edges_um')


def _load(path, side):
    import h5py
    with h5py.File(path, 'r') as f:
        info = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in f.attrs.items()}
        return SbcTemplate(
            labels=tuple(x.decode() for x in f['labels'][()]),
            spike_sample=int(f['spike_sample'][()]),
            spike_time_ms=float(f['spike_time_ms'][()]),
            dt_ms=float(f['dt_ms'][()]), side=side, key=str(info.get('key', '')),
            stim_sample=int(f['stim_sample'][()]), info=info,
            **{a: f[a][()] for a in _ARRAYS})


def _save(path, tpl):
    import h5py
    tmp = f'{path}.{os.getpid()}.tmp'
    try:
        with h5py.File(tmp, 'w') as f:
            for a in _ARRAYS:
                f.create_dataset(a, data=getattr(tpl, a))
            f.create_dataset('labels', data=np.array(tpl.labels, dtype='S16'))
            f.create_dataset('terminal_keys', data=np.array(TERMINAL_KEYS, dtype='S8'))
            for a in ('spike_sample', 'spike_time_ms', 'dt_ms', 'stim_sample'):
                f.create_dataset(a, data=getattr(tpl, a))
            f.attrs.update(tpl.info)
            f.attrs.update(units='nA·µm', nucleus='AVCN', generator='SBCaxon',
                           side=tpl.side, frame='head')
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ---------------------------------------------------------------------------
# the cell
# ---------------------------------------------------------------------------
def template_cell(side, tstop=None, variant=None):
    """LFPy cell of the side's SBC template hoc, decorated (decorate_sbc_axon)
    and segmented exactly as the builder (decorate_sbc_axon set_nseg=True:
    d_lambda at 100 Hz on the final cm, decorated again; LFPy leaves nseg
    alone with nsegs_method=None), at params.DT."""
    import LFPy
    from recon_core.config import sbc_axon as SA
    P = _params()
    B = _builder()
    _neuron()
    return LFPy.Cell(morphology=SA.hoc_path(side, variant=variant), passive=False, v_init=P.SBC_V_INIT,
                     dt=P.DT, tstart=0., tstop=P.DT if tstop is None else tstop,
                     nsegs_method=None, custom_fun=[B.decorate_sbc_axon],
                     custom_fun_args=[{'set_nseg': True}])


def _soma(cell, classes):
    secs = [s for s in cell.allseclist]
    names = [s.name() for s in secs]
    per_seg = [s for s in secs for _ in range(s.nseg)]
    soma_segs = np.flatnonzero(np.asarray(classes) == 'soma')
    soma_secs = {per_seg[i].name() for i in soma_segs}
    if len(soma_secs) != 1:
        raise RuntimeError(f'SBC template: expected one soma section, got {sorted(soma_secs)}')
    sec = secs[names.index(soma_secs.pop())]
    # the chain recorder's site (emitter.record_segment_index, select='soma')
    idx = int(soma_segs[len(soma_segs) // 2])
    first = int(np.flatnonzero([s.name() == sec.name() for s in per_seg])[0])
    x = list(sec)[idx - first].x
    return sec, idx, x


def segment_codes(cell, n_bins):
    """Per-segment group code (see the module docstring) of a template cell.

    Returns dict(codes (n_seg,) PROXIMAL / 0..K-1 main / K ipsi / K+1 lso,
    edges (K+1,) arc length from soma(0.5) in um, arc (n_seg,), classes,
    names (per segment section name), terminals {key: section})."""
    from neuron import h
    K = int(n_bins)
    classes = np.asarray(_gb().segment_compartment_classes(cell))
    secs = list(cell.allseclist)
    names = [s.name() for s in secs for _ in range(s.nseg)]
    soma, _, _ = _soma(cell, classes)
    o = soma(0.5)
    sec_class = {}
    i = 0
    for s in secs:
        sec_class[s.name()] = classes[i]
        i += s.nseg
    stubs = [s for s in secs if sec_class[s.name()] == 'myelinatedaxon']
    if len(stubs) != 1:
        raise RuntimeError(f'SBC template: expected one myelinated stub section, '
                           f'got {[s.name() for s in stubs]}')
    by = {s.name(): s for s in secs}
    bouton_key, roots = {}, {}
    for key in TERMINAL_KEYS:
        br0 = by.get(f'sbc_{key}arb_br[0]')
        if br0 is None:                     # a sealed branch end (LSO)
            pre = f'sbc_{key}_node['
            nodes = [s for s in secs if s.name().startswith(pre)]
            if not nodes:
                raise RuntimeError(f'SBC template: no arbor and no {pre}*] for {key}')
            roots[key] = max(nodes, key=lambda s: int(s.name()[len(pre):-1]))
            if len(roots[key].children()):
                raise RuntimeError(f'SBC template: {roots[key].name()} is not a terminal')
            bouton_key[roots[key].name()] = key
            continue
        roots[key] = br0.parentseg().sec
        for s in secs:
            if s.name().startswith(f'sbc_{key}arb_bt['):
                bouton_key[s.name()] = key
    terms = {nm: by[nm] for nm in bouton_key}
    edges = np.linspace(h.distance(o, stubs[0](0.0)), h.distance(o, roots['ll'](1.0)), K + 1)
    codes, arc = [], []
    for s in secs:
        nm, cls = s.name(), sec_class[s.name()]
        if nm.startswith('sbc_') and cls not in ('node', 'internode', 'arbor'):
            raise RuntimeError(f'SBC template: {nm} has class {cls}')
        for seg in s:
            a = h.distance(o, seg)
            arc.append(a)
            if cls not in TEMPLATE_CLASSES:
                codes.append(PROXIMAL)
            elif nm.startswith('sbc_ipsi'):          # ipsi branch + its arbor
                codes.append(K)
            elif nm.startswith('sbc_lso'):           # LSO branch + its arbor
                codes.append(K + 1)
            elif nm.startswith('sbc_contraarb_'):    # the contra MSO arbor
                codes.append(K + 2)
            elif nm.startswith(('sbc_main_', 'sbc_llarb_')) or cls == 'myelinatedaxon':
                codes.append(int(np.clip(np.searchsorted(edges, a, side='right') - 1,
                                         0, K - 1)))
            else:
                raise RuntimeError(f'SBC template: template-class section {nm} '
                                   'is not on a known path')
    return dict(codes=np.asarray(codes), edges=edges, arc=np.asarray(arc),
                classes=classes, names=names, terminals=terms, bouton_key=bouton_key,
                roots=roots)


def _crossings(t, v, thr, t0):
    i = np.flatnonzero((t[1:] >= t0) & (v[:-1] < thr) & (v[1:] >= thr))
    return [float(t[j] + (thr - v[j]) / (v[j + 1] - v[j]) * (t[j + 1] - t[j])) for j in i]


def _simulate(side, n_bins, volley, variant=None):
    """One run, after the builder's settle -> dict(imem, pos (LFPy native, soma
    at 0), parents, t, soma spikes (NetCon; t < 0 = during the settle),
    terminal NetCon spikes (same), terminal V, terminal ends (native), codes)."""
    import LFPy
    from neuron import h
    from recon_core.physics import tree_dipole as td
    from recon_core.physics.population import presettle
    P = _params()
    cell = template_cell(side, TSTOP_MS, variant=variant)
    try:
        sc = segment_codes(cell, n_bins)
        soma, idx, x = _soma(cell, sc['classes'])
        keep = []
        if volley:
            syn = P.SBC_SYNAPSES['ANF']
            s = LFPy.Synapse(cell, idx=idx, syntype='Exp2Syn', tau1=syn['tau1'],
                             tau2=syn['tau2'], e=syn['e'],
                             weight=P.SBC_ENDBULBS * syn['weight'])
            s.set_spike_times(np.array([T_STIM_MS]))
            keep.append(s)
        spk = h.Vector()
        nc = h.NetCon(soma(x)._ref_v, None, sec=soma)
        nc.threshold = P.SOMA_SPIKE_THRESHOLD_MV
        nc.record(spk)
        tspk, tnc = {}, []
        for k, sec in sc['terminals'].items():
            tspk[k] = h.Vector()
            c = h.NetCon(sec(0.5)._ref_v, None, sec=sec)
            c.threshold = P.NODE_SPIKE_THRESHOLD_MV
            c.record(tspk[k])
            tnc.append(c)
        vt = {k: h.Vector().record(sec(0.5)._ref_v) for k, sec in sc['terminals'].items()}
        tv = h.Vector().record(h._ref_t)       # V's own clock (LFPy's tvec can be
        fih = presettle(_settle_ms())          # one sample shorter than a Vector)
        cell.simulate(rec_imem=True)
        fih = None                             # noqa: F841
        t = np.asarray(tv)
        if any(len(v) != len(t) for v in vt.values()):
            raise RuntimeError('SBC template: V and t recordings differ in length')
        pos = np.c_[cell.x.mean(-1), cell.y.mean(-1), cell.z.mean(-1)]
        ends = {}
        for k, sec in sc['roots'].items():
            seg_idx = cell.get_idx(section=sec.name())
            j = int(np.max(seg_idx))
            ends[k] = np.array([cell.x[j, -1], cell.y[j, -1], cell.z[j, -1]])
        out = dict(imem=np.asarray(cell.imem, dtype=np.float64), pos=pos,
                   parents=td.segment_parents(cell), t=t,
                   soma_spikes=np.asarray(list(spk), float),
                   term_spikes={k: np.asarray(list(v), float) for k, v in tspk.items()},
                   v_term={k: np.asarray(v) for k, v in vt.items()},
                   term_end_native=ends, sc=sc,
                   somapos=np.asarray(cell.somapos, float))
        del nc, keep, tnc
        return out
    finally:
        cell.__del__()


# ---------------------------------------------------------------------------
# the template
# ---------------------------------------------------------------------------
def build_sbc_template(side, force=False, variant=None):
    """The SBC axon template of `side` (head frame), cached on disk; see the
    module docstring. K = params.AXON_TEMPLATE_TRUNK_BINS."""
    from neuron import h
    from recon_core.config.head_geometry import sbc_axon_geometry
    from recon_core.physics import tree_dipole as td
    if side not in ('L', 'R'):
        raise ValueError(f'side {side!r}: L or R')
    P = _params()
    K = int(P.AXON_TEMPLATE_TRUNK_BINS)
    path = template_path(side, K, variant)
    if os.path.exists(path) and not force:
        return _load(path, side)

    tag = f'SBC axon template {side}' + ('' if variant is None else f' variant {variant}')
    _neuron()
    # chain_placement deletes every NEURON section in the process (a clean
    # state for the plain SBC_S113): no LFPy cell may be alive here. Leftover
    # hoc-global sections of deleted LFPy cells (a hoc morphology's `create`
    # outlives the cell) are harmless and are deleted with the rest.
    B = _builder()
    pl = B.chain_placement(side)
    R = pl['R_head'] @ pl['R_lfpy']

    runs = {v: _simulate(side, K, v, variant) for v in (True, False)}
    stim, base = runs[True], runs[False]
    if (stim['imem'].shape != base['imem'].shape
            or not np.array_equal(stim['pos'], base['pos'])):
        raise RuntimeError(f'{tag}: volley and baseline runs differ in geometry')
    if np.abs(stim['somapos'] - pl['somapos']).max() > 1e-9:
        raise RuntimeError(f'{tag}: template soma at {stim["somapos"]} != the placement '
                           f'soma {pl["somapos"]} (LFPy frames differ)')
    thr_node = P.NODE_SPIKE_THRESHOLD_MV
    t = stim['t']
    spikes = stim['soma_spikes'][stim['soma_spikes'] >= T_STIM_MS]
    if len(spikes) != 1:
        raise RuntimeError(f'{tag}: {len(spikes)} soma crossings of '
                           f'{P.SOMA_SPIKE_THRESHOLD_MV} mV after the volley; need exactly 1')
    settle = {run: {**{'soma': [x for x in r['soma_spikes'] if x < 0]},
                    **{k: [x for x in v if x < 0] for k, v in r['term_spikes'].items()}}
              for run, r in (('volley', stim), ('no-volley', base))}
    if any(v for d_ in settle.values() for v in d_.values()):
        raise RuntimeError(f'{tag}: spikes during the {_settle_ms()} ms no-input settle '
                           f'(t < 0): {settle}; the template cell has no stable rest '
                           '(build_sbc_axon)')
    if len(base['soma_spikes']):
        raise RuntimeError(f'{tag}: the no-volley baseline run spikes')
    t_spk = float(spikes[0])
    tcross = {k: _crossings(t, v, thr_node, T_STIM_MS) for k, v in stim['v_term'].items()}
    bkey = stim['sc']['bouton_key']
    base_cross = {k: _crossings(base['t'], v, thr_node, 0.0) for k, v in base['v_term'].items()}
    bad = [k for k, c in tcross.items() if len(c) != 1]
    if bad or any(base_cross.values()):
        fmt = lambda d: {k: [round(x, 3) for x in c] for k, c in d.items()}   # noqa: E731
        raise RuntimeError(
            f'{tag}: each terminal must cross {thr_node} mV exactly once after the volley '
            f'and never without it (run 0-{TSTOP_MS} ms, volley {T_STIM_MS} ms, soma '
            f'spike {t_spk:.3f} ms). Volley run: {fmt(tcross)}; no-volley run: '
            f'{fmt(base_cross)}. Crossings without a soma spike are spontaneous '
            'axonal APs: the template cell has no stable rest (build_sbc_axon).')
    transit = {k: float(np.mean([c[0] for b, c in tcross.items() if bkey[b] == k])) - t_spk
               for k in TERMINAL_KEYS}
    ref = (P.SBC_AXON_TRANSIT.get('at_pipeline_dt', {}) if variant is None
           else P.SBC_AXON_TRANSIT['variants'][int(variant)]['at_pipeline_dt'])
    off = {k: transit[k] - ref[_TRANSIT_KEY[k]] for k in TERMINAL_KEYS
           if _TRANSIT_KEY[k] in ref}
    if len(off) != len(TERMINAL_KEYS) or max(abs(v) for v in off.values()) > TRANSIT_TOL_MS:
        raise RuntimeError(f'{tag}: transits at DT {transit} differ from the builder\'s '
                           f'at_pipeline_dt by {off} (> {TRANSIT_TOL_MS} ms): the template '
                           'cell is not the builder\'s cell')
    # placement: terminals on the atlas targets
    g = sbc_axon_geometry(side)
    term_head = np.stack([B.native_to_head(stim['term_end_native'][k], pl)
                          for k in TERMINAL_KEYS])
    tgt = np.stack([g['contra_mso'], g['ipsi_target'], g['lso_target'], g['ll_entry']])
    perr = float(np.linalg.norm(term_head - tgt, axis=1).max())
    if perr > PLACEMENT_TOL_UM:
        raise RuntimeError(f'{tag}: terminals {perr:.2f} um from the atlas targets '
                           f'(> {PLACEMENT_TOL_UM}); placement mismatch')

    resid = max(td.check_charge(stim['imem'][:, 1:]), td.check_charge(base['imem'][:, 1:]))
    sc = stim['sc']
    codes, edges = sc['codes'], sc['edges']
    imem = stim['imem'] - base['imem']
    pos, par = stim['pos'], stim['parents']
    order = td.topological_order(par)
    labs = labels(K)
    groups = {lab: (k,) for k, lab in enumerate(labs)}
    groups['axon'] = tuple(range(K + 3))
    groups['proximal'] = (PROXIMAL,)
    mom, cen, _ = td.group_dipoles(imem, pos, par, codes, groups, order=order)
    d_n = np.stack([mom[l] for l in labs])
    r_n = np.stack([cen[l] for l in labs])
    p_whole_n = td.whole_cell_dipole(imem, pos, par, order)
    scale = np.abs(p_whole_n).max()
    if not np.allclose(d_n.sum(axis=0), mom['axon'], rtol=BIN_SUM_RTOL,
                       atol=BIN_SUM_RTOL * scale):
        raise RuntimeError(f'{tag}: bins do not sum to the template-edge dipole')
    ident = float(np.abs(mom['proximal'] + mom['axon'] - p_whole_n).max() / scale)
    if ident > BIN_SUM_RTOL:
        raise RuntimeError(f'{tag}: proximal + template != whole cell '
                           f'(max rel {ident:.2e} > {BIN_SUM_RTOL:g})')

    # flatness of the settled no-volley run (sample 0 = finitialize, skipped)
    p_base = td.whole_cell_dipole(base['imem'][:, 1:], pos, par, order)
    base_p_range = float(np.abs(p_base - p_base[:, :1]).max() / scale)
    base_v_range = float(max(np.ptp(v[1:]) for v in base['v_term'].values()))

    dt = P.DT
    i_c = int(round(t_spk / dt))
    i0 = i_c - int(round(PRE_MS / dt))
    n_T = int(round((PRE_MS + POST_MS) / dt)) + 1
    if i0 < 0 or i0 + n_T > d_n.shape[2]:
        raise RuntimeError(f'{tag}: window [{i0}, {i0 + n_T}) outside the run; raise TSTOP_MS')
    win = slice(i0, i0 + n_T)
    rot = lambda a: np.einsum('ij,...jt->...it', R, a)          # noqa: E731
    d = rot(d_n[:, :, win])
    p_axon, p_prox = rot(mom['axon'][:, win]), rot(mom['proximal'][:, win])
    p_whole = rot(p_whole_n[:, win])
    p_whole_pos = rot((pos.T @ imem)[:, win])
    r = np.stack([B.native_to_head(x, pl) for x in r_n])

    i_stim = int(np.floor(T_STIM_MS / dt + 1e-9))
    e_all = float((mom['axon'][:, i_stim:] ** 2).sum())
    e_pre = float((mom['axon'][:, i_stim:i0] ** 2).sum()) if i0 > i_stim else 0.0
    e_post = float((mom['axon'][:, i0 + n_T:] ** 2).sum())
    pk = np.linalg.norm(d, axis=1)
    spike_time = t_spk - i0 * dt
    info = dict(key=template_key(side, K, variant=variant), content=TEMPLATE_CONTENT_VERSION,
                hoc=os.path.basename(_hoc_path(side, variant)),
                variant=-1 if variant is None else int(variant),
                partition='proximal = class not in ' + ', '.join(TEMPLATE_CLASSES)
                          + '; stub + sbc_main_* + sbc_llarb_* -> main bins (equal arc '
                            'from the AIS end to the LL arbor root); sbc_ipsi* -> ipsi_mso; '
                            'sbc_lso* -> lso; sbc_contraarb_* -> contra_mso',
                identity_max_rel=ident, charge_residual_nA=resid,
                drive=f'one soma Exp2Syn event, {P.SBC_ENDBULBS} x '
                      f'{P.SBC_SYNAPSES["ANF"]["weight"]} uS',
                t_stim_ms=T_STIM_MS, t_soma_spike_run_ms=t_spk,
                synapse_to_spike_ms=t_spk - T_STIM_MS,
                n_soma_spikes=len(spikes), terminals_reached=len(TERMINAL_KEYS) - len({bkey[b] for b in bad}),
                window_ms=f'[-{PRE_MS}, +{POST_MS}] around the soma crossing',
                energy_before_window=e_pre / e_all, energy_after_window=e_post / e_all,
                placement_err_um=perr, frame='head', settle_ms=_settle_ms(),
                baseline_p_range_rel=base_p_range, baseline_v_term_range_mV=base_v_range,
                peak_axon_nA_um=float(np.linalg.norm(p_axon, axis=0).max()),
                bin_peak_nA_um=pk.max(axis=1),
                bin_peak_ms_after_spike=pk.argmax(axis=1) * dt - spike_time,
                **{f'transit_{_TRANSIT_KEY[k]}': transit[k] for k in TERMINAL_KEYS})
    tpl = SbcTemplate(d=d, r=r, labels=labs, spike_sample=i_c - i0,
                      spike_time_ms=spike_time, dt_ms=dt, side=side, key=info['key'],
                      stim_sample=i_stim - i0, p_axon=p_axon, p_proximal=p_prox,
                      p_whole=p_whole, p_whole_pos=p_whole_pos,
                      terminals_head=term_head, bin_edges_um=edges, info=info)
    _save(path, tpl)
    print(f'{tag}: saved {path}  K={K} T={n_T}; soma crossing {t_spk - T_STIM_MS:.3f} ms '
          f'after the volley; peak |p_axon| {info["peak_axon_nA_um"]:.4g} nA·um; energy '
          f'outside the window {100 * e_pre / e_all:.3g}% before, '
          f'{100 * e_post / e_all:.3g}% after')
    return tpl


# ---------------------------------------------------------------------------
# population
# ---------------------------------------------------------------------------
def population_sbc_axon_dipole(tpl, spike_times_ms, n_t, dt_ms):
    """All SBC spike times (ms, the soma NetCon trains) -> (K+3, 3, n_t) head-
    frame dipoles: p_k(t) = sum_spikes d_k(t - t_spike + spike_time_ms), the
    template's soma crossing placed on each spike, sub-sample timing kept
    (axon_template.fractional_histogram)."""
    if abs(dt_ms - tpl.dt_ms) > 1e-12:
        raise ValueError(f'dt {dt_ms} != template dt {tpl.dt_ms}')
    frac = tpl.spike_time_ms - tpl.spike_sample * tpl.dt_ms
    hist = fractional_histogram(spike_times_ms, n_t, dt_ms, offset_ms=frac)
    return population_dipole(tpl.d, hist, shift_samples=tpl.spike_sample)


# ---------------------------------------------------------------------------
# chain: the per-cell proximal record (AVCN:SBC) on the PLAIN SBC_S113
# ---------------------------------------------------------------------------
#: Compartment class the chain's per-cell AVCN:SBC record drops: the plain
#: SBC_S113's NeuroMorpho myelinated stub, supplied by the template's main_0.
#: The plain cell has no node / internode sections, so "class != stub" is
#: exactly the template's PROXIMAL set ("class not in TEMPLATE_CLASSES").
STUB_CLASS = 'myelinatedaxon'


def proximal_codes(cell):
    """(n_seg,) group code per segment of a cell: PROXIMAL (-1) for every class
    but STUB_CLASS (soma, dendrites, AIS), 0 for the stub. An edge belongs to
    its child segment (tree_dipole), so the edge AIS -> stub is the stub's."""
    classes = np.asarray(_gb().segment_compartment_classes(cell))
    return np.where(classes == STUB_CLASS, 0, PROXIMAL)


class SbcProximalDipoleMoment(ProximalDipoleMoment):
    """Probe: the chain's per-cell AVCN:SBC record, the current dipole moment
    (3, T) nA·um of the PROXIMAL edges of the plain SBC_S113 (proximal_codes:
    soma, dendrites, AIS). The stub beyond the AIS is dropped: the SBC axon
    template (AVCN:SBCaxon, main_0) supplies it and everything distal, so
    nothing is counted twice and nothing is missing (proximal + stub == whole
    cell). Everything else -- transform(imem) zeroing the t = 0 finitialize
    sample before hybridLFPy's decimate, the cached subtree matrix, the edge
    grouping -- is axon_template.ProximalDipoleMoment's; only the segment
    selection differs (_proximal_mask). Own cache: the same morphology must
    not share a matrix with the MSO / LSO selection."""
    _A = {}

    def _proximal_mask(self, cell, names):
        return proximal_codes(cell) == PROXIMAL


# ---------------------------------------------------------------------------
# chain: obtaining the template safely, and the record pair
# ---------------------------------------------------------------------------
def load_sbc_template(side, variant=None):
    """The cached template of `side`; NEVER builds (raises FileNotFoundError).
    The chain reads it after its population run, when building it in-process
    would be unsafe (chain_placement deletes every NEURON section)."""
    if side not in ('L', 'R'):
        raise ValueError(f'side {side!r}: L or R')
    path = template_path(side, int(_params().AXON_TEMPLATE_TRUNK_BINS), variant)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'SBC axon template {side} not in the cache ({path}). It is never '
            'built after a population run: call sbc_axon.ensure_sbc_template'
            f'({side!r}) first (the chain does it on rank 0 before the SBC '
            'population exists).')
    return _load(path, side)


_MPI_ENV_PREFIXES = ('OMPI_', 'PMIX_', 'PRTE_', 'PMI_', 'HYDRA_')


def _ensure_one(side, variant, timeout_s=3600):
    """Make sure the template of `side` is cached; return its path.

    A cached template is left alone. A missing one is built in a SUBPROCESS
    (a fresh interpreter: build_sbc_template there), never in this process:
    build_sbc_axon.chain_placement deletes EVERY NEURON section of the process
    that runs it, which would destroy any cell alive here. The cache location
    (paths.ABR_TMP_DIR) is passed to the child. The child's environment is
    stripped of the MPI launcher's variables, so under mpiexec it initialises
    as a singleton instead of trying to join the parent's job. Raises with the
    child's output if the build fails or leaves no cache file."""
    import subprocess
    from recon_core.utils import paths
    if side not in ('L', 'R'):
        raise ValueError(f'side {side!r}: L or R')
    path = template_path(side, int(_params().AXON_TEMPLATE_TRUNK_BINS), variant)
    if os.path.exists(path):
        return path
    code = ('import sys\n'
            'sys.path.insert(0, sys.argv[1])\n'
            'from recon_core.utils import paths\n'
            'paths.ABR_TMP_DIR = sys.argv[2]\n'
            'from recon_core.physics import sbc_axon\n'
            'sbc_axon.build_sbc_template(sys.argv[3], variant=None if sys.argv[4] == "None" else int(sys.argv[4]))\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith(_MPI_ENV_PREFIXES)}
    print(f'[sbc_axon] SBC axon template {side} missing: building it in a subprocess '
          f'-> {path}', flush=True)
    proc = subprocess.run([sys.executable, '-c', code, _PACKAGE_ROOT, paths.ABR_TMP_DIR,
                           side, repr(variant)], env=env, capture_output=True, text=True,
                          timeout=timeout_s)
    if proc.returncode != 0 or not os.path.exists(path):
        raise RuntimeError(
            f'SBC axon template {side}: the build subprocess failed (exit '
            f'{proc.returncode}, cache file {"present" if os.path.exists(path) else "absent"}'
            f').\n--- stdout (tail)\n{proc.stdout[-2000:]}\n--- stderr (tail)\n'
            f'{proc.stderr[-4000:]}')
    for line in proc.stdout.splitlines():
        if line.startswith('SBC axon template'):
            print(f'[sbc_axon] {line}', flush=True)
    return path


def ensure_sbc_template(side, timeout_s=3600):
    """Nominal template of `side` and every calibre variant's, each built in a
    subprocess if missing (_ensure_one). Returns the nominal path."""
    path = _ensure_one(side, None, timeout_s)
    for m in range(int(_params().SBC_AXON_N_VARIANTS)):
        _ensure_one(side, m, timeout_s)
    return path


# ---------------------------------------------------------------------------
# decoherence: variant of each chain SBC cell, per-target offsets
# ---------------------------------------------------------------------------
#: per-target transit keys of the trains (target label stem -> JSON key)
TRAIN_TRANSIT = {'SBC2MSOc': 'contra_mso_ms', 'SBC2MSOi': 'ipsi_mso_ms', 'SBC2LSO': 'lso_ms'}


def variant_of_cell(i, n_cells, n_total=None):
    """Calibre variant (0..N-1) of chain SBC cell i of an n_cells sample of the
    n_total-cell population, by CF: N equal bands of the tonotopic index; the
    lowest CF gets the thickest variant N-1, the highest CF variant 0."""
    from recon_core.physics.population import post_index
    n = int(_params().SBC_AXON_N_VARIANTS)
    n_total = int(n_cells if n_total is None else n_total)
    t = post_index(int(i), int(n_cells), n_total)
    return n - 1 - min(t * n // n_total, n - 1)


def variant_assignment(n_cells, n_total=None):
    return np.array([variant_of_cell(i, n_cells, n_total) for i in range(int(n_cells))],
                    dtype=int)


def variant_transits():
    """{JSON transit key: (N,) dt-1-us transits of the variants}."""
    V = _params().SBC_AXON_TRANSIT['variants']
    return {k: np.array([v[k] for v in V], float) for k in TRAIN_TRANSIT.values()}


def variant_offsets():
    """{train label stem: (N,) transit_m - mean over variants} (ms): the shift of
    a cell's soma spikes in that target's train; the chain delay carries the
    mean (NEURON_chain.params)."""
    tr = variant_transits()
    return {lab: tr[k] - tr[k].mean() for lab, k in TRAIN_TRANSIT.items()}



def write_sbc_records(stem, cond_label, side, p_head, r_dipole, spike_times_by_cell,
                      n_total, n_cells, settle_ms, condition='binaural', directory=None):
    """Both chain records of one SBC population run: AVCN:SBC (the proximal
    moment p_head (3, T) at r_dipole) and AVCN:SBCaxon (the template, K+3 bins
    at their head-frame centroids, convolved with every cell's soma spikes).
    Returns (proximal path, axon path).

    spike_times_by_cell  per simulated cell, its soma spike times (ms): the
                         chain recorder's NetCon crossings, the same trains the
                         SBC_{side} GDF holds; len must be n_cells.
    settle_ms            the population's settle window, blanked in the axon
                         record too (as axon_template.axon_record).

    The template is only READ (load_sbc_template): it must be in the cache
    (ensure_sbc_template, before the population). The axon record is COMPUTED
    first, so a failure writes neither half; then the axon record is written
    and the proximal one last, both with one new run_id and sbc_axon_model =
    params.SBC_AXON_MODEL_VERSION (io_utils.unpaired_runs and
    io_utils.sbc_axon_model_current refuse anything else). Rank 0 only."""
    from recon_core.utils import io_utils
    P = _params()
    if len(spike_times_by_cell) != n_cells:
        raise ValueError(f'{len(spike_times_by_cell)} spike lists for {n_cells} cells')
    p_head = np.asarray(p_head, dtype=float)
    if p_head.ndim != 2 or p_head.shape[0] != 3:
        raise ValueError(f'proximal p_head {p_head.shape}: expected (3, T)')
    n_t = p_head.shape[-1]
    tpl = load_sbc_template(side)
    assign = variant_assignment(n_cells, n_total)
    p_axon, keys, times_all = 0.0, [], []
    for m in range(int(P.SBC_AXON_N_VARIANTS)):
        tm = [np.asarray(t, dtype=float).ravel() for t, a in zip(spike_times_by_cell, assign)
              if a == m]
        tm = np.concatenate(tm) if tm else np.empty(0)
        tpl_m = load_sbc_template(side, m)
        p_axon = p_axon + population_sbc_axon_dipole(tpl_m, tm, n_t, P.DT)
        keys.append(tpl_m.key)
        times_all.append(tm)
    times = np.concatenate(times_all) if times_all else np.empty(0)
    # bins at the nominal template's centroids: the variants share geometry
    p_axon[:, :, :int(round(settle_ms / P.DT))] = 0.0
    run_id = io_utils.new_run_id()
    tag = dict(run_id=run_id, sbc_axon_model=P.SBC_AXON_MODEL_VERSION)
    axon_path = io_utils.save_dipole_record(
        stem, cond_label, 'AVCN', 'SBCaxon', side, p_axon, tpl.r, n_total, n_cells,
        P.SRATE, condition=condition, directory=directory, labels=tpl.labels,
        n_spikes=int(times.size), template_key=tpl.key + ':' + ','.join(keys), **tag)
    prox_path = io_utils.save_dipole_record(
        stem, cond_label, 'AVCN', 'SBC', side, p_head, r_dipole, n_total, n_cells,
        P.SRATE, condition=condition, directory=directory,
        partition=f'proximal: compartment class != {STUB_CLASS} (soma, dendrites, '
                  'AIS); the stub is in AVCN:SBCaxon main_0', **tag)
    return prox_path, axon_path
