"""Population dipoles from a unitary template: spike histogram * one-AP response.

Two users:

* the auditory nerve (main_abr_anf.py): every fibre shares one morphology, so
  the population is the one-fibre template convolved with the spike histogram
  (`spike_histogram`, `population_dipole`);
* the MSO / LSO lateral-lemniscus axon. Each cell is simulated as a CUT cell:
  soma -> proximal axon -> taper -> trunk stub to trunk_node[CUT_TRUNK_NODE],
  sealed. The stub is electrical only: it makes trunk_node[0] spike as in the
  full cell. Every cell's own record is the PROXIMAL group (ProximalDipoleMoment:
  edges up to the taper's end). Everything distal is the TEMPLATE: one FULL cell
  per (nucleus, side, route), simulated once, whose edges beyond the taper are
  convolved with the population's spike times (`build_axon_template`,
  `population_axon_dipole`).

The split is at the taper's end, not at the cut, because at a sealed end the
axial current must vanish, so the cut cell's own stub dipole is not the full
cell's (split at the taper: cut vs full differ by 12-17 nA·um against a
proximal group of 272-454).

Template mechanics:

* Edges beyond the taper's end only, Naess et al. 2021 edge grouping
  (tree_dipole): K trunk bins by arc length + 'dnll' (collateral + arbor) +
  'ic' (IC arbor), each at its own centroid. Proximal + template groups equal
  the full cell's whole-cell dipole (asserted at build).
* Debiased: (run with the volley) - (same cell, no volley).
* Registered at SPIKE_NODE = trunk_node[0], an interior node (the sealed cut
  node fires early); the cut cells' spikes are read at the same node, so a
  spike at t places the template's crossing at t.
* Drive: a suprathreshold volley of NEST-weight SBC Exp2Syn events on the
  dendrites; exactly one AP reaching every IC-arbor ending, else it raises.

The template is in the MODEL frame of (nucleus, side), relative to the soma;
`to_head` places it as the pipelines place the nucleus. `write_nucleus_records`
writes the `<NUC>__axon__<side>` record with the proximal one and a shared
run_id, for the NEST-driven ABR and the chain alike.

The proximal record passes through hybridLFPy's decimate (zero-phase low-pass at
15.4 kHz) and a float32 cast; the template does not. Both are far above the ABR
band.
"""

import hashlib
import os
import sys
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Population: convolve the template with the spike histogram
# ---------------------------------------------------------------------------
# All fibres share one morphology and trajectory, so their spikes are summed
# into one histogram before convolving with the template.
def spike_histogram(gdf_path, n_t, dt_ms):
    """All fibres' spikes -> one (n_t,) count histogram at the pipeline's DT."""
    arr = np.loadtxt(gdf_path)
    if arr.size == 0:
        return np.zeros(n_t)
    times = np.atleast_2d(arr)[:, 1]
    idx = np.round(times / dt_ms).astype(int)
    idx = idx[(idx >= 0) & (idx < n_t)]
    hist = np.zeros(n_t)
    np.add.at(hist, idx, 1.0)
    return hist


def population_dipole(d, hist, shift_samples=0):
    """(K,3,T_ap) template * (T,) histogram -> (K,3,T) population dipole.

    shift_samples registers the template that many samples earlier relative to
    the histogram tick; responses that would fall before t = 0 are dropped.
    """
    n_t = len(hist)
    n_pad = n_t + d.shape[2]
    out = np.zeros((d.shape[0], 3, n_t))
    H = np.fft.rfft(hist, n=n_pad)
    for k in range(d.shape[0]):
        for c in range(3):
            D = np.fft.rfft(d[k, c], n=n_pad)
            full = np.fft.irfft(D * H, n=n_pad)
            out[k, c] = full[shift_samples:shift_samples + n_t]
    return out


# ===========================================================================
# MSO / LSO lemniscal-axon template
# ===========================================================================
_HERE = os.path.dirname(os.path.abspath(__file__))
_PACKAGE_ROOT = os.path.dirname(os.path.dirname(_HERE))
_MSO_DIR = os.path.join(_PACKAGE_ROOT, 'models', 'mso')

#: Bump when the template's content changes in a way the hash cannot see.
TEMPLATE_CONTENT_VERSION = 'lemniscal_v2_taper_split'

#: Volley time in the template run, ms: long enough after finitialize for the
#: fast settling, and debiased anyway.
T_STIM_MS = 5.0
#: Template window around the trunk_node[0] crossing, ms. PRE: the template
#: starts at the taper's end, next to trunk_node[0], and the axial current
#: ahead of the AP leads the crossing by less than this. POST: covers the last
#: IC-arbor ending (~3.8 ms MSO, ~4.3 ms crossed LSO after the crossing) and
#: the afterpotential; the energy left outside the window is reported.
PRE_MS = 0.5
POST_MS = 14.0
#: Template run stop, ms.
TSTOP_MS = T_STIM_MS + 3.0 + POST_MS

#: The volley that evokes the template AP: NEST-weight SBC Exp2Syn events
#: (params.<NUC>_SYNAPSES['SBC']), all at T_STIM_MS.
#:   MSO: `per_section` events on each dendrite's middle segment (threshold is
#:        2 per dendrite; 3 = threshold + 1).
#:   LSO: one event on each of the `per_section` most distal segments of both
#:        dendrites (the SBC placement is distal-biased); the full cell fires at
#:        about 30 coincident SBC events.
TEMPLATE_STIMULUS = {
    'MSO': dict(sections=('dend_medial', 'dend_lateral'), per_section=3,
                where='middle'),
    'LSO': dict(sections=('dend_A', 'dend_B'), per_section=24, where='distal'),
}

ROUTES = {'MSO': ('uncrossed',), 'LSO': ('uncrossed', 'crossed')}
BEYOND_LABELS = ('dnll', 'ic')
_DNLL_PREFIX, _IC_PREFIX = 'dnll_', 'ic_'
#: Sections whose edges belong to the TEMPLATE (from the full cell): the whole
#: trunk (the cut cell's stub included) and the collateral and arbors. Every
#: other section -- soma, dendrites, AIS, proximal internodes/nodes, taper --
#: is the per-cell PROXIMAL group.
TEMPLATE_SECTION_PREFIXES = ('trunk_inter[', 'trunk_node[', _DNLL_PREFIX, _IC_PREFIX)
#: Label codes per segment: proximal group, trunk bins 0..K-1, dnll K, ic K+1.
PROXIMAL = -1

#: Identity tolerance (relative): bins vs the whole template, proximal +
#: template vs the whole cell.
BIN_SUM_RTOL = 1e-9


def is_proximal_section(name):
    """True for a section in the per-cell PROXIMAL group (up to and including
    the taper's end)."""
    return not name.startswith(TEMPLATE_SECTION_PREFIXES)


@dataclass
class AxonTemplate:
    """One AP of the FULL cell, edges beyond the taper's end only, MODEL frame.

    d                (K+2, 3, T_ap) nA·µm, debiased (volley run - no-volley run)
    r                (K+2, 3) µm, group centroids relative to the soma
    labels           ('trunk_0'..'trunk_{K-1}', 'dnll', 'ic')
    cut_spike_sample sample of d at which the full cell's SPIKE_NODE
                     (trunk_node[0], an interior node, NOT the sealed cut node)
                     crosses NODE_SPIKE_THRESHOLD_MV; the cut cells' spike times
                     are read at the same node
    cut_spike_time_ms the same crossing, linearly interpolated, in template time
                     (cut_spike_sample * dt_ms + a sub-sample remainder)
    """
    d: np.ndarray
    r: np.ndarray
    labels: tuple
    cut_spike_sample: int
    cut_spike_time_ms: float
    dt_ms: float
    nucleus: str
    side: str
    route: str
    key: str = ''
    p_beyond: np.ndarray = field(default=None, repr=False)   # (3, T_ap) whole template
    p_proximal: np.ndarray = field(default=None, repr=False)  # (3, T_ap) full cell's proximal group
    p_whole: np.ndarray = field(default=None, repr=False)     # (3, T_ap) full cell, whole
    bin_edges_um: np.ndarray = field(default=None, repr=False)  # (K+1,) trunk arc from soma
    info: dict = field(default_factory=dict)

    @property
    def n_trunk_bins(self):
        return self.d.shape[0] - len(BEYOND_LABELS)


def _models():
    for p in (_PACKAGE_ROOT, _MSO_DIR, os.path.join(_PACKAGE_ROOT, 'models', 'avcn')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import lemniscal_axon as LA
    import build_mso_axon as BM
    import build_lso_axon as BL
    return LA, BM, BL


def full_hoc_path(nucleus, side, route):
    """The FULL hoc of (nucleus, side, route). Per route: a bilateral LSO cell
    has no template of its own (it fires the uncrossed AND the crossed one)."""
    _, BM, BL = _models()
    _check(nucleus, side, route)
    name = BM.HOC_FULL[side] if nucleus == 'MSO' else BL.HOC_FULL[route][side]
    return os.path.join(_MSO_DIR, name)


def cut_hoc_path(nucleus, side, route):
    """The pipelines' CUT hoc of (nucleus, side, route). 'bilateral' (LSO) is
    accepted and maps to the uncrossed cut cell (build_lso_axon.HOC_CUT); such a
    cell's trunk_node[0] spikes drive both templates. The crossed template is
    registered at the crossed full cell's trunk_node[0] crossing, 0.004 ms from
    the uncrossed one after the same volley (0.771 vs 0.775 ms), a negligible
    misregistration for bilateral cells."""
    _, BM, BL = _models()
    _check(nucleus, side, route, allow_bilateral=True)
    name = BM.HOC[side] if nucleus == 'MSO' else BL.HOC_CUT[route][side]
    return os.path.join(_MSO_DIR, name)


def _check(nucleus, side, route, allow_bilateral=False):
    if nucleus not in ROUTES:
        raise ValueError(f'nucleus {nucleus!r}: one of {sorted(ROUTES)}')
    if side not in ('L', 'R'):
        raise ValueError(f'side {side!r}: L or R')
    if allow_bilateral and nucleus == 'LSO' and route == 'bilateral':
        return
    if route not in ROUTES[nucleus]:
        raise ValueError(f'{nucleus} route {route!r}: one of {ROUTES[nucleus]} '
                         '(a bilateral LSO cell fires both the uncrossed and the '
                         'crossed template)')


def _params():
    from recon_core.config import params as P
    return P


def _v_init(nucleus):
    P = _params()
    return P.MSO_V_INIT if nucleus == 'MSO' else P.LSO_V_INIT


def _presettle_ms(nucleus):
    """The population's pre-settle (params.<NUC>_PRESETTLE_MS): the template
    cell starts at rest at t = 0, as every population cell does."""
    P = _params()
    return P.MSO_PRESETTLE_MS if nucleus == 'MSO' else P.LSO_PRESETTLE_MS


def _synapse(nucleus):
    P = _params()
    return (P.MSO_SYNAPSES if nucleus == 'MSO' else P.LSO_SYNAPSES)['SBC']


def template_key(nucleus, side, route, n_trunk_bins):
    """Hash of every input that changes the template: the full hoc text, the
    mechanism sources (models/mso/*.mod, which the full cells load), DT,
    temperature, cut, split rule, stimulus, window, v_init and synapse."""
    import glob
    P = _params()
    LA, _, _ = _models()
    with open(full_hoc_path(nucleus, side, route)) as f:
        hoc_text = f.read()
    mods = ''.join(f'{os.path.basename(m)}:{open(m).read()}'
                   for m in sorted(glob.glob(os.path.join(_MSO_DIR, '*.mod'))))
    parts = [TEMPLATE_CONTENT_VERSION, nucleus, side, route, str(n_trunk_bins),
             hoc_text, mods, repr(P.DT), repr(P.BODY_TEMPERATURE_C),
             str(LA.CUT_TRUNK_NODE), repr(TEMPLATE_SECTION_PREFIXES), LA.SPIKE_NODE,
             repr(P.NODE_SPIKE_THRESHOLD_MV),
             repr(sorted(TEMPLATE_STIMULUS[nucleus].items())),
             repr(sorted(_synapse(nucleus).items())), repr(_v_init(nucleus)),
             repr(_presettle_ms(nucleus)),
             repr((T_STIM_MS, PRE_MS, POST_MS, TSTOP_MS))]
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()[:16]


def template_path(nucleus, side, route, n_trunk_bins):
    from recon_core.utils import paths
    d = os.path.join(paths.ABR_TMP_DIR, 'axon_template')
    os.makedirs(d, exist_ok=True)
    key = template_key(nucleus, side, route, n_trunk_bins)
    return os.path.join(d, f'template_{nucleus}_{route}_{side}_K{n_trunk_bins}_'
                           f'{key}.h5')


# ---------------------------------------------------------------------------
# NEURON
# ---------------------------------------------------------------------------
def _neuron():
    from neuron import h
    from recon_core.utils import paths
    from recon_core.utils.mpi_utils import load_mechanisms, set_temperature
    load_mechanisms(paths.MSO_MODELS_DIR)
    set_temperature(_params().BODY_TEMPERATURE_C)
    h.load_file('stdrun.hoc')
    return h


def _index_of(name):
    return int(name.split('[')[1].rstrip(']')) if '[' in name else None


def segment_labels(cell, n_trunk_bins):
    """Per-segment group code of an LFPy cell of the FULL (or cut) morphology.

    PROXIMAL (-1) for the per-cell group (is_proximal_section), 0..K-1 the trunk
    bin (equal arc length from the taper's end to the last trunk node's distal
    end, by segment midpoint), K 'dnll', K+1 'ic'. Returns (codes (n_seg,),
    edges (K+1,) arc length from soma(0.5) in um)."""
    h = _neuron()
    K = int(n_trunk_bins)
    secs = list(cell.allseclist)
    o = next(s for s in secs if s.name() == 'soma')(0.5)
    tapers = [s for s in secs if s.name().startswith('taper_node[')]
    trunks = [s for s in secs if s.name().startswith('trunk_node[')]
    if not tapers or not trunks:
        raise ValueError('segment_labels: the cell has no taper / trunk')
    taper_end = next(s for s in tapers if s.name() == f'taper_node[{len(tapers) - 1}]')
    last = next(s for s in trunks if s.name() == f'trunk_node[{len(trunks) - 1}]')
    edges = np.linspace(h.distance(o, taper_end(1.0)), h.distance(o, last(1.0)), K + 1)
    codes = []
    for sec in secs:
        name = sec.name()
        if name.startswith(_DNLL_PREFIX):
            code = K
        elif name.startswith(_IC_PREFIX):
            code = K + 1
        elif is_proximal_section(name):
            code = PROXIMAL
        else:
            code = None                              # trunk: bin by arc length
        for seg in sec:
            if code is None:
                a = h.distance(o, seg)
                codes.append(int(np.clip(np.searchsorted(edges, a, side='right') - 1,
                                         0, K - 1)))
            else:
                codes.append(code)
    return np.asarray(codes), edges


def spike_segment_index(cell):
    """Flat LFPy segment index of SPIKE_NODE(0.5) (exact section name): the
    segment simulate_full_cell registers the template at, and the one the
    populations' recorder watches."""
    LA, _, _ = _models()
    i = 0
    for sec in cell.allseclist:
        if sec.name() == LA.SPIKE_NODE:
            return i + min(int(0.5 * sec.nseg), sec.nseg - 1)
        i += sec.nseg
    raise ValueError(f'the cell has no section {LA.SPIKE_NODE!r}; do NOT fall back '
                     'to another node -- the template is registered there')


# ---------------------------------------------------------------------------
# The per-cell record: the PROXIMAL group, as a hybridLFPy / lfpykit probe
# ---------------------------------------------------------------------------
class ProximalDipoleMoment:
    """Probe: the current dipole moment (3, T) nA·um of a cell's PROXIMAL edge
    group -- soma, dendrites, AIS, proximal axon and taper, up to and including
    the taper's end (Naess edge grouping, tree_dipole.group_dipole_matrix).
    The cut cell's trunk stub and its sealed end are left out: the axon
    template supplies everything distal. Used, like lfpykit's
    CurrentDipoleMoment, by setting `.cell` and calling
    get_transformation_matrix() (data = M @ imem). The subtree matrix depends
    only on the topology and is cached per morphology."""
    _A = {}

    def __init__(self, cell=None):
        self.cell = cell
        self.data = None

    def transform(self, imem):
        """M @ imem with the t = 0 sample set to zero.

        Sample 0 is NEURON's finitialize current: it does not conserve charge
        (tree_dipole.check_charge) and, through the edge grouping, it is huge
        (MSO, one cell: 2.4e3 nA·um for the cut cell, 7.4e4 for the full one,
        against ~9 at rest). ReconstructionPopulation.cellsim then runs
        against ~9 at rest). hybridLFPy's decimate (q = 1, a zero-phase
        Chebyshev) would ring that one sample across the first ~3 ms, so it is
        dropped here, before the filter."""
        out = self.get_transformation_matrix() @ np.asarray(imem)
        out[:, 0] = 0.0
        return out

    def get_transformation_matrix(self):
        from recon_core.physics import tree_dipole as td
        cell = self.cell
        if cell is None:
            raise ValueError('ProximalDipoleMoment: cell is not set')
        names = [s.name() for s in cell.allseclist for _ in range(s.nseg)]
        key = (str(cell.morphology), tuple(names))
        if key not in self._A:
            par = td.segment_parents(cell)
            self._A[key] = (par, td.subtree_matrix(par))
        par, A = self._A[key]
        pos = np.c_[cell.x.mean(-1), cell.y.mean(-1), cell.z.mean(-1)]
        prox = self._proximal_mask(cell, names)
        return td.group_dipole_matrix(pos, par, np.where(prox, PROXIMAL, 0),
                                      (PROXIMAL,), A=A)

    def _proximal_mask(self, cell, names):
        """(n_seg,) bool, True for a segment in the PROXIMAL group (an edge
        belongs to its child segment). MSO / LSO: is_proximal_section. A
        subclass overrides it (sbc_axon.SbcProximalDipoleMoment) and keeps its
        own _A cache."""
        return np.array([is_proximal_section(n) for n in names])


def _volley_idx(cell, nucleus):
    """Segment indices (with repetition) of the template volley."""
    st = TEMPLATE_STIMULUS[nucleus]
    out = []
    for sec in st['sections']:
        segs = np.asarray(cell.get_idx(section=sec))
        if st['where'] == 'middle':
            out += [int(segs[len(segs) // 2])] * st['per_section']
        else:                                   # one event per most distal segment
            n = st['per_section']
            if n > len(segs):
                raise ValueError(f'{sec}: {n} events > {len(segs)} segments')
            out += [int(i) for i in segs[-n:]]
    return out


def crossings(t, v, thr, t0):
    """Upward crossings of thr by v after t0, linearly interpolated between
    samples (ms). The spike-time definition of the template registration and
    of the populations' recorder (NEURON_chain.emitter.AxonSpikeRecorderMixin)."""
    i = np.flatnonzero((t[1:] >= t0) & (v[:-1] < thr) & (v[1:] >= thr))
    return [float(t[j] + (thr - v[j]) / (v[j + 1] - v[j]) * (t[j + 1] - t[j]))
            for j in i]


def simulate_full_cell(nucleus, side, route, volley=True, tstop=TSTOP_MS):
    """One run of the FULL cell -> dict(imem (n_seg,T) nA, pos (n_seg,3) um
    relative to the soma, parents, t, v_spike (trunk_node[0](0.5)),
    v_ic {section: V at its distal segment}, names (per segment section))."""
    import LFPy
    from recon_core.physics import tree_dipole as td
    LA, _, _ = _models()
    P = _params()
    h = _neuron()
    cell = LFPy.Cell(morphology=full_hoc_path(nucleus, side, route), passive=False,
                     v_init=_v_init(nucleus), dt=P.DT, tstart=0., tstop=tstop,
                     nsegs_method=None)
    try:
        keep = []
        if volley:
            syn = _synapse(nucleus)
            for idx in _volley_idx(cell, nucleus):
                s = LFPy.Synapse(cell, idx=idx, syntype='Exp2Syn', tau1=syn['tau1'],
                                 tau2=syn['tau2'], e=syn['e'], weight=syn['weight'])
                s.set_spike_times(np.array([T_STIM_MS]))
                keep.append(s)
        secs = {s.name(): s for s in cell.allseclist}
        rec = {'spike': secs[LA.SPIKE_NODE](0.5)}
        for name, s in secs.items():
            if name.startswith(_IC_PREFIX):
                rec[name] = s((s.nseg - 0.5) / s.nseg)     # distal segment
        vecs = {k: h.Vector().record(seg._ref_v) for k, seg in rec.items()}
        from recon_core.physics.population import presettle
        fih = presettle(_presettle_ms(nucleus))       # at rest at t = 0, as the populations
        cell.simulate(rec_imem=True)
        fih = None                                     # noqa: F841
        t = np.asarray(cell.tvec)
        pos = np.c_[cell.x.mean(-1), cell.y.mean(-1), cell.z.mean(-1)]
        soma = cell.get_idx('soma')
        pos = pos - pos[soma].mean(axis=0)
        names = [s.name() for s in cell.allseclist for _ in range(s.nseg)]
        out = dict(imem=np.asarray(cell.imem, dtype=np.float64), pos=pos,
                   parents=td.segment_parents(cell), t=t, names=names,
                   v_spike=np.asarray(vecs.pop('spike')),
                   v_ic={k: np.asarray(v) for k, v in vecs.items()})
        return out, cell
    except BaseException:
        cell.__del__()
        raise


def _group(imem, pos, parents, codes, K, order=None):
    from recon_core.physics import tree_dipole as td
    labels = tuple(f'trunk_{k}' for k in range(K)) + BEYOND_LABELS
    groups = {lab: (k,) for k, lab in enumerate(labels)}
    groups['beyond'] = tuple(range(K + 2))
    groups['proximal'] = (PROXIMAL,)
    mom, cen, _ = td.group_dipoles(imem, pos, parents, codes, groups, order=order)
    d = np.stack([mom[l] for l in labels])
    r = np.stack([cen[l] for l in labels])
    return labels, d, r, mom['beyond'], mom['proximal']


def build_axon_template(nucleus, side, route, n_trunk_bins, force=False):
    """The template of (nucleus, side, route) -- the FULL cell's edges beyond
    the taper's end -- cached on disk. Raises unless the full cell's proximal
    group + the K+2 template groups equal its whole-cell dipole."""
    import h5py
    _check(nucleus, side, route)
    K = int(n_trunk_bins)
    if K < 1:
        raise ValueError('n_trunk_bins >= 1')
    P = _params()
    LA, _, _ = _models()
    path = template_path(nucleus, side, route, K)
    if os.path.exists(path) and not force:
        with h5py.File(path, 'r') as f:
            info = {k: (v.decode() if isinstance(v, bytes) else v)
                    for k, v in f.attrs.items()}
            return AxonTemplate(
                d=f['d'][()], r=f['r'][()],
                labels=tuple(x.decode() for x in f['labels'][()]),
                cut_spike_sample=int(f['cut_spike_sample'][()]),
                cut_spike_time_ms=float(f['cut_spike_time_ms'][()]),
                dt_ms=float(f['dt_ms'][()]), nucleus=nucleus, side=side,
                route=route, key=str(info.get('key', '')),
                p_beyond=f['p_beyond'][()], p_proximal=f['p_proximal'][()],
                p_whole=f['p_whole'][()], bin_edges_um=f['bin_edges_um'][()],
                info=info)

    from recon_core.physics import tree_dipole as td
    thr = P.NODE_SPIKE_THRESHOLD_MV
    runs = {}
    for volley in (True, False):
        out, cell = simulate_full_cell(nucleus, side, route, volley=volley)
        try:
            if volley:
                codes, edges = segment_labels(cell, K)
        finally:
            cell.__del__()
        runs[volley] = out
    stim, base = runs[True], runs[False]
    if stim['imem'].shape != base['imem'].shape or not np.array_equal(stim['pos'], base['pos']):
        raise RuntimeError('volley and baseline runs differ in geometry')
    tag = f'axon template {nucleus} {route} {side}'
    # one AP, at trunk_node[0], reaching every IC-arbor ending
    t = stim['t']
    cr = crossings(t, stim['v_spike'], thr, T_STIM_MS)
    if len(cr) != 1:
        raise RuntimeError(f'{tag}: {len(cr)} crossings of {thr} mV at '
                           f'{LA.SPIKE_NODE} after the volley; the template needs '
                           'exactly one AP (TEMPLATE_STIMULUS)')
    bad = [k for k, v in stim['v_ic'].items() if v[t >= T_STIM_MS].max() <= thr]
    if not stim['v_ic'] or bad:
        raise RuntimeError(f'{tag}: the AP does not reach the IC arbor '
                           f'({len(bad)}/{len(stim["v_ic"])} endings below {thr} mV: '
                           f'{bad[:4]})')
    if any(crossings(t, base['v_spike'], thr, 0.0)):
        raise RuntimeError(f'{tag}: the no-volley baseline run spikes')
    # charge conservation (blank the t=0 initialisation sample)
    resid = max(td.check_charge(stim['imem'][:, 1:]), td.check_charge(base['imem'][:, 1:]))

    order = td.topological_order(stim['parents'])
    imem = stim['imem'] - base['imem']
    labels, d_all, r, p_beyond_all, p_prox_all = _group(
        imem, stim['pos'], stim['parents'], codes, K, order)
    p_whole_all = td.whole_cell_dipole(imem, stim['pos'], stim['parents'], order)
    scale = np.abs(p_whole_all).max()
    if not np.allclose(d_all.sum(axis=0), p_beyond_all, rtol=BIN_SUM_RTOL,
                       atol=BIN_SUM_RTOL * scale):
        raise RuntimeError(f'{tag}: groups do not sum to the whole template')
    ident = float(np.abs(p_prox_all + d_all.sum(axis=0) - p_whole_all).max() / scale)
    if ident > BIN_SUM_RTOL:
        raise RuntimeError(f'{tag}: proximal group + template groups != whole-cell '
                           f'dipole (max rel {ident:.2e} > {BIN_SUM_RTOL:g})')

    dt = P.DT
    t_c = cr[0]
    i_c = int(round(t_c / dt))
    i0 = i_c - int(round(PRE_MS / dt))
    n_T = int(round((PRE_MS + POST_MS) / dt)) + 1
    if i0 < 0 or i0 + n_T > d_all.shape[2]:
        raise RuntimeError(f'{tag}: template window [{i0}, {i0 + n_T}) outside the '
                           f'run (0..{d_all.shape[2]}); raise TSTOP_MS')
    d = d_all[:, :, i0:i0 + n_T]
    p_beyond = p_beyond_all[:, i0:i0 + n_T]
    p_prox = p_prox_all[:, i0:i0 + n_T]
    p_whole = p_whole_all[:, i0:i0 + n_T]
    e_all = float((p_beyond_all[:, int(round(T_STIM_MS / dt)):] ** 2).sum())
    e_out = e_all - float((p_beyond ** 2).sum())
    pk = np.linalg.norm(p_beyond, axis=0)
    info = dict(key=template_key(nucleus, side, route, K),
                split='taper end', identity_max_rel=ident,
                hoc=os.path.basename(full_hoc_path(nucleus, side, route)),
                stimulus=repr(TEMPLATE_STIMULUS[nucleus]),
                stimulus_events=(len(TEMPLATE_STIMULUS[nucleus]['sections'])
                                 * TEMPLATE_STIMULUS[nucleus]['per_section']),
                t_stim_ms=T_STIM_MS, t_cross_run_ms=t_c,
                synapse_to_spike_ms=t_c - T_STIM_MS,
                window_ms=f'[{-PRE_MS}, +{POST_MS}] around the crossing',
                energy_outside_window=e_out / e_all if e_all > 0 else 0.0,
                charge_residual_nA=resid, cut_trunk_node=LA.CUT_TRUNK_NODE,
                spike_node=LA.SPIKE_NODE, peak_beyond_nA_um=float(pk.max()),
                peak_beyond_ms_after_cross=float(pk.argmax() * dt - (t_c - i0 * dt)),
                content=TEMPLATE_CONTENT_VERSION, frame='model, relative to soma')
    tpl = AxonTemplate(d=d, r=r, labels=labels, cut_spike_sample=i_c - i0,
                       cut_spike_time_ms=t_c - i0 * dt, dt_ms=dt, nucleus=nucleus,
                       side=side, route=route, key=info['key'], p_beyond=p_beyond,
                       p_proximal=p_prox, p_whole=p_whole, bin_edges_um=edges,
                       info=info)
    # Written to a temporary file and renamed into place, so a concurrent run
    # (another rank-0, the other pipeline) never opens a partial cache file.
    tmp = f'{path}.{os.getpid()}.tmp'
    try:
        with h5py.File(tmp, 'w') as f:
            f.create_dataset('d', data=tpl.d)
            f.create_dataset('r', data=tpl.r)
            f.create_dataset('labels', data=np.array(labels, dtype='S16'))
            f.create_dataset('cut_spike_sample', data=tpl.cut_spike_sample)
            f.create_dataset('cut_spike_time_ms', data=tpl.cut_spike_time_ms)
            f.create_dataset('dt_ms', data=dt)
            f.create_dataset('p_beyond', data=p_beyond)
            f.create_dataset('p_proximal', data=p_prox)
            f.create_dataset('p_whole', data=p_whole)
            f.create_dataset('bin_edges_um', data=edges)
            f.attrs.update({k: v for k, v in info.items()})
            f.attrs.update(units='nA·µm', nucleus=nucleus, side=side, route=route)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    print(f'{tag}: saved {path}  K={K} T={n_T}  crossing {t_c - T_STIM_MS:.3f} ms '
          f'after the volley; peak |p_beyond| {pk.max():.4g} nA·um; '
          f'{100 * info["energy_outside_window"]:.3g}% energy outside the window')
    return tpl


# ---------------------------------------------------------------------------
# Population
# ---------------------------------------------------------------------------
def fractional_histogram(spike_times_ms, n_t, dt_ms, offset_ms=0.0):
    """(n_t,) histogram with each spike split linearly between the two samples
    around (t - offset_ms) / dt_ms, so sub-sample timing is kept."""
    u = (np.asarray(spike_times_ms, dtype=float).ravel() - offset_ms) / dt_ms
    i0 = np.floor(u).astype(int)
    w1 = u - i0
    hist = np.zeros(n_t)
    for idx, w in ((i0, 1.0 - w1), (i0 + 1, w1)):
        ok = (idx >= 0) & (idx < n_t)
        np.add.at(hist, idx[ok], w[ok])
    return hist


def population_axon_dipole(tpl, spike_times_ms, n_t, dt_ms):
    """All cells' spike times (ms, read at SPIKE_NODE) -> (K+2, 3, n_t) beyond-
    cut population dipole, MODEL frame: p_k(t) = sum_spikes d_k(t - t_spike),
    with the template's trunk_node[0] crossing placed at each spike time.

    Linear in the spikes; sub-sample spike times are kept by splitting each
    spike between its two neighbouring samples (fractional_histogram)."""
    if abs(dt_ms - tpl.dt_ms) > 1e-12:
        raise ValueError(f'dt {dt_ms} != template dt {tpl.dt_ms}')
    frac = tpl.cut_spike_time_ms - tpl.cut_spike_sample * tpl.dt_ms
    hist = fractional_histogram(spike_times_ms, n_t, dt_ms, offset_ms=frac)
    return population_dipole(tpl.d, hist, shift_samples=tpl.cut_spike_sample)


def rotation(nucleus, side):
    from recon_core.config import head_geometry as G
    return {'MSO': G.ROTATION_MSO, 'LSO': G.ROTATION_LSO}[nucleus][side]


def to_head(tpl, p_model):
    """(K+2,3,T) model-frame dipoles of `tpl` -> (p_head (K+2,3,T), r_head
    (K+2,3) um): rotated by the nucleus ROTATION and placed at its position, as
    the pipelines place a nucleus (head_model.rotate_offset_to_head)."""
    from recon_core.config import head_geometry as G
    R = rotation(tpl.nucleus, tpl.side)
    origin = G.NUCLEUS_POS_UM[tpl.nucleus][tpl.side]
    p_head = np.einsum('ij,kjt->kit', R, np.asarray(p_model, dtype=float))
    r_head = origin + tpl.r @ R.T
    return p_head, r_head


# ---------------------------------------------------------------------------
# The axon dipole record: one per (nucleus, side), every route's bins
# ---------------------------------------------------------------------------
def axon_record(nucleus, side, spikes_by_cell, routes, n_t, settle_ms):
    """The population's lemniscal-axon dipoles in the head frame.

    spikes_by_cell  per simulated cell, its spike times (ms) at SPIKE_NODE
    routes          per cell, its route (LSO: 'uncrossed', 'crossed',
                    'bilateral'; MSO: 'uncrossed')
    Each route of ROUTES[nucleus] gives its K+2 bins (K =
    params.AXON_TEMPLATE_TRUNK_BINS), in that order: MSO K+2; LSO uncrossed K+2
    then crossed K+2. A cell's spikes drive its route's template; a bilateral
    LSO cell's drive both. The first settle_ms are blanked, the window the
    nucleus's proximal record blanks; no resting DC is removed (the template is
    debiased). Returns dict(p_head (B,3,n_t) nA·um, r_head (B,3) um, labels
    '<route>:<bin>', n_spikes and template key per route)."""
    P = _params()
    K = P.AXON_TEMPLATE_TRUNK_BINS
    if len(routes) != len(spikes_by_cell):
        raise ValueError(f'{len(routes)} routes for {len(spikes_by_cell)} cells')
    for route in set(routes):
        _check(nucleus, side, route, allow_bilateral=True)
    n_settle = int(round(settle_ms / P.DT))
    out = dict(p_head=[], r_head=[], labels=[], n_spikes=[], template_keys=[])
    for route in ROUTES[nucleus]:
        times = [np.asarray(ts, dtype=float).ravel()
                 for ts, r in zip(spikes_by_cell, routes) if r in (route, 'bilateral')]
        times = np.concatenate(times) if times else np.empty(0)
        tpl = build_axon_template(nucleus, side, route, K)
        p_model = population_axon_dipole(tpl, times, n_t, P.DT)
        p_model[:, :, :n_settle] = 0.0
        p_head, r_head = to_head(tpl, p_model)
        out['p_head'].append(p_head)
        out['r_head'].append(r_head)
        out['labels'] += [f'{route}:{lab}' for lab in tpl.labels]
        out['n_spikes'].append(times.size)
        out['template_keys'].append(tpl.key)
    out['p_head'] = np.concatenate(out['p_head'])
    out['r_head'] = np.concatenate(out['r_head'])
    return out


def save_axon_record(stem, cond_label, nucleus, side, rec, n_total, n_cells,
                     condition='binaural', directory=None, run_id=None):
    """Write an axon_record() result as the <nucleus>__axon__<side>__<condition>
    dipole record (io_utils.save_dipole_record: multi-bin like ANF:fibre, every
    bin projected from its own centroid) with its bin labels, routes, spikes per
    route, template keys and, if given, the run_id of its population run."""
    from recon_core.utils.io_utils import save_dipole_record
    extra = {} if run_id is None else {'run_id': run_id}
    return save_dipole_record(
        stem, cond_label, nucleus, 'axon', side, rec['p_head'], rec['r_head'],
        n_total, n_cells, _params().SRATE, condition=condition,
        directory=directory, labels=rec['labels'],
        routes=np.array(ROUTES[nucleus], dtype='S'),
        n_spikes=np.array(rec['n_spikes'], dtype=np.int64),
        template_keys=np.array(rec['template_keys'], dtype='S'), **extra)


def write_axon_record(stem, cond_label, nucleus, side, spikes_by_cell, routes,
                      n_total, n_cells, n_t, settle_ms, condition='binaural',
                      directory=None, run_id=None):
    """axon_record() + save_axon_record(): the axon record alone. The pipelines
    use write_nucleus_records, which also writes the proximal half."""
    rec = axon_record(nucleus, side, spikes_by_cell, routes, n_t, settle_ms)
    return save_axon_record(stem, cond_label, nucleus, side, rec, n_total, n_cells,
                            condition=condition, directory=directory, run_id=run_id)


def write_nucleus_records(stem, cond_label, nucleus, generator, side, p_head,
                          r_dipole, spikes_by_cell, routes, n_total, n_cells,
                          settle_ms, condition='binaural', directory=None):
    """Both dipole records of one MSO / LSO population run: the proximal record
    (`generator`, p_head (3, T) at r_dipole) and the axon record. The one writer
    of the NEST-driven ABR (main_abr, main_abr_lso) and the chain
    (NEURON_chain.runner). Returns (proximal path, axon path, axon_record()).

    The axon record is COMPUTED first, which builds any missing template (and
    raises by design if the template cell misbehaves), so a failure writes
    neither half. Then the axon record is written and the proximal one last,
    both stamped with one new run_id: a run killed between the two writes
    leaves halves of different runs, which io_utils.unpaired_runs refuses.

    Rank 0 only, after the population run. A missing template is built here,
    once per process, then read from the (atomically written) cache; cold- and
    warm-cache runs give bit-identical records."""
    from recon_core.utils import io_utils
    rec = axon_record(nucleus, side, spikes_by_cell, routes, np.shape(p_head)[-1],
                      settle_ms)
    run_id = io_utils.new_run_id()
    axon_path = save_axon_record(stem, cond_label, nucleus, side, rec, n_total,
                                 n_cells, condition=condition, directory=directory,
                                 run_id=run_id)
    prox_path = io_utils.save_dipole_record(
        stem, cond_label, nucleus, generator, side, p_head, r_dipole, n_total,
        n_cells, _params().SRATE, condition=condition, directory=directory,
        run_id=run_id)
    return prox_path, axon_path, rec
