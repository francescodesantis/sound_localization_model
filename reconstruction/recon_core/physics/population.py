"""Base class shared by every nucleus's hybridLFPy population.

Subclasses answer three questions with their own rules:

get_all_SpCells      which presynaptic cells drive this postsynaptic cell
insert_all_synapses  where their synapses land on the morphology
draw_rand_pos        where in the nucleus each cell sits

They provide N_POST_TOTAL, a synapse placement rule and a nucleus geometry.

Random numbers:
- Population-level draws (cell positions, hybridLFPy's rotations) are made on
  rank 0 from the global NumPy generator seeded by POPULATIONSEED, and
  broadcast, so draw order determines them but the rank count does not.
  rejection_sample_ellipse takes an explicit sample_order (the LSO samples
  x, z, y, the others x, y, z).
- Every draw made at cellsim time, i.e. after the cells are split over ranks,
  comes from cell_rng: a generator seeded by (POPULATIONSEED, cellindex,
  stream, ...). Synapse placement uses one sub-stream per (cell, input
  pathway, layer), the pathway keyed by its identity (pathway_id: presynaptic
  type and ipsi/contra), not by its position. So a cell's synapse sites depend
  neither on the rank count or the cells its rank ran before it, nor on the
  acoustic condition: a monaural run silences an input by zeroing its k
  column, which leaves that input's sub-stream unused and every other input's
  sites exactly as in the binaural run.
- By design, identical seeds give identical per-cell placement: the L and R
  populations of a nucleus share POPULATIONSEED, so their placements mirror
  each other exactly (pathway_id is side-relative), and the NEST-driven and
  chain pipelines use the same seeds, so they place the same cells alike.
  This matters for the diotic MSO cancellation (same placement on both
  sides). Distinct nuclei use distinct seeds (MSO 42, LSO 43, GBC 44, SBC 45,
  MNTB 46).
"""

import zlib

import numpy as np
from hybridLFPy.population import Population
from lfpykit import models as _lfpykit_models

#: Stream ids of the per-cell / per-population generators. Distinct from each
#: other and from the LSO route stream (main_reconstruct_lso.LSO_ROUTE_STREAM).
#: They must be > 0: numpy's SeedSequence pads keys with zeros, so
#: [S, c, 0] == [S, c], and a zero stream would alias the 2-element keys
#: [S, 2] (single cell) and [S, 42] (LSO routes) for c = 2 / 42. cell_rng
#: asserts it, for every sub-key as well.
SYNAPSE_STREAM = 1          # cell_rng: synapse placement, per (cell, pathway, layer)
SINGLE_CELL_STREAM = 2      # single_cell_sample: the single-cell figure panels


class PointSourcePotential(_lfpykit_models.PointSourcePotential):
    """lfpykit's PointSourcePotential with the t = 0 sample replaced, for every
    nucleus's near-field LFP.

    Sample 0 of imem is NEURON's finitialize current, not a physiological
    current; the subsequent decimate (q = 1, zero-phase Chebyshev) rings it
    over the next samples (in the spiking MSO, 26 uV against a 4.9 uV LFP peak
    at N = 200). It is replaced before the filter, as
    axon_template.ProximalDipoleMoment.transform replaces it in the dipole --
    but by sample 1 (the settled cell's resting value), not by zero: the LFP
    keeps the record outside the settle window and subtracts the resting DC
    (main_reconstruct.remove_resting, blank=False), so a zero would leave a
    step of minus the resting DC at t = 0 (0.43 uV, measured). The GBC, SBC
    and MNTB LFP subtract no resting DC and do not pre-settle, so their
    record at t > 0 carries the cell's own (relaxing) level: sample 1 continues
    it, where a zero would put a step at t = 0 for the decimate to ring. Sample
    1 is therefore the choice for every nucleus. The dipole records blank the
    whole settle window, where either choice is invisible.
    The class keeps lfpykit's name, so hybridLFPy files its output under the
    same key ('PointSourcePotential') as before."""

    def transform(self, imem):
        out = self.get_transformation_matrix() @ np.asarray(imem)
        out[:, 0] = out[:, 1]
        return out


def presettle(settle_ms):
    """Pre-settle the cell(s) before t = 0: an FInitializeHandler that, inside
    finitialize, sets t = -settle_ms and integrates at the current dt up to
    t = 0, then restores t = 0 and recomputes the currents. The caller keeps the
    returned handler alive through the run and drops it afterwards (it applies
    to every cell instantiated in NEURON). Every Vector.record (LFPy's tvec and
    imem / vmem recorders, any caller's own V vectors) starts at t = 0 as
    usual: LFPy calls frecord_init() after finitialize, which resets them. NOT
    reset: NetCon.record vectors -- a threshold crossing during the settle would
    be kept at t < 0, so NEURON_chain.emitter.recorded_times drops t < 0. The
    synapses' spike times are loaded after finitialize as absolute times, so
    NEST time alignment is untouched. settle_ms <= 0:
    None (no pre-settle). LFPy's own tstart < 0 needs a power-of-two 1/dt, which
    params.DT is not."""
    if not settle_ms or settle_ms <= 0:
        return None
    from neuron import h

    def _settle():
        dt = h.dt
        h.t = -float(settle_ms)
        while h.t < -0.5 * dt:
            h.fadvance()
        h.t = 0.0
        h.fcurrent()

    return h.FInitializeHandler(_settle)


def post_index(cellindex, n_sim, n_total):
    """Tonotopic index in an n_total-cell NEST population of cell `cellindex`
    of an n_sim-cell sample (ReconstructionPopulation.post_index; also used
    without a population instance, e.g. main_reconstruct_lso.lso_routes)."""
    if n_sim <= 1:
        return 0
    return int(round(cellindex * (n_total - 1) / (n_sim - 1)))


class ReconstructionPopulation(Population):
    """hybridLFPy Population with the pipeline's shared wiring and placement."""

    #: Synapse parameters per presynaptic population name (from recon_core.config.params).
    PER_POP_SYN = {}

    #: Cells per side in the NEST model, the tonotopic axis this population maps onto.
    N_POST_TOTAL = None

    #: Skip layers that received no synapses. The MSO alone processes them, because
    #: its non-SBC inputs use hybridLFPy's own layer indices unmodified.
    SKIP_EMPTY_LAYERS = True

    #: Synapses per presynaptic population when n_syn_per_pop does not name one.
    DEFAULT_N_SRC = 1
    #: Pre-settle before t = 0, ms (presettle); 0 = none. The MSO and LSO set it.
    PRESETTLE_MS = 0.0

    def __init__(self, n_syn_per_pop=None, per_pop_syn=None, **kwargs):
        self.n_syn_per_pop = n_syn_per_pop or {}
        # Instance-level override so one class can serve two cell types that
        # differ only in their synapses (the AVCN globular and spherical cells).
        self.per_pop_syn = per_pop_syn if per_pop_syn is not None else self.PER_POP_SYN
        super().__init__(**kwargs)

    # -- per-cell morphology ---------------------------------------------------
    def cell_params_for(self, cellindex):
        """LFPy.Cell kwargs of cell `cellindex`; default the shared cellParams.

        A population whose cells differ in morphology (the LSO's routes)
        overrides this."""
        return self.cellParams

    # -- the chain hooks -----------------------------------------------------
    def cellsim(self, cellindex, return_just_cell=False):
        """hybridLFPy.Population.cellsim (0.2) with two hooks for the NEURON chain
        and the per-cell morphology hook.

        `_chain_prepare(cell)` runs after the cell is built and before simulate;
        `_chain_collect(cellindex)` after simulate, while the cell exists. A
        population without these attributes runs hybridLFPy's body unchanged
        (including the decimate step and the float32 casts). The cell is built
        from `cell_params_for(cellindex)`, which is hybridLFPy's
        `self.cellParams` unless a subclass overrides it. A population with
        PRESETTLE_MS > 0 pre-settles each cell before t = 0 (presettle). A probe
        with a `transform(imem)` method computes its own data
        (axon_template.ProximalDipoleMoment, which zeroes the t = 0 sample, and
        this module's PointSourcePotential, which replaces it by sample 1);
        every other probe gets hybridLFPy's M @ imem.
        """
        import LFPy
        import scipy.signal as ss
        from time import time

        tic = time()

        cell = LFPy.Cell(**self.cell_params_for(cellindex))
        cell.set_pos(**self.pop_soma_pos[cellindex])
        cell.set_rotation(**self.rotations[cellindex])

        if return_just_cell:
            return cell
        else:
            self.insert_all_synapses(cellindex, cell)

            # set LFPykit.models instance cell attribute
            for probe in self.probes:
                probe.cell = cell

            # Chain hook 1/2: a spike-emitting subclass attaches its recorder
            # here, strictly before simulate.
            if hasattr(self, '_chain_prepare'):
                self._chain_prepare(cell)

            # Pre-settle hook: the cell starts at rest at t = 0 (MSO, LSO).
            fih = presettle(self.PRESETTLE_MS)
            if 'rec_imem' in self.simulationParams.keys():
                try:
                    assert self.simulationParams['rec_imem']
                    cell.simulate(**self.simulationParams)
                    for probe in self.probes:
                        # A probe may define transform(imem): the MSO/LSO
                        # ProximalDipoleMoment zeroes the t = 0
                        # initialisation sample, every nucleus's LFP
                        # PointSourcePotential replaces it by sample 1, both
                        # before the decimate below; otherwise M @ imem.
                        if hasattr(probe, 'transform'):
                            probe.data = probe.transform(cell.imem)
                        else:
                            M = probe.get_transformation_matrix()
                            probe.data = M @ cell.imem
                    del cell.imem
                except AssertionError:
                    cell.simulate(probes=self.probes, **self.simulationParams)
            else:
                cell.simulate(probes=self.probes, **self.simulationParams)

            fih = None
            # Chain hook 2/2: read the recorded times, strictly after simulate
            # and while the cell still exists.
            if hasattr(self, '_chain_collect'):
                self._chain_collect(cellindex)

            # downsample probe.data attribute and unset cell
            for probe in self.probes:
                probe.data = ss.decimate(probe.data,
                                         q=self.decimatefrac
                                         ).astype(np.float32)
                probe.cell = None

            # put all necessary cell output in output dict
            for attrbt in self.savelist:
                attr = getattr(cell, attrbt)
                if isinstance(attr, np.ndarray):
                    self.output[cellindex][attrbt] = attr.astype('float32')
                else:
                    try:
                        self.output[cellindex][attrbt] = attr
                    except BaseException:
                        self.output[cellindex][attrbt] = str(attr)
                self.output[cellindex]['srate'] = 1E3 / self.dt_output

            # collect probe output
            for probe in self.probes:
                self.output[cellindex][probe.__class__.__name__] = \
                    probe.data.copy()

            # clean up hoc namespace
            cell.__del__()

            print('cell %s population %s in %.2f s' % (cellindex, self.y,
                                                       time() - tic))

    # -- presynaptic assignment ---------------------------------------------
    def post_index(self, cellindex):
        """Tonotopic index in the full NEST population of simulated cell i.

        A run with --n-cells 200 stands in for all N_POST_TOTAL cells, so cell i
        of the sample represents the cell at this position along the tonotopic
        axis and must receive the inputs that cell would have received.
        """
        return post_index(cellindex, self.POPULATION_SIZE, self.N_POST_TOTAL)

    def presynaptic_span(self):
        """Denominator mapping a tonotopic index onto the presynaptic population."""
        return self.N_POST_TOTAL

    def get_all_SpCells(self):
        """Tonotopic presynaptic assignment, mirroring the NEST x_to_one connector.

        Each postsynaptic cell draws its inputs from a contiguous window of the
        presynaptic population, positioned by its own tonotopic index, so a cell
        tuned to 1 kHz is driven by 1 kHz fibres as in the NEST run being
        replayed.
        """
        span = max(self.presynaptic_span() - 1, 1)
        SpCells = {}

        for cellindex in self.RANK_CELLINDICES:
            post_idx = self.post_index(cellindex)
            SpCells[cellindex] = {}

            for X in self.X:
                nodes = self.networkSim.nodes[X]
                n_pre = len(nodes)
                n_src = self.n_syn_per_pop.get(X, self.DEFAULT_N_SRC)

                start = min(int(round(post_idx * (n_pre - n_src) / span)), n_pre - n_src)
                window = nodes[start:start + n_src]

                # Hand the window out layer by layer, matching the synIdx structure.
                per_layer, used = [], 0
                for compartments in self.synIdx[cellindex][X]:
                    size = len(compartments)
                    per_layer.append(window[used:used + size].astype('int32')
                                     if size else np.array([], dtype='int32'))
                    used += size
                SpCells[cellindex][X] = per_layer

        return SpCells

    # -- per-cell random numbers --------------------------------------------
    def cell_rng(self, cellindex, stream=SYNAPSE_STREAM, *sub):
        """numpy Generator of cell `cellindex`, seeded by (POPULATIONSEED,
        cellindex, stream, *sub): identical whichever rank simulates the cell
        and whatever ran before it. Every cellsim-time draw uses one.
        stream and every sub-key must be > 0 (see SYNAPSE_STREAM)."""
        keys = [int(stream)] + [int(k) for k in sub]
        if min(keys) <= 0:
            raise ValueError(f'cell_rng: stream / sub-keys must be > 0, got {keys}')
        return np.random.default_rng(
            [int(self.POPULATIONSEED), int(cellindex)] + keys)

    #: GDF-label prefix -> presynaptic type, for an input whose label names
    #: more than its type (the chain's per-target MNTB trains: 'MNTBC2MSO_L'
    #: is an MNTBC input). Synapse parameters and placement key on the type.
    X_TYPE_ALIAS = {}

    def x_type(self, X):
        """Presynaptic type of input label X ('SBC_L' -> 'SBC')."""
        head = X.rpartition('_')[0]
        return self.X_TYPE_ALIAS.get(head, head)

    def pathway_id(self, X):
        """Stable identity of input population X for this population: its
        presynaptic type and whether it is ipsi- or contralateral to this
        population's side ('SBC:contra'), as a positive 32-bit int. It does not
        depend on X's position in self.X, on the side (L and R mirror), or on
        the acoustic condition. The mirroring needs both labels to carry their
        side, so self.y and every X must end in _L or _R; the ids of one
        population must be distinct. Both are checked once per population
        (_pathway_ids) and raise otherwise."""
        return self._pathway_ids()[X]

    def _pathway_ids(self):
        ids = getattr(self, '_pathway_id_cache', None)
        if ids is not None:
            return ids
        own = self.y.rpartition('_')[2]
        if own not in ('L', 'R'):
            raise ValueError(f'{self.y!r}: population label must end in _L/_R '
                             '(pathway_id mirrors L and R)')
        ids = {}
        for X in self.X:
            head, _, x_side = X.rpartition('_')
            head = self.x_type(X) if head else head
            if not head or x_side not in ('L', 'R'):
                raise ValueError(f'{self.y}: input label {X!r} must end in _L/_R '
                                 '(pathway_id mirrors L and R)')
            key = f'{head}:{"ipsi" if x_side == own else "contra"}'
            ids[X] = zlib.crc32(key.encode()) or 1
        if len(set(ids.values())) != len(ids):
            raise ValueError(f'{self.y}: pathway ids not unique per input: {ids}')
        self._pathway_id_cache = ids
        return ids

    def single_cell_sample(self, n, key):
        """(cell indices, (n, ...) stacked self.output[i][key], soma positions
        (n, 3)) of n cells for the single-cell figure panels, on rank 0; None
        elsewhere. A collective: call it on every rank, before collect_data.

        The cells are drawn over the whole population from a generator seeded
        by (POPULATIONSEED, SINGLE_CELL_STREAM), so the choice does not depend
        on the rank count; each rank sends the ones it simulated. n = 0 gives
        ([], None, None)."""
        from hybridLFPy.population import COMM, RANK
        n = min(int(n), self.POPULATION_SIZE)
        rng = np.random.default_rng([int(self.POPULATIONSEED), SINGLE_CELL_STREAM])
        chosen = sorted(int(i) for i in rng.choice(self.POPULATION_SIZE, size=n,
                                                   replace=False)) if n else []
        mine = {int(c) for c in self.RANK_CELLINDICES}
        local = {i: np.asarray(self.output[i][key]) for i in chosen if i in mine}
        parts = COMM.gather(local, root=0)
        if RANK != 0:
            return None
        if not chosen:
            return [], None, None
        merged = {}
        for part in parts:
            merged.update(part)
        data = np.stack([merged[i] for i in chosen], axis=0)
        pos = np.array([[self.pop_soma_pos[i]['x'], self.pop_soma_pos[i]['y'],
                         self.pop_soma_pos[i]['z']] for i in chosen])
        return chosen, data, pos

    # -- synapse placement --------------------------------------------------
    def select_synapse_idx(self, cell, pop_type, idx, layer, rng):
        """Where this input's synapses go on the morphology.

        Default: hybridLFPy's own layer-based indices, unchanged. Subclasses
        override to place by section name instead, which lets a nucleus whose
        somas spread along the depth axis still target dendrites and somata
        correctly (a fixed depth band would miss most cells). `rng` is this
        (cell, pathway, layer)'s own generator (synapse_rng); an override
        draws from it, never from the global NumPy generator.
        """
        return idx

    def synapse_rng(self, cellindex, X, layer):
        """Generator for the synapses of input X, layer `layer`, on cell
        `cellindex`: cell_rng(cellindex, SYNAPSE_STREAM, pathway_id(X),
        layer + 1). One sub-stream per (cell, pathway, layer), so silencing
        one input (a zeroed k column) leaves every other input's sites as in
        the binaural run."""
        return self.cell_rng(cellindex, SYNAPSE_STREAM, self.pathway_id(X),
                             layer + 1)

    def insert_all_synapses(self, cellindex, cell):
        for X in self.X:
            pop_type = self.x_type(X)
            for layer in range(len(self.synIdx[cellindex][X])):
                idx = self.synIdx[cellindex][X][layer]
                if self.SKIP_EMPTY_LAYERS and len(idx) == 0:
                    continue
                rng = self.synapse_rng(cellindex, X, layer)
                syn_delays = (self.synDelays[cellindex][X][layer]
                              if self.synDelays is not None else None)
                self.insert_synapses(
                    cell=cell,
                    cellindex=cellindex,
                    synParams=self.per_pop_syn[pop_type].copy(),
                    idx=self.select_synapse_idx(cell, pop_type, idx, layer, rng),
                    X=X,
                    SpCell=self.SpCells[cellindex][X][layer],
                    synDelays=syn_delays,
                )

    # -- cell placement -----------------------------------------------------
    def rejection_sample_ellipse(self, extents, sample_order, ellipse_axes,
                                 min_cell_interdist, sort_axis):
        """Uniformly fill an elliptic cylinder, then enforce a minimum spacing.

        extents      {axis: (lo, hi)} bounding box, one entry per axis
        sample_order the order the axes consume random numbers, see the module
                     docstring; changing it changes every drawn position
        ellipse_axes the two axes forming the elliptic cross-section; the third
                     is the cylinder's long axis, bounded by its extent alone
        sort_axis    somas are returned ordered along this axis, so cell index
                     order is tonotopic order (what post_index assumes)

        Returns hybridLFPy's [{'x':..., 'y':..., 'z':...}, ...].
        """
        n_cells = self.POPULATION_SIZE
        centres = {a: 0.5 * (lo + hi) for a, (lo, hi) in extents.items()}
        radii = {a: 0.5 * (hi - lo) for a, (lo, hi) in extents.items()}

        def draw(n):
            drawn = {}
            for axis in sample_order:          # order matters, see docstring
                lo, hi = extents[axis]
                # (u - 0.5) * width + centre, not u * width + lo: the rounding
                # differs and propagates through the rejection loop.
                drawn[axis] = (np.random.rand(n) - 0.5) * (hi - lo) + centres[axis]
            return drawn

        def outside(pos):
            total = 0.0
            for axis in ellipse_axes:
                r = radii[axis]
                if r == 0:
                    continue
                total = total + ((pos[axis] - centres[axis]) / r) ** 2
            return np.where(total > 1)[0]

        pos = draw(n_cells)

        def refill_outside():
            bad = outside(pos)
            while len(bad):
                fresh = draw(len(bad))
                for axis in pos:
                    pos[axis][bad] = fresh[axis]
                bad = outside(pos)

        refill_outside()

        def crowded():
            return np.where(self.calc_min_cell_interdist(pos['x'], pos['y'], pos['z'])
                            < min_cell_interdist)[0]

        close = crowded()
        while len(close):
            fresh = draw(len(close))
            for axis in pos:
                pos[axis][close] = fresh[axis]
            refill_outside()
            close = crowded()

        soma_pos = [{'x': pos['x'][i], 'y': pos['y'][i], 'z': pos['z'][i]}
                    for i in range(n_cells)]
        soma_pos.sort(key=lambda p: p[sort_axis])
        return soma_pos
