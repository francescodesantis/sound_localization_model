"""Spike recording for the populations.

One segment per cell is watched for threshold crossings; after the population
run every cell's times are gathered on rank 0 and written as GDF.

Record sites:
  GBC   the calyx neck's end: the axonal crossing and the
        invasion of the terminal are inside the spike time.
  SBC   soma (its axon is truncated).
  MNTB  the two axon terminals (MSO, LSO), interpolated crossings; one train
        per target, MNTBC2MSO_{side} and MNTBC2LSO_{side}.
  MSO, LSO  the lemniscal axon's trunk_node[0] (AxonSpikeRecorderMixin), in
        every pipeline; the times drive the axon template, not a network.
The chained GBC / SBC use a NetCon (the crossing step's end time); the MNTB,
MSO and LSO record V and interpolate the crossing, the axon template's own
definition.

On the baked extended morphologies sections are named `sections[N]`, so
`cell.get_idx('<name>')` finds nothing; the compartment-class map is used.
"""

import numpy as np
from neuron import h

from recon_core.config import params as _P
from recon_core.utils.mpi_utils import COMM, RANK
from NEURON_chain import spike_io


# ---------------------------------------------------------------------------
# Recording site and NetCon
# ---------------------------------------------------------------------------
def record_segment_index(cell, classes, select='distal'):
    """Index of the segment whose membrane potential is watched for spikes.

    classes : tuple of compartment-class names, e.g. ('node',) or ('soma',)
    select  : 'distal' -> farthest from the soma within `classes` (GBC: the
                         calyx neck's end)
              'soma'   -> the soma's own mid segment
    """
    import gbc_biophysics as gb

    segs = gb.seg_idx_for_classes(cell, classes)
    if len(segs) == 0:
        raise ValueError(
            f'no segments in classes {classes}; do NOT fall back to segment 0 '
            '-- a silently wrong record site produces a plausible but wrong '
            'spike train')
    if select == 'soma' or len(segs) == 1:
        return int(segs[len(segs) // 2])

    soma = gb.seg_idx_for_classes(cell, ('soma',))
    origin = np.array([cell.x.mean(-1)[soma].mean(),
                       cell.y.mean(-1)[soma].mean(),
                       cell.z.mean(-1)[soma].mean()])
    mid = np.c_[cell.x.mean(-1), cell.y.mean(-1), cell.z.mean(-1)]
    dist = np.linalg.norm(mid[segs] - origin, axis=1)
    return int(segs[int(np.argmax(dist))])


class _Recorder:
    """Holds the spike-time Vector alongside the NetCon that feeds it.

    NEURON does not own the NetCon; Python would garbage-collect it the
    moment attach_recorder returns, silently recording nothing. Bundling both
    on one object (rather than stashing the NetCon as an attribute of the
    h.Vector) keeps the same guarantee without relying on h.Vector accepting
    arbitrary Python attributes.
    """

    __slots__ = ('vec', 'netcon', 'section')

    def __init__(self, vec, netcon, section):
        self.vec = vec
        self.netcon = netcon
        self.section = section


def attach_recorder(cell, seg_idx, threshold_mv):
    """NetCon on one segment; returns a _Recorder wrapping the h.Vector.

    The NetCon and its source segment are kept alive on the returned object:
    NEURON does not own them and Python would garbage-collect the NetCon,
    silently recording nothing.
    """
    sec, seg_x = _section_and_x(cell, seg_idx)
    vec = h.Vector()
    nc = h.NetCon(sec(seg_x)._ref_v, None, sec=sec)
    nc.threshold = float(threshold_mv)
    nc.record(vec)
    return _Recorder(vec, nc, sec)


def _section_and_x(cell, seg_idx):
    """(section, normalised position) for a flat LFPy segment index."""
    i = 0
    for sec in cell.allseclist:
        for seg in sec:
            if i == seg_idx:
                return sec, seg.x
            i += 1
    raise IndexError(f'segment index {seg_idx} beyond {i} segments')


def recorded_times(rec):
    """Spike times from a recorder, ascending, as a float array, t >= 0 only.

    A NetCon.record vector is NOT reset by frecord_init, so a threshold crossing
    during a pre-settle before t = 0 (population.presettle) would be kept at a
    negative time; such entries are not spikes of the simulated window."""
    t = np.asarray(list(rec.vec), dtype=float)
    return np.sort(t[t >= 0.0])


# ---------------------------------------------------------------------------
# Population mixins
# ---------------------------------------------------------------------------
class SpikeRecorderMixin:
    """Records each cell's spikes during cellsim and publishes them as GDF.

    Mix in BEFORE the population class, so _chain_prepare/_chain_collect and
    emit_spikes resolve here rather than on the parent:
        class ChainGBCPopulation(SpikeRecorderMixin, GBCGroupedPopulation)
    """

    #: Compartment classes to record from, and which of them to pick.
    RECORD_CLASSES = ('soma',)
    RECORD_SELECT = 'soma'
    #: NetCon threshold. Recorded into metadata because the count depends on it.
    SPIKE_THRESHOLD_MV = -20.0
    #: GDF label, e.g. 'GBC_L'. Set per run.
    EMIT_LABEL = None

    # The hooks are called from the population's cellsim (the cell exists only
    # inside it), between construction and simulate and after simulate.

    def _chain_prepare(self, cell):
        """Attach the recorder. Called by the forked cellsim before simulate."""
        idx = record_segment_index(cell, self.RECORD_CLASSES,
                                   self.RECORD_SELECT)
        self._chain_recorder = attach_recorder(cell, idx,
                                              self.SPIKE_THRESHOLD_MV)
        return idx

    def _chain_collect(self, cellindex):
        """Store this cell's spikes. Called by the forked cellsim after simulate."""
        if not hasattr(self, '_chain_spikes'):
            self._chain_spikes = {}
        self._chain_spikes[cellindex] = self._spike_times()
        self._chain_recorder = None

    def _spike_times(self):
        """This cell's spike times (ms, ascending, t >= 0) from its recorder."""
        return recorded_times(self._chain_recorder)

    def gather_spikes(self, n_total):
        """Every rank's spikes on rank 0, as a list over cell index 0..n_total-1.

        A collective: call it on every rank. Returns None elsewhere, as
        emit_spikes. Raises unless exactly n_total cells were simulated.
        """
        local = getattr(self, '_chain_spikes', {})
        gathered = COMM.gather(local, root=0)
        if RANK != 0:
            return None

        merged = {}
        for part in gathered:
            merged.update(part)
        n_sim = len(merged)
        if n_sim != n_total:
            raise ValueError(
                f'{self.EMIT_LABEL}: simulated {n_sim} of {n_total} cells. A '
                'partial-N run must not emit spikes: the missing cells would be '
                'written as silent, and downstream that is indistinguishable '
                'from genuine silence. Re-run at full N.')
        return [merged[i] for i in range(n_total)]

    def emit_all(self, spikes_dir, n_total, labels):
        """Write this population's trains; {label: metadata} on rank 0, None
        elsewhere. A collective. One label here (one record site); a population
        with several sites overrides it (ChainMNTBPopulation)."""
        if len(labels) != 1:
            raise ValueError(f'{labels}: one record site, one label')
        self.EMIT_LABEL = labels[0]
        meta = self.emit_spikes(spikes_dir, n_total)
        return None if meta is None else {labels[0]: meta}

    def emit_spikes(self, spikes_dir, n_total):
        """Gather every rank's spikes on rank 0 and write one GDF.

        Returns the metadata dict on rank 0 and None elsewhere -- deliberately
        mirroring reduce_sum's contract, so a caller that forgets the RANK guard
        fails on None rather than deadlocking on a later collective.
        """
        by_cell = self.gather_spikes(n_total)
        if by_cell is None:
            return None
        return spike_io.write_gdf(spikes_dir, self.EMIT_LABEL, by_cell,
                                  n_total, self.SPIKE_THRESHOLD_MV)


class AxonSpikeRecorderMixin(SpikeRecorderMixin):
    """MSO / LSO: spike times as the lemniscal-axon template defines them.

    V at axon_template.SPIKE_NODE (trunk_node[0], x = 0.5), the segment the
    template is registered at; upward crossings of NODE_SPIKE_THRESHOLD_MV,
    linearly interpolated between samples (axon_template.crossings), so the
    sub-sample time is kept. Not the 'distal' node: in a cut cell that is the
    sealed trunk_node[CUT_TRUNK_NODE], which fires early. Not a NetCon: at a
    fixed step it reports the end of the crossing step, up to one DT late.
    The GDF label is the population label y ('MSO_L', 'LSO_R').
    """

    SPIKE_THRESHOLD_MV = _P.NODE_SPIKE_THRESHOLD_MV
    #: Unused: the site is axon_template.SPIKE_NODE, not a compartment class.
    RECORD_CLASSES = RECORD_SELECT = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.EMIT_LABEL = self.y

    def _chain_prepare(self, cell):
        from recon_core.physics.axon_template import spike_segment_index
        idx = spike_segment_index(cell)
        sec, seg_x = _section_and_x(cell, idx)
        self._chain_recorder = (h.Vector().record(sec(seg_x)._ref_v),
                                h.Vector().record(h._ref_t))
        return idx

    def collect_spikes(self, output_dir, n_cells):
        """Every cell's spikes, as a list over cell index, on rank 0 (None
        elsewhere). A collective: call it on every rank.

        At full N (n_cells == N_POST_TOTAL) they are also written as
        <output_dir>/spikes-<y>-0.gdf. A partial-N run writes no GDF: a sample
        of n_cells would read as the whole nucleus, the rest silent
        (emit_spikes' rule)."""
        by_cell = self.gather_spikes(n_cells)
        if by_cell is not None and n_cells == self.N_POST_TOTAL:
            spike_io.write_gdf(output_dir, self.EMIT_LABEL, by_cell, n_cells,
                               self.SPIKE_THRESHOLD_MV)
        return by_cell

    def _spike_times(self):
        from recon_core.physics.axon_template import crossings
        v, t = (np.asarray(x) for x in self._chain_recorder)
        return np.asarray(crossings(t, v, self.SPIKE_THRESHOLD_MV, 0.0))
