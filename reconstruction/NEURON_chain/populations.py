"""Populations of the NEURON chain: the existing cell populations plus spike
publishing (SpikeRecorderMixin).

Each class subclasses the population the NEST-driven pipeline uses; the
morphologies, biophysics and synapse placement are unchanged. The SBC is
AVCNPopulation with SBC morphology and synapses. The hooks are called from
GroupedDipoleMixin.cellsim (GBC) or ReconstructionPopulation.cellsim (the
others). SpikeRecorderMixin comes first in the MRO. Spike thresholds are per
recording site (params.SOMA/NODE_SPIKE_THRESHOLD_MV). The MNTB records at its
two axon terminals and emits one train per target.
"""

import sys

import numpy as np
from neuron import h

from recon_core.config import params as _P
from recon_core.utils import paths
from recon_core.utils.mpi_utils import RANK

sys.path.insert(0, paths.AVCN_MODELS_DIR)
sys.path.insert(0, paths.MNTB_MODELS_DIR)
import gbc_biophysics                                          # noqa: E402
import build_mntb_axon                                         # noqa: E402

from LFP_reconstruction.main_reconstruct_avcn import (AVCNPopulation,       # noqa: E402
                                                     GBCGroupedPopulation)
from LFP_reconstruction.main_reconstruct_mntb import MNTBPopulation         # noqa: E402
from LFP_reconstruction.main_reconstruct import MSOPopulation               # noqa: E402
from LFP_reconstruction.main_reconstruct_lso import LSOPopulation           # noqa: E402

from NEURON_chain.emitter import SpikeRecorderMixin                        # noqa: E402


# ---------------------------------------------------------------------------
# AVCN
# ---------------------------------------------------------------------------
class ChainGBCPopulation(SpikeRecorderMixin, GBCGroupedPopulation):
    """Stage 1. Endbulb-driven, recorded as two edge groups; spikes taken at the
    calyx neck's distal end, so the axonal crossing and the invasion of the
    terminal are inside the spike time: the calyx synapse delay
    (GBC_MNTB_SYNAPTIC_MS, Fedchyshyn & Wang 2007) runs from the terminal.
    """

    RECORD_CLASSES = ('calyxneck',)
    RECORD_SELECT = 'distal'
    #: axonal threshold, not soma: the record site is the unmyelinated neck.
    SPIKE_THRESHOLD_MV = _P.NODE_SPIKE_THRESHOLD_MV
    GROUPS = {'GBCsoma': gbc_biophysics.GBC_SPIKE_CLASSES,
              'GBCaxon': gbc_biophysics.GBC_TRUNK_CLASSES}


class ChainSBCPopulation(SpikeRecorderMixin, AVCNPopulation):
    """Stage 1. Spikes recorded at the soma (the SBC axon is truncated), located
    through the compartment-class map.
    """

    RECORD_CLASSES = ('soma',)
    RECORD_SELECT = 'soma'
    SPIKE_THRESHOLD_MV = _P.SOMA_SPIKE_THRESHOLD_MV

    def emit_all(self, spikes_dir, n_total, labels):
        """SBC_{side} (soma) and the per-target trains SBC2MSOc / SBC2MSOi /
        SBC2LSO_{side}: each cell's soma spikes shifted by its calibre
        variant's transit - the variant mean for that target
        (sbc_axon.variant_offsets); the chain delay carries the mean. A
        collective; {label: metadata} on rank 0."""
        from NEURON_chain import spike_io
        from recon_core.physics import sbc_axon
        by_cell = self.gather_spikes(n_total)
        if RANK != 0:
            return None
        assign = sbc_axon.variant_assignment(n_total)
        off = sbc_axon.variant_offsets()
        out = {}
        for label in labels:
            stem = label.rpartition('_')[0]
            cells = (by_cell if stem == 'SBC' else
                     [np.asarray(t, float) + off[stem][assign[i]] for i, t in enumerate(by_cell)])
            out[label] = spike_io.write_gdf(spikes_dir, label, cells, n_total,
                                            self.SPIKE_THRESHOLD_MV)
        return out


# ---------------------------------------------------------------------------
# MNTB
# ---------------------------------------------------------------------------
class ChainMNTBPopulation(SpikeRecorderMixin, MNTBPopulation):
    """Stage 2. Driven by the chained contralateral GBC. Spikes are recorded at
    the two axon terminals (build_mntb_axon.terminals: the last node of the
    main axon at the LSO and of the MSO branch), so the conduction to each
    target is inside its train. Two trains are emitted, MNTBC2MSO_{side} and
    MNTBC2LSO_{side}. Spike time = upward crossing of NODE_SPIKE_THRESHOLD_MV at
    the terminal node's distal end, interpolated (axon_template.crossings), as
    the builder measures the transit. Sections are found by exact name; a
    missing terminal raises (no fallback record site).
    """

    SPIKE_THRESHOLD_MV = _P.NODE_SPIKE_THRESHOLD_MV
    #: emitted label prefix -> terminal
    SITES = {'MNTBC2MSO': 'mso', 'MNTBC2LSO': 'lso'}

    def _chain_prepare(self, cell):
        lso, mso, _branch = build_mntb_axon.terminals(self.y.rpartition('_')[2])
        want = {'mso': mso, 'lso': lso}
        rec = {'t': h.Vector().record(h._ref_t)}
        for sec in cell.allseclist:
            for site, name in want.items():
                if sec.name() == name:
                    rec[site] = h.Vector().record(sec(1.0)._ref_v)
        missing = [want[s] for s in want if s not in rec]
        if missing:
            raise ValueError(
                f'MNTB terminal section(s) {missing} not in the morphology; do '
                'NOT fall back to another record site -- a silently wrong site '
                'produces a plausible but wrong spike train')
        self._chain_recorder = rec

    def _chain_collect(self, cellindex):
        from recon_core.physics.axon_template import crossings
        rec = self._chain_recorder
        t = np.asarray(rec['t'])
        by_site = getattr(self, '_chain_spikes_by_site', None)
        if by_site is None:
            by_site = self._chain_spikes_by_site = {s: {} for s in self.SITES.values()}
        for site in self.SITES.values():
            by_site[site][cellindex] = np.asarray(
                crossings(t, np.asarray(rec[site]), self.SPIKE_THRESHOLD_MV, 0.0))
        self._chain_recorder = None

    def emit_all(self, spikes_dir, n_total, labels):
        """One GDF per terminal. A collective; {label: metadata} on rank 0."""
        by_site = getattr(self, '_chain_spikes_by_site',
                          {s: {} for s in self.SITES.values()})
        out = {}
        for label in labels:
            self._chain_spikes = by_site[self.SITES[label.rpartition('_')[0]]]
            self.EMIT_LABEL = label
            out[label] = self.emit_spikes(spikes_dir, n_total)
        return out if RANK == 0 else None


# ---------------------------------------------------------------------------
# MSO / LSO
# ---------------------------------------------------------------------------
class ChainMSOPopulation(MSOPopulation):
    """Stage 3, still terminal for the network: no nucleus reads MSO spikes, so
    none are emitted to the chain's spike directory. The cells record spikes
    (MSOPopulation's AxonSpikeRecorderMixin) for the MSO:axon record. The
    MNTB input is the MSO-terminal train, an MNTBC input."""

    X_TYPE_ALIAS = {'MNTBC2MSO': 'MNTBC', 'SBC2MSOc': 'SBC', 'SBC2MSOi': 'SBC'}


class ChainLSOPopulation(LSOPopulation):
    """Stage 3, still terminal for the network, as the MSO; the cells record
    spikes for the LSO:axon record. The MNTB input is the LSO-terminal train."""

    X_TYPE_ALIAS = {'MNTBC2LSO': 'MNTBC', 'SBC2LSO': 'SBC'}
