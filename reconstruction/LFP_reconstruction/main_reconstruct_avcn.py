#!/usr/bin/env python3
"""Near-field LFP of the AVCN globular bushy cell (GBC) population (hybridLFPy).

Morphology: the VCN_c09 EM reconstruction (models/avcn/morphology/), decorated
at build time with cnmodel XM13_nacncoop Type II channels
(gbc_biophysics.decorate_gbc). Drive: ANF_{side} endbulbs of Held (20 per
cell, NEST ANFs2GBCs), placed 70% soma, 20% proximal dendrite, 10% hillock
and AIS (gbc_biophysics.weighted_endbulb_idx).

  mpiexec -n 4 python LFP_reconstruction/main_reconstruct_avcn.py --pic-file RESULTS/<f>.pic \
      --angle 0 --side L --n-cells 3600

Outputs: RESULTS/lfp_tmp/output_avcn_<stem>_<stimulus>_<side>/ (LFP and figures).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import LFPy
import hybridLFPy

from recon_core.config import params as P
from recon_core.utils import paths
from recon_core.physics import tree_dipole
from recon_core.physics.population import (ReconstructionPopulation, PointSourcePotential,
                                           presettle)
from LFP_reconstruction import figures
from recon_core.utils.mpi_utils import (COMM, RANK, broadcast_from_root,
                                  load_mechanisms, set_temperature)

AVCN_DIR = paths.AVCN_MODELS_DIR
sys.path.insert(0, AVCN_DIR)
import gbc_biophysics  # noqa: E402

# AVCN mechanisms only: their SUFFIXes collide with models/mso.
load_mechanisms(AVCN_DIR)
set_temperature(P.BODY_TEMPERATURE_C)

STICK_HOC = os.path.join(AVCN_DIR, 'morphology', 'bushy_stick.hoc')
# Default is the Dryad EM reconstruction (mesh-inflated, accurate surface areas).
# --hoc-file picks another VCN_c* cell, or STICK_HOC for a fast smoke test.
HOC_FILE = os.path.join(AVCN_DIR, 'morphology', 'dryad',
                        'VCN_c09_Full_MeshInflate.hoc')


def _decorate(cell):
    """LFPy custom_fun: apply cnmodel GBC channel densities. nseg set by LFPy."""
    gbc_biophysics.decorate_gbc(cell, set_nseg=False)


DT, TSTOP = P.DT, P.TSTOP
V_INIT = P.GBC_V_INIT
N_CELLS = 100                     # default representative count for a quick run
N_GBC_TOTAL = P.N_GBC_TOTAL
N_ENDBULBS = P.GBC_ENDBULBS

ELLIPSE_RADIUS_X, ELLIPSE_RADIUS_Y = P.AVCN_RADIUS_X, P.GBC_RADIUS_Y

N_CH = P.N_CH
PROBE_Z = P.probe_z(P.AVCN_PROBE_HALF_SPAN)
PROBE_X = np.zeros(N_CH)
PROBE_Y = np.zeros(N_CH)
SIGMA = P.SIGMA_EXTRACELLULAR

#: Per side {'R': ..., 'L': ...}: ROTATION_AVCN mirrors x and z, so the left and
#: right model-frame targets differ.
AXON_TARGET = P.AVCN_AXON_TARGET
LAYER_BOUNDARIES = P.AVCN_LAYERS
K_YXL = P.GBC_CONVERGENCE
SYN_DELAY_LOC = P.GBC_DELAYS
SYN_DELAY_SCALE = P.SYN_DELAY_SCALE

# blank_onset_ms (figure only) hides the first 0.2 ms of post-init relaxation
# of this cell, which does not pre-settle.
FIGURE_STYLE = figures.FigureStyle(name='AVCN (GBC)', file_prefix='avcn',
                                   trace_gain=60.0, blank_onset_ms=0.2)


# ---------------------------------------------------------------------------
# AVCNPopulation subclass
# ---------------------------------------------------------------------------
class AVCNPopulation(ReconstructionPopulation):
    """Bushy cells driven by ANF endbulbs of Held.

    Serves both bushy types: the globular cell (20 modified endbulbs, EM
    morphology) and the spherical cell (3 large axosomatic endbulbs, its own
    morphology and channel densities). They differ only in the constructor
    arguments, so main_reconstruct_sbc.py is a parameter set, not a class.
    """

    PER_POP_SYN = P.GBC_SYNAPSES
    N_POST_TOTAL = N_GBC_TOTAL

    def __init__(self, n_syn_per_pop=None, axon_target=None,
                 n_post_total=N_GBC_TOTAL, n_endbulbs=N_ENDBULBS,
                 endbulb_weights=None, per_pop_syn=None, **kwargs):
        self.axon_target = axon_target        # unit vector in model coords, or None
        self.N_POST_TOTAL = n_post_total
        self.DEFAULT_N_SRC = n_endbulbs
        self.n_endbulbs = n_endbulbs
        self.endbulb_weights = endbulb_weights   # compartment split; None = GBC default
        super().__init__(n_syn_per_pop=n_syn_per_pop, per_pop_syn=per_pop_syn, **kwargs)

    def set_rotations(self):
        """Give every cell the same rotation, aligning its axon to axon_target.

        Replaces hybridLFPy's random per-cell rotation. The GBC axons all cross
        the midline in one direction, so their axial currents have to summate
        rather than average away; a random spin would cancel the dipole this
        population exists to produce. With axon_target=None the parent
        behaviour (identity) is restored.
        """
        if self.axon_target is None:
            return super().set_rotations()

        if RANK == 0:
            trial_params = {k: v for k, v in self.cellParams.items()
                            if k not in ('custom_fun', 'custom_fun_args')}
            cell = LFPy.Cell(**trial_params)
            native = gbc_biophysics.native_axon_direction(cell)
            if native is None:
                print('[AVCN] no axon compartment found; skipping axon alignment')
                rot = {}
            else:
                rot = gbc_biophysics.lfpy_align_angles(native, self.axon_target)
            rotations = [dict(rot) for _ in range(self.POPULATION_SIZE)]
        else:
            rotations = None
        return COMM.bcast(rotations, root=0)

    def select_synapse_idx(self, cell, pop_type, idx, layer, rng):
        """Endbulbs land on the soma and proximal dendrite, per endbulb_weights."""
        return gbc_biophysics.weighted_endbulb_idx(cell, len(idx),
                                                   weights=self.endbulb_weights,
                                                   rng=rng)

    def draw_rand_pos(self, radius_x=ELLIPSE_RADIUS_X, radius_y=ELLIPSE_RADIUS_Y,
                      z_min=0.0, z_max=0.0, min_cell_interdist=1.0, **kwargs):
        """Fill the AVCN elliptic cylinder, ordered tonotopically along x."""
        return self.rejection_sample_ellipse(
            extents={'x': (-radius_x, radius_x), 'y': (-radius_y, radius_y),
                     'z': (z_min, z_max)},
            sample_order=('x', 'y', 'z'), ellipse_axes=('x', 'y'),
            min_cell_interdist=min_cell_interdist, sort_axis='x')



# ---------------------------------------------------------------------------
# Grouped GBC generator: two edge-grouped dipoles (GBCsoma, GBCaxon) instead of
# one whole-cell one. See recon_core/physics/tree_dipole.py for why grouping EDGES is
# valid where grouping SEGMENTS is not.
# ---------------------------------------------------------------------------
class GroupedDipoleMixin:
    """Write per-compartment-group dipoles into self.output.

    hybridLFPy computes probe output as M @ imem keyed by probe class name, which
    cannot express an edge-grouped decomposition, so cellsim is overridden: a
    fork of hybridLFPy.Population.cellsim that keeps the decimate step and the
    float32 cast, so the groups sum to the whole-cell dipole exactly.
    """

    #: {output key: tuple of compartment classes}
    GROUPS = {}

    #: Start of every cell's imem that is blanked before decimation: the cell
    #: starts off equilibrium and the first step carries unbalanced charge. No
    #: synaptic current can precede the shortest endbulb delay.
    SETTLE_MS = min(P.GBC_DELAYS[0], P.SBC_DELAYS[0])

    def _tree(self, cell):
        """(parents, order, classes, pos_mid), recomputed per cell.

        NEURON sections are rebuilt for every cell, so the cached arrays would
        dangle; measured at 3 ms against a ~1 s simulation, so not worth caching.
        """
        parents = tree_dipole.segment_parents(cell)
        order = tree_dipole.topological_order(parents)
        classes = gbc_biophysics.segment_compartment_classes(cell)
        pos_mid = np.c_[cell.x.mean(-1), cell.y.mean(-1), cell.z.mean(-1)]
        return parents, order, classes, pos_mid

    def cellsim(self, cellindex, return_just_cell=False):
        import scipy.signal as ss
        cell = LFPy.Cell(**self.cellParams)
        cell.set_pos(**self.pop_soma_pos[cellindex])
        cell.set_rotation(**self.rotations[cellindex])
        if return_just_cell:
            return cell

        self.insert_all_synapses(cellindex, cell)
        for probe in self.probes:
            probe.cell = cell
        # Chain hook: a spike-emitting subclass attaches its recorder here (the
        # cell is deleted before cellsim returns).
        if hasattr(self, '_chain_prepare'):
            self._chain_prepare(cell)
        # Pre-settle (PRESETTLE_MS, GBC: nodal K+ leak): at rest at t = 0.
        fih = presettle(self.PRESETTLE_MS)
        cell.simulate(**self.simulationParams)          # rec_imem=True
        fih = None
        if hasattr(self, '_chain_collect'):
            self._chain_collect(cellindex)
        # Resting DC (soma -> axon loop of the nodal leak) removed, as the
        # MSO/LSO remove_resting: the value at the last blanked sample.
        n_rest = int(round(self.SETTLE_MS / cell.dt))
        if self.PRESETTLE_MS > 0:
            cell.imem = cell.imem - cell.imem[:, n_rest - 1:n_rest]
        cell.imem[:, :n_rest] = 0.0

        # Probes are still honoured: a plain CurrentDipoleMoment gives the
        # whole-cell reference the groups must sum to. A probe with
        # transform(imem) goes through it, as in ReconstructionPopulation.cellsim
        # (population.PointSourcePotential: t = 0 sample := sample 1; here
        # imem's settle window, sample 0 included, is already zero).
        for probe in self.probes:
            probe.data = (probe.transform(cell.imem) if hasattr(probe, 'transform')
                          else probe.get_transformation_matrix() @ cell.imem)
            probe.data = ss.decimate(probe.data,
                                     q=self.decimatefrac).astype(np.float32)
            probe.cell = None
            self.output[cellindex][probe.__class__.__name__] = probe.data.copy()

        parents, order, classes, pos_mid = self._tree(cell)
        moments, centroids, weights = tree_dipole.group_dipoles(
            cell.imem, pos_mid, parents, classes, self.GROUPS, order)

        for key in self.GROUPS:
            self.output[cellindex][key] = ss.decimate(
                moments[key], q=self.decimatefrac).astype(np.float32)
            # weighted so the population centroid is a weighted mean after
            # summing; divided by the summed weight on rank 0.
            self.output[cellindex][key + '__c'] = (
                centroids[key] * weights[key]).astype(np.float64)
            self.output[cellindex][key + '__w'] = np.float64(weights[key])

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

        cell.__del__()


class GBCGroupedPopulation(GroupedDipoleMixin, AVCNPopulation):
    """The GBC population: one endbulb-driven run, imem partitioned over the tree
    into GBCsoma and GBCaxon (recon_core/physics/tree_dipole.py).

    The groups are disjoint and cover every compartment class, so their sum is
    the whole-cell moment to float precision. Synaptic and spike-related current
    within the somatodendritic compartments are not separated.
    """

    GROUPS = {'GBCsoma': gbc_biophysics.GBC_SPIKE_CLASSES,
              'GBCaxon': gbc_biophysics.GBC_TRUNK_CLASSES}
    #: nodal K+ leak: the cell must be at rest at t = 0 (params.GBC_PRESETTLE_MS)
    PRESETTLE_MS = P.GBC_PRESETTLE_MS


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='AVCN (GBC) LFP reconstruction')
    parser.add_argument('--pic-file', type=str, default=None, dest='pic_file')
    parser.add_argument('--angle',    type=int, default=0)
    parser.add_argument('--side',     type=str, default='L', choices=['L', 'R'])
    parser.add_argument('--n-cells',  type=int, default=N_CELLS, dest='n_cells')
    parser.add_argument('--n-single', type=int, default=5, dest='n_single')
    parser.add_argument('--hoc-file', type=str, default=HOC_FILE, dest='hoc_file',
                        help='GBC morphology hoc (default: VCN_c09 EM reconstruction)')
    args = parser.parse_args()

    side     = args.side
    pic_file = paths.resolve_pic(args.pic_file)

    from LFP_reconstruction.main_reconstruct import _extract_spikes

    meta = broadcast_from_root(
        lambda: _extract_spikes(args.angle, side, pic_file=pic_file))

    X_pops        = [f'ANF_{side}']
    k_yxl_local   = K_YXL
    j_yx_local    = [AVCNPopulation.PER_POP_SYN['ANF']['weight']]
    tau_yx_local  = [AVCNPopulation.PER_POP_SYN['ANF']['tau2']]

    stem       = paths.pic_stem(pic_file)
    spikes_dir = paths.spikes_dir_for(stem, args.angle, side)
    output_dir = paths.make_output_dirs(paths.output_dir_for(
        'lfp', stem, f'angle{args.angle}', side, prefix='avcn'))

    k_arr         = np.array(k_yxl_local)
    n_syn_per_pop = {X: int(k_arr[:, j].sum()) for j, X in enumerate(X_pops)}

    networkSim = hybridLFPy.CachedNetwork(
        simtime=TSTOP, dt=DT,
        spike_output_path=spikes_dir,
        label='spikes', ext='gdf',
        GIDs={X: [meta[X]['first_gid'], meta[X]['n_neurons']] for X in X_pops},
        X=X_pops,
    )
    # t = 0 sample replaced before decimate (population.PointSourcePotential).
    probe = PointSourcePotential(
        cell=None, x=PROBE_X, y=PROBE_Y, z=PROBE_Z, sigma=SIGMA,
    )
    pop_label = f'AVCN_{side}'
    pop = AVCNPopulation(
        n_syn_per_pop=n_syn_per_pop,
        axon_target=AXON_TARGET[side],   # atlas chord to the contra MNTB
        y=pop_label,
        cellParams={
            'morphology': args.hoc_file, 'passive': False, 'v_init': V_INIT,
            'dt': DT, 'tstart': 0., 'tstop': TSTOP,
            'nsegs_method': 'lambda_f', 'lambda_f': 100,
            'custom_fun': [_decorate], 'custom_fun_args': [{}],
        },
        rand_rot_axis=[],   # deterministic ventromedial axon orientation instead
        simulationParams={'rec_imem': True},
        populationParams={
            'number':   args.n_cells,
            'radius':   ELLIPSE_RADIUS_Y,
            'radius_x': ELLIPSE_RADIUS_X,
            'radius_y': ELLIPSE_RADIUS_Y,
            'z_min': 0.0, 'z_max': 0.0, 'min_cell_interdist': 1.0,
            'min_r': np.array([[0.], [0.]]),
        },
        layerBoundaries=LAYER_BOUNDARIES,
        probes=[probe],
        savelist=['somapos'],
        savefolder=output_dir,
        dt_output=DT,
        POPULATIONSEED=44,
        X=X_pops,
        networkSim=networkSim,
        k_yXL=k_yxl_local,
        synParams={'section': 'allsec', 'syntype': 'Exp2Syn'},
        synDelayLoc=SYN_DELAY_LOC,
        synDelayScale=SYN_DELAY_SCALE,
        J_yX=j_yx_local,
        tau_yX=tau_yx_local,
    )

    pop.run()
    COMM.Barrier()

    # Single-cell panels: the same cells whatever the rank count (rank 0 only).
    sample = pop.single_cell_sample(args.n_single, 'PointSourcePotential')
    cell_indices, single_contribs, soma_pos = [], None, None
    if sample is not None and sample[0]:
        cell_indices, single_contribs, soma_pos = sample
        single_contribs = single_contribs * 1e3     # (n, n_ch, n_t) uV

    pop.collect_data()
    COMM.Barrier()

    postproc = hybridLFPy.PostProcess(
        y=[pop_label], dt_output=DT,
        mapping_Yy=[(pop_label, pop_label)],
        savelist=['somapos'], probes=[probe],
        savefolder=output_dir,
    )
    if RANK == 0:
        postproc.run()
    COMM.Barrier()

    if RANK == 0:
        figures.plot_all(output_dir, (PROBE_X, PROBE_Y, PROBE_Z), side, args.angle,
                         args.n_cells, FIGURE_STYLE,
                         stimulus_freq=meta.get('stim_freq_hz'),
                         single_contribs=single_contribs, soma_pos=soma_pos,
                         cell_gids=cell_indices, dt_ms=DT)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    main()
