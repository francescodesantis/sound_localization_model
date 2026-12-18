#!/usr/bin/env python3
"""Near-field LFP of the LSO population (hybridLFPy).

Drive (NEST network):
  SBC_{side}   -> LSO_{side}  excitatory, ipsilateral, 40 synapses/cell
  MNTBC_{side} -> LSO_{side}  inhibitory, ipsilateral,  8 synapses/cell

  mpiexec -n 4 python LFP_reconstruction/main_reconstruct_lso.py --pic-file RESULTS/<f>.pic \
      --angle 0 --side L [--n-cells N] [--n-single 5]

Outputs: RESULTS/lfp_tmp/output_lso_<stem>_<stimulus>_<side>/ (LFP and figures).

Every segment of the CUT cell contributes, the trunk stub and its sealed end
included (see main_reconstruct.py); no axon record. Each cell is its
route's cut cell (ROUTE_HOC); its spikes at trunk_node[0] are written as
spikes-LSO_<side>-0.gdf (full N only).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import hybridLFPy

from recon_core.config import params as P
from recon_core.utils import paths
from recon_core.physics.population import (ReconstructionPopulation, PointSourcePotential,
                                           post_index)
from NEURON_chain.emitter import AxonSpikeRecorderMixin
from LFP_reconstruction import figures
from recon_core.utils.mpi_utils import (COMM, RANK, broadcast_from_root,
                                  load_mechanisms, set_temperature)

load_mechanisms(paths.MSO_MODELS_DIR)
set_temperature(P.BODY_TEMPERATURE_C)

# One morphology per side: the left cell is the mirror of the right (model x
# negated), which keeps tonotopy and the dendritic tilt mirror-symmetric.
HOC_STUB = {s: os.path.join(paths.MSO_MODELS_DIR, f)
            for s, f in (('R', 'lso_model_active_right.hoc'),
                         ('L', 'lso_model_active_left.hoc'))}
HOC_FILE = HOC_STUB['R']            # kept for callers that import the default

# Cut hoc per (route, side), from models/mso/build_lso_axon.HOC_CUT: uncrossed
# and bilateral cells use HOC_STUB's files, crossed cells their own cut cell.
if paths.MSO_MODELS_DIR not in sys.path:
    sys.path.insert(0, paths.MSO_MODELS_DIR)
from build_lso_axon import HOC_CUT as _HOC_CUT                    # noqa: E402
ROUTE_HOC = {r: {s: os.path.join(paths.MSO_MODELS_DIR, f) for s, f in d.items()}
             for r, d in _HOC_CUT.items()}
assert ROUTE_HOC['uncrossed'] == HOC_STUB

#: Second entry of the route stream's seed, np.random.default_rng([POPULATIONSEED,
#: LSO_ROUTE_STREAM]): routes never draw from the global NumPy generator, whose
#: draw order fixes cell positions and synapse placement.
LSO_ROUTE_STREAM = 42

#: Monaural silencing of the LSO inputs [SBC_ipsi, MNTBC_ipsi] by side
#: condition (see main_reconstruct.MSO_SILENCED): the ipsi ear drives the
#: SBC excitation, the contra ear the MNTBC inhibition. The one table every
#: LSO pipeline (NEST-driven ABR, LFP, chain) uses.
LSO_SILENCED = {'ipsilateral': (1,), 'contralateral': (0,)}


def lso_route(cf_index, n_total, rng):
    """Route of one LSO cell: 'uncrossed', 'crossed' or 'bilateral'.

    cf_index  tonotopic index in the full NEST population (0 = lowest CF)
    n_total   size of that population (P.N_LSO_TOTAL)
    rng       numpy Generator; ONE uniform draw per call, so a population drawn
              cell by cell from one seeded Generator is deterministic.

    The CF third is floor(3 cf_index / n_total); p(route | third) comes from
    P.lso_route_probabilities() (Mellott 2022 + the 3% bilateral). NEURON-free.
    """
    third = min(2, (3 * int(cf_index)) // int(n_total))
    p_unc, p_cr, _ = P.lso_route_probabilities()[third]
    u = rng.random()
    if u < p_unc:
        return 'uncrossed'
    if u < p_unc + p_cr:
        return 'crossed'
    return 'bilateral'


def lso_routes(n_sim, population_seed, n_total=None):
    """Routes of an n_sim-cell population, cell i at post_index(i)."""
    n_total = P.N_LSO_TOTAL if n_total is None else n_total
    rng = np.random.default_rng([int(population_seed), LSO_ROUTE_STREAM])
    return [lso_route(post_index(i, n_sim, n_total), n_total, rng)
            for i in range(n_sim)]

DT, TSTOP = P.DT, P.TSTOP

# Pre-stimulus window, the MSO's rule (main_reconstruct.SETTLE_MS): the earliest
# arrival over the active LSO inputs, SBC (ANFs2SBCs + SBC->LSO) or MNTBC
# (ANFs2GBCs + GBCs2MNTBCs + MNTB->LSO). The ABR blanks it and remove_resting
# takes the resting DC at its last sample; the chain applies the same rule to
# its own delays (NEURON_chain.runner NUCLEI['LSO']['settle_ms']).
_D = P.BRAINSTEM.SYN_DELAYS
SETTLE_MS = min(_D.ANFs2SBCs + P.LSO_DELAYS[0],
                _D.ANFs2GBCs + _D.GBCs2MNTBCs + P.LSO_DELAYS[1])
V_INIT = P.LSO_V_INIT
N_LSO_TOTAL = P.N_LSO_TOTAL

HALF_HEIGHT_Y = P.LSO_HALF_HEIGHT_Y
RADIUS_X = P.LSO_RADIUS_X
RADIUS_Z = P.LSO_RADIUS_Z
# populationParams keys only; draw_rand_pos uses the constants above directly,
# so the radius_x/radius_y passed through hybridLFPy are not authoritative.
ELLIPSE_RADIUS_X = RADIUS_X
ELLIPSE_RADIUS_Y = RADIUS_Z

N_CH = P.N_CH
# Along y, the dendritic axis, so the probe follows the current dipole instead
# of running across the tonotopic gradient. See params.probe_positions().
PROBE_X, PROBE_Y, PROBE_Z = P.probe_positions(P.LSO_PROBE_HALF_SPAN,
                                              P.LSO_PROBE_AXIS)
SIGMA = P.SIGMA_EXTRACELLULAR

LAYER_BOUNDARIES = P.LSO_LAYERS

# Per-channel scaling: the field spans orders of magnitude across the probe,
# so one global scale would flatten most channels.
FIGURE_STYLE = figures.FigureStyle(
    name='LSO', file_prefix='lso', trace_scale='per_channel', trace_gain=0.100,
    probe_axis=P.LSO_PROBE_AXIS,
    index_label=lambda gid, n: f'LSO idx '
    f'{int(round(gid * (N_LSO_TOTAL - 1) / (n - 1))) if n > 1 else 0}')


# ---------------------------------------------------------------------------
# LSOPopulation subclass
# ---------------------------------------------------------------------------
class LSOPopulation(AxonSpikeRecorderMixin, ReconstructionPopulation):
    """LSO: ipsi SBC excitation on the dendrites, MNTBC inhibition on the soma.
    Each cell is built from its route's cut hoc; its spikes are recorded at
    trunk_node[0] (AxonSpikeRecorderMixin), for the axon templates."""

    PER_POP_SYN = P.LSO_SYNAPSES
    PRESETTLE_MS = P.LSO_PRESETTLE_MS
    N_POST_TOTAL = N_LSO_TOTAL

    @property
    def routes(self):
        """Route of every simulated cell (lso_route on a separate seeded
        stream, so it never moves the global draws). Computed once."""
        if getattr(self, '_routes', None) is None:
            self._routes = lso_routes(self.POPULATION_SIZE, self.POPULATIONSEED,
                                      self.N_POST_TOTAL)
        return self._routes

    def cell_params_for(self, cellindex):
        """cellParams with the cut hoc of this cell's route (ROUTE_HOC; the
        side is that of cellParams['morphology'], a HOC_STUB file)."""
        morph = self.cellParams['morphology']
        side = next((s for s, f in HOC_STUB.items() if f == morph), None)
        if side is None:
            raise ValueError(
                f'cellParams morphology {morph!r} is not one of HOC_STUB '
                f'{sorted(HOC_STUB.values())}; the side (and so the route hocs) '
                'cannot be found')
        return dict(self.cellParams,
                    morphology=ROUTE_HOC[self.routes[cellindex]][side])

    def select_synapse_idx(self, cell, pop_type, idx, layer, rng):
        """Place by section name rather than by depth.

        The reoriented nucleus spreads its somas along z, so hybridLFPy's depth
        bands would miss most cells. Excitation goes onto the dendrites with a
        distal bias, inhibition onto the soma as the MNTB's glycinergic
        terminals do.
        """
        dend_segs = np.concatenate([cell.get_idx('dend_A'), cell.get_idx('dend_B')])
        soma_segs = cell.get_idx('soma')

        if pop_type == 'SBC' and len(dend_segs) > 0:
            soma_mid = np.array([cell.x[soma_segs].mean(), cell.y[soma_segs].mean(),
                                 cell.z[soma_segs].mean()])
            seg_mids = np.column_stack([cell.x[dend_segs].mean(axis=1),
                                        cell.y[dend_segs].mean(axis=1),
                                        cell.z[dend_segs].mean(axis=1)])
            dist = np.linalg.norm(seg_mids - soma_mid, axis=1)
            total = dist.sum()
            weights = dist / total if total > 0 else np.ones(len(dist)) / len(dist)
            return rng.choice(dend_segs, size=len(idx), p=weights,
                              replace=True).astype('int32')
        if pop_type == 'MNTBC' and len(soma_segs) > 0:
            return rng.choice(soma_segs, size=len(idx),
                              replace=True).astype('int32')
        return idx

    def draw_rand_pos(self, min_cell_interdist=1.0, **kwargs):
        """Fill the reoriented LSO, ordered mediolaterally (z), low to high CF.

        Geometry comes from the module constants, not from the radius_x/radius_y
        hybridLFPy passes: the long axis is rostrocaudal (y) and the elliptic
        cross-section lies in the x-z plane, so the two do not correspond.
        """
        return self.rejection_sample_ellipse(
            extents={'x': (-RADIUS_X, RADIUS_X), 'z': (-RADIUS_Z, RADIUS_Z),
                     'y': (-HALF_HEIGHT_Y, HALF_HEIGHT_Y)},
            sample_order=('x', 'z', 'y'), ellipse_axes=('x', 'z'),
            min_cell_interdist=min_cell_interdist, sort_axis='z')


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='LSO LFP reconstruction')
    parser.add_argument('--pic-file', type=str,  default=None, dest='pic_file')
    parser.add_argument('--angle',    type=int,  default=0)
    parser.add_argument('--side',     type=str,  default='L', choices=['L', 'R'])
    parser.add_argument('--n-cells',  type=int,  default=N_LSO_TOTAL, dest='n_cells')
    parser.add_argument('--n-single', type=int,  default=5,  dest='n_single')
    parser.add_argument('--condition', type=str, default='binaural',
                        choices=['binaural', 'ipsilateral', 'contralateral'],
                        help='binaural=both; ipsilateral=silence MNTBC; contralateral=silence SBC')
    parser.add_argument('--itd-us', type=float, default=None, dest='itd_us',
                        help='Select an artificial-ITD condition (µs). Overrides '
                             '--angle; pic key looked up in seconds (µs*1e-6).')
    parser.add_argument('--ild-db', type=float, default=None, dest='ild_db',
                        help='Select an artificial-ILD condition (dB). Overrides '
                             '--itd-us/--angle; pic key looked up in dB.')
    args = parser.parse_args()

    side = args.side

    pic_file = paths.resolve_pic(args.pic_file)
    cond_val, cond_label = paths.condition_key(args.angle, args.itd_us, args.ild_db)

    # Reuse the same spikes directory as the MSO script (same pops extracted).
    from LFP_reconstruction.main_reconstruct import _extract_spikes

    meta = broadcast_from_root(
        lambda: _extract_spikes(cond_val, side, pic_file=pic_file))

    X_pops = [f'SBC_{side}', f'MNTBC_{side}']

    # Single layer: 40 SBC on the dendrites and 8 MNTBC on the soma, placed
    # by the section-name override in LSOPopulation.insert_all_synapses.
    from LFP_reconstruction.main_reconstruct import silence_k_yxl
    k_yxl_local = silence_k_yxl(P.LSO_CONVERGENCE, args.condition, LSO_SILENCED)

    stem       = paths.pic_stem(pic_file)
    spikes_dir = paths.spikes_dir_for(stem, cond_val, side)
    cond_tag   = '' if args.condition == 'binaural' else f'_cond_{args.condition}'
    output_dir = paths.make_output_dirs(paths.output_dir_for(
        'lfp', stem, cond_label, side, prefix='lso', suffix=cond_tag))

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
    pop_label = f'LSO_{side}'
    pop = LSOPopulation(
        n_syn_per_pop=n_syn_per_pop,
        y=pop_label,
        cellParams={
            'morphology': HOC_STUB[side], 'passive': False, 'v_init': V_INIT,
            'dt': DT, 'tstart': 0., 'tstop': TSTOP, 'nsegs_method': None,
        },
        # spin about the dendritic axis: randomises the cells without
        # touching the dipole they carry
        rand_rot_axis=['y'],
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
        POPULATIONSEED=43,
        X=X_pops,
        networkSim=networkSim,
        k_yXL=k_yxl_local,
        synParams={'section': 'allsec', 'syntype': 'Exp2Syn'},
        synDelayLoc=P.LSO_DELAYS,
        synDelayScale=[None, None],
        J_yX=P.LSO_J_YX,
        tau_yX=P.LSO_TAU_YX,
    )

    pop.run()
    COMM.Barrier()
    pop.collect_spikes(output_dir, args.n_cells)    # every rank

    # Resting DC of each cell (axon loop) removed before anything is summed,
    # as the MSO (main_reconstruct.remove_resting).
    from LFP_reconstruction.main_reconstruct import remove_resting
    n_rest = int(round(SETTLE_MS / DT))
    for i in pop.RANK_CELLINDICES:
        rec = pop.output[i]['PointSourcePotential']
        pop.output[i]['PointSourcePotential'] = remove_resting(
            rec, n_rest, blank=False).astype(rec.dtype)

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

if __name__ == '__main__':
    main()
