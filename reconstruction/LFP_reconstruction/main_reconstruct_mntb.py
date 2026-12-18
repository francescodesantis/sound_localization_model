#!/usr/bin/env python3
"""Near-field LFP of the MNTB principal-cell population.

Each principal cell is driven by one calyx of Held from the contralateral GBC
(GBC_{contra} -> MNTB_{side}). This is the postsynaptic field; the calyx
presynaptic terminal (prespike) is not modelled. The GBC axon crossing the
midline belongs to the AVCN generator.

  mpiexec -n 4 python LFP_reconstruction/main_reconstruct_mntb.py --pic-file RESULTS/<f>.pic \
      --angle 0 --side L --n-cells 3600

Outputs: RESULTS/lfp_tmp/output_mntb_<stem>_<stimulus>_<side>/.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import hybridLFPy

from recon_core.utils import paths
from recon_core.config import params as P
from recon_core.config import mntb_axon
from recon_core.physics.population import ReconstructionPopulation, PointSourcePotential
from LFP_reconstruction import figures
from recon_core.utils.mpi_utils import (COMM, RANK, broadcast_from_root,
                                  load_mechanisms, set_temperature)

MNTB_DIR = paths.MNTB_MODELS_DIR


def hoc_file(side):
    """The MNTB cell with its axon, per side (models/mntb/build_mntb_axon.py:
    the left hoc is the model-z mirror of the right)."""
    return os.path.join(MNTB_DIR, mntb_axon.HOC[side])


# namntb, klt/kht/ih_mntb live in models/mntb; models/mso is loaded too
# (other nuclei's mechanisms, no clash).
load_mechanisms(MNTB_DIR, paths.MSO_MODELS_DIR)
set_temperature(P.BODY_TEMPERATURE_C)

DT, TSTOP = P.DT, P.TSTOP
V_INIT = P.MNTB_V_INIT
N_MNTB_TOTAL = P.N_MNTB_TOTAL

ELLIPSE_RADIUS_X, ELLIPSE_RADIUS_Y = P.MNTB_RADIUS_X, P.MNTB_RADIUS_Y

N_CH = P.N_CH
PROBE_Z = P.probe_z(P.MNTB_PROBE_HALF_SPAN)   # brackets the ±67 µm dendrite tips
PROBE_X = np.zeros(N_CH)
PROBE_Y = np.zeros(N_CH)
SIGMA = P.SIGMA_EXTRACELLULAR

LAYER_BOUNDARIES = P.MNTB_LAYERS


# ---------------------------------------------------------------------------
# MNTBPopulation subclass
# ---------------------------------------------------------------------------
class MNTBPopulation(ReconstructionPopulation):
    """MNTB principal cell, driven by one giant calyx from the contralateral GBC."""

    PER_POP_SYN = P.MNTB_SYNAPSES
    N_POST_TOTAL = N_MNTB_TOTAL

    def select_synapse_idx(self, cell, pop_type, idx, layer, rng):
        """The calyx of Held is axosomatic: it engulfs the soma, so place it there."""
        soma_segs = cell.get_idx('soma')
        if pop_type == 'GBC' and len(soma_segs) > 0:
            return rng.choice(soma_segs, size=len(idx),
                              replace=True).astype('int32')
        return idx

    def draw_rand_pos(self, radius_x=ELLIPSE_RADIUS_X, radius_y=ELLIPSE_RADIUS_Y,
                      z_min=0.0, z_max=0.0, min_cell_interdist=1.0, **kwargs):
        """Fill the MNTB disk (z collapsed), ordered tonotopically along x.

        Model +x is lateral on both sides (ROTATION_MNTB) and high CF is medial,
        so cells are returned in DESCENDING x: index 0 (lowest CF) is the most
        lateral. The index -> GBC input mapping (post_index) is by index, so it
        is unchanged.

        The disk stays in the model x-y plane: hybridLFPy assigns synapses by
        the absolute z of each segment (MNTB_LAYERS), so moving cells off z = 0
        would strip their inputs. Its long axis (model y) is therefore not the
        rostrocaudal axis; positions enter only the near-field LFP, not the
        whole-cell dipole records.
        """
        flat = self.rejection_sample_ellipse(
            extents={'x': (-radius_x, radius_x), 'y': (-radius_y, radius_y),
                     'z': (z_min, z_max)},
            sample_order=('x', 'y', 'z'), ellipse_axes=('x', 'y'),
            min_cell_interdist=min_cell_interdist, sort_axis='x')
        return flat[::-1]


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser(description='MNTB LFP reconstruction')
    parser.add_argument('--pic-file', type=str, default=None, dest='pic_file')
    parser.add_argument('--angle',    type=int, default=0)
    parser.add_argument('--side',     type=str, default='L', choices=['L', 'R'])
    parser.add_argument('--n-cells',  type=int, default=100, dest='n_cells')
    parser.add_argument('--n-single', type=int, default=5, dest='n_single')
    args = parser.parse_args()

    side        = args.side
    contra_side = 'R' if side == 'L' else 'L'
    pic_file    = paths.resolve_pic(args.pic_file)

    from LFP_reconstruction.main_reconstruct import _extract_spikes

    meta = broadcast_from_root(
        lambda: _extract_spikes(args.angle, side, pic_file=pic_file))

    # The MNTB is driven by the contralateral GBC, since the calyx decussates.
    X_pops      = [f'GBC_{contra_side}']
    k_yxl_local = P.MNTB_CONVERGENCE     # dend_A, dend_B, soma <- 1 calyx on soma
    j_yx_local  = P.MNTB_J_YX
    tau_yx_local = P.MNTB_TAU_YX
    syn_delay_loc   = P.MNTB_DELAYS
    syn_delay_scale = [None]

    stem       = paths.pic_stem(pic_file)
    spikes_dir = paths.spikes_dir_for(stem, args.angle, side)
    output_dir = paths.make_output_dirs(paths.output_dir_for(
        'lfp', stem, f'angle{args.angle}', side, prefix='mntb'))

    k_arr         = np.array(k_yxl_local)
    n_syn_per_pop = {X: int(k_arr[:, j].sum()) for j, X in enumerate(X_pops)}

    _run_population(
        MNTBPopulation, hoc_file(side), X_pops, meta, spikes_dir, output_dir,
        k_yxl_local, j_yx_local, tau_yx_local, syn_delay_loc, syn_delay_scale,
        n_syn_per_pop, args, seed=46, title='MNTB', fig_prefix='mntb',
        per_pop_syn=None, v_init=V_INIT)


def _run_population(PopClass, hoc_file, X_pops, meta, spikes_dir, output_dir,
                    k_yxl_local, j_yx_local, tau_yx_local, syn_delay_loc,
                    syn_delay_scale, n_syn_per_pop, args, seed, title, fig_prefix,
                    per_pop_syn=None, v_init=V_INIT):
    """Shared hybridLFPy run and plotting for a hand-written-hoc population."""
    side = args.side
    networkSim = hybridLFPy.CachedNetwork(
        simtime=TSTOP, dt=DT, spike_output_path=spikes_dir,
        label='spikes', ext='gdf',
        GIDs={X: [meta[X]['first_gid'], meta[X]['n_neurons']] for X in X_pops},
        X=X_pops,
    )
    # t = 0 sample replaced before decimate (population.PointSourcePotential).
    probe = PointSourcePotential(
        cell=None, x=PROBE_X, y=PROBE_Y, z=PROBE_Z, sigma=SIGMA)

    pop_label = f'{title}_{side}'
    pop = PopClass(
        n_syn_per_pop=n_syn_per_pop, y=pop_label,
        cellParams={'morphology': hoc_file, 'passive': False, 'v_init': v_init,
                    'dt': DT, 'tstart': 0., 'tstop': TSTOP, 'nsegs_method': None},
        # No random rotation: the axon points at the LSO / MSO; a z rotation
        # would swing it off its targets.
        rand_rot_axis=[],
        simulationParams={'rec_imem': True},
        populationParams={'number': args.n_cells,
                          'radius': ELLIPSE_RADIUS_Y,
                          'radius_x': ELLIPSE_RADIUS_X, 'radius_y': ELLIPSE_RADIUS_Y,
                          'z_min': 0.0, 'z_max': 0.0, 'min_cell_interdist': 1.0,
                          'min_r': np.array([[0.], [0.]])},
        layerBoundaries=LAYER_BOUNDARIES, probes=[probe], savelist=['somapos'],
        savefolder=output_dir, dt_output=DT, POPULATIONSEED=seed, X=X_pops,
        networkSim=networkSim, k_yXL=k_yxl_local,
        synParams={'section': 'allsec', 'syntype': 'Exp2Syn'},
        synDelayLoc=syn_delay_loc, synDelayScale=syn_delay_scale,
        J_yX=j_yx_local, tau_yX=tau_yx_local,
    )
    if per_pop_syn is not None:
        pop.PER_POP_SYN = per_pop_syn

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
        y=[pop_label], dt_output=DT, mapping_Yy=[(pop_label, pop_label)],
        savelist=['somapos'], probes=[probe], savefolder=output_dir)
    if RANK == 0:
        postproc.run()
    COMM.Barrier()

    if RANK == 0:
        figures.plot_all(output_dir, (PROBE_X, PROBE_Y, PROBE_Z), side, args.angle,
                         args.n_cells, figures.FigureStyle(name=title,
                                                           file_prefix=fig_prefix),
                         stimulus_freq=meta.get('stim_freq_hz'),
                         single_contribs=single_contribs, soma_pos=soma_pos,
                         cell_gids=cell_indices, dt_ms=DT)


if __name__ == '__main__':
    main()
