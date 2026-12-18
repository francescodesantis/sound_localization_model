#!/usr/bin/env python3
"""LSO ABR: population current dipole through the 4-sphere head model.

Ipsilateral SBC excitation on the dendrites and MNTBC inhibition on the soma of
the active LSO cell, each cell its route's cut cell (main_reconstruct_lso.
ROUTE_HOC); the per-cell record is the PROXIMAL edge group (soma ... taper end,
axon_template.ProximalDipoleMoment), which includes synaptic, spike and return
currents. Monaural conditions silence the inputs of the silent ear (--condition).

  mpiexec -n 4 python ABR_reconstruction/main_abr_lso.py --pic-file RESULTS/<f>.pic \
      --angle 0 --side both [--n-cells N] [--condition ...]

Two dipole records per side, written together with one run_id
(axon_template.write_nucleus_records):
  LSO:synaptic  the summed PROXIMAL edge groups
  LSO:axon      the lemniscal axons beyond the taper end, uncrossed K+2 bins
                then crossed K+2, each bin at its own centroid: each route's
                template convolved with the spikes of its cells, a bilateral
                cell's feeding both
Outputs: RESULTS/abr_tmp/output_lso_<stem>_<stimulus>_<side>_syn[_<condition>]/
  ABR.h5      the WHOLE nucleus at the scalp, µV: 'data' = both generators of
              every side, each bin from its own position (as main_abr_full),
              plus 'LSO__synaptic' / 'LSO__axon'
  population_dipole.h5  per side, the proximal moment (3, T) only (one
              position; the axon bins are in the LSO:axon record)
  figures, spikes-LSO_<side>-0.gdf (every cell's spikes at trunk_node[0], full
  N only)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import hybridLFPy

from recon_core.physics import head_model
from recon_core.physics.axon_template import write_nucleus_records
from recon_core.utils import io_utils, paths
from recon_core.config import params as P
from recon_core.utils.mpi_utils import (COMM, RANK, abort_on_error,
                                        broadcast_from_root, reduce_sum)
from recon_core.utils.signal_utils import derive

# LSO populations + model geometry (importing this also loads the mechanisms).
from LFP_reconstruction.main_reconstruct_lso import (
    LSOPopulation, HOC_STUB, ELLIPSE_RADIUS_X, ELLIPSE_RADIUS_Y, LAYER_BOUNDARIES,
    SETTLE_MS, LSO_SILENCED,
)
from LFP_reconstruction.main_reconstruct import _extract_spikes, silence_k_yxl
from ABR_reconstruction.main_abr import write_nucleus_abr

DT, TSTOP, SRATE = P.DT, P.TSTOP, P.SRATE
V_INIT = P.LSO_V_INIT
N_LSO_TOTAL = P.N_LSO_TOTAL

# Model-to-head rotation, per side (recon_core.config.head_geometry.ROTATION_LSO).
LSO_POS_UM = P.LSO_POS_UM
ROTATION = P.ROTATION_LSO

_pic_stem = paths.pic_stem


# ---------------------------------------------------------------------------
# Condition selection (angle, itd-us, ild-db) to (.pic key, readable label)
# ---------------------------------------------------------------------------
def _condition(args):
    return paths.condition_key(args.angle, getattr(args, 'itd_us', None),
                               getattr(args, 'ild_db', None))


# ---------------------------------------------------------------------------
# Per-side simulation, giving a population dipole (3, T) nA.µm on rank 0
# ---------------------------------------------------------------------------
def _side_condition(condition, side):
    """Map left_ear/right_ear to per-side ipsilateral/contralateral, as main_abr.py.
    For side L the ipsi ear is 'left'; for side R it is 'right'."""
    if condition == 'binaural':
        return 'binaural'
    if (condition == 'left_ear' and side == 'L') or \
       (condition == 'right_ear' and side == 'R'):
        return 'ipsilateral'
    return 'contralateral'


def _run_one_side(side, args, meta, cond_label):
    """Simulate the LSO population of one side -> (dipole (3, T) nA·µm, output
    directory, every cell's spike times, every cell's route); the dipole and
    the spikes on rank 0 only."""
    from recon_core.physics.axon_template import ProximalDipoleMoment

    # Synaptic LSO scalp dipole, the analogue of the MSO ABR: integrate the
    # SBC/MNTBC currents, monaural via ear-specific silencing (single-layer).
    X_pops = [f'SBC_{side}', f'MNTBC_{side}']
    # SBC on the dendrites, MNTBC on the soma; the silent ear's input zeroed.
    sc = _side_condition(args.condition, side)
    k_yxl_local = silence_k_yxl(P.LSO_CONVERGENCE, sc, LSO_SILENCED)

    stem       = _pic_stem(paths.resolve_pic(args.pic_file))
    cond, _    = _condition(args)
    spikes_dir = paths.spikes_dir_for(stem, cond, side)
    cond_tag   = '' if args.condition == 'binaural' else f'_{args.condition}'
    output_dir = paths.make_output_dirs(
        paths.output_dir_for('abr', stem, cond_label, side, prefix='lso',
                             suffix=f'_syn{cond_tag}'),
        subdirs=('figures',))

    k_arr = np.array(k_yxl_local)
    n_syn_per_pop = {X: int(k_arr[:, j].sum()) for j, X in enumerate(X_pops)}

    networkSim = hybridLFPy.CachedNetwork(
        simtime=TSTOP, dt=DT,
        spike_output_path=spikes_dir,
        label='spikes', ext='gdf',
        GIDs={X: [meta[X]['first_gid'], meta[X]['n_neurons']] for X in X_pops},
        X=X_pops,
    )

    # Per-cell record: the PROXIMAL edge group (soma ... taper end), as the MSO.
    probe     = ProximalDipoleMoment(None)  # cell set by hybridLFPy in cellsim()
    pop_label = f'LSO_{side}'

    pop = LSOPopulation(
        n_syn_per_pop=n_syn_per_pop,
        y=pop_label,
        cellParams={
            'morphology': HOC_STUB[side], 'passive': False, 'v_init': V_INIT,
            'dt': DT, 'tstart': 0., 'tstop': TSTOP, 'nsegs_method': None,
        },
        rand_rot_axis=[],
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

    # Sum per-cell whole-cell dipole moments (3, T) nA·µm on this rank.
    local = None
    for i in pop.RANK_CELLINDICES:
        d = pop.output[i]['ProximalDipoleMoment'].astype(np.float64)
        local = d.copy() if local is None else local + d
    if local is None:
        local = np.zeros((3, int(round(TSTOP / DT)) + 1), dtype=np.float64)
    glob = reduce_sum(local)
    COMM.Barrier()
    spikes = pop.collect_spikes(output_dir, args.n_cells)     # every rank
    return glob, output_dir, spikes, pop.routes


def _to_head(side, p_model):
    """Blank the settling transient, remove the resting DC of the axon loop
    (main_reconstruct.remove_resting, as the MSO), rotate into the head frame."""
    from LFP_reconstruction.main_reconstruct import remove_resting
    p_model = remove_resting(p_model, int(round(SETTLE_MS / DT)))
    return head_model.rotate_to_head(p_model, ROTATION[side])


def _plot_abr(output_dir, V_uV, electrode_names, srate, cond_label, side, n_cells,
              derivation='Cz-M1', V_gen=None):
    """Whole-nucleus ABR; V_gen ({'LSO:<generator>': V_uV}) drawn beneath."""
    n_t  = V_uV.shape[1]
    tvec = np.arange(n_t) / srate * 1e3
    idx  = {e: electrode_names.index(e) for e in electrode_names}
    cz, m1 = V_uV[idx['Cz']], V_uV[idx['M1']]
    diff, lbl = derive(V_uV, electrode_names, derivation)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    ax0.plot(tvec, cz, color='steelblue', lw=0.9, label='Cz')
    ax0.plot(tvec, m1, color='firebrick', lw=0.7, label='M1')
    ax0.axhline(0, color='k', lw=0.4, ls=':')
    ax0.set_ylabel('Potential (µV)')
    ax0.set_title(f'LSO ABR, whole nucleus (synaptic + axon) | {cond_label} | '
                  f'side {side} | N={n_cells}')
    ax0.legend(fontsize=9)

    ax1.plot(tvec, diff, color='darkorchid', lw=1.0, label=lbl)
    for k, (label, V) in enumerate(sorted((V_gen or {}).items())):
        ax1.plot(tvec, derive(V, electrode_names, derivation)[0],
                 color=('0.45', '0.7')[k % 2], lw=0.7, ls=('--', ':')[k % 2],
                 label=label)
    ax1.axhline(0, color='k', lw=0.4, ls=':')
    ax1.set_xlabel('Time (ms)'); ax1.set_ylabel('Amplitude (µV)')
    ax1.set_title(f'{lbl}  (vertex-positive upward)')
    ax1.legend(fontsize=9)

    path = os.path.join(output_dir, 'figures', 'lso_abr.png')
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f'ABR figure saved to {path}')


def main():
    import argparse
    parser = argparse.ArgumentParser(description='LSO (synaptic) ABR reconstruction')
    parser.add_argument('--pic-file',   type=str, default=None, dest='pic_file')
    parser.add_argument('--angle',      type=int, default=0)
    parser.add_argument('--itd-us',     type=float, default=None, dest='itd_us',
                        help='Select an artificial-ITD condition (µs); key = µs*1e-6 s.')
    parser.add_argument('--ild-db',     type=float, default=None, dest='ild_db',
                        help='Select an artificial-ILD condition (dB); key = dB.')
    parser.add_argument('--side',       type=str, default='L',
                        choices=['L', 'R', 'both'])
    # Default: full N.
    parser.add_argument('--n-cells',    type=int, default=P.N_LSO_TOTAL, dest='n_cells')
    parser.add_argument('--condition', type=str, default='binaural',
                        choices=['binaural', 'left_ear', 'right_ear'],
                        help='acoustic condition for the BIC '
                             '(binaural / left-ear-only / right-ear-only)')
    args = parser.parse_args()

    sides = ['L', 'R'] if args.side == 'both' else [args.side]
    cond, cond_label = _condition(args)
    stem = _pic_stem(paths.resolve_pic(args.pic_file))

    parts, output_dirs = [], {}    # parts: (generator, p_head, r), rank 0 only
    for side in sides:
        meta = broadcast_from_root(
            lambda: _extract_spikes(cond, side, pic_file=args.pic_file))

        p_model, output_dir, spikes, routes = _run_one_side(side, args, meta,
                                                            cond_label)
        output_dirs[side] = output_dir
        if RANK == 0:
            # rank-0 work before the next side's collectives: abort, not hang
            with abort_on_error():
                p_head = _to_head(side, p_model)
                _, _, axon = write_nucleus_records(
                    stem, cond_label, 'LSO', 'synaptic', side, p_head,
                    LSO_POS_UM[side], spikes, routes, N_LSO_TOTAL, args.n_cells,
                    SETTLE_MS, condition=args.condition)
                io_utils.write_population_dipole(output_dir, p_head, SRATE)
                parts += [('synaptic', p_head, LSO_POS_UM[side]),
                          ('axon', axon['p_head'], axon['r_head'])]

    if RANK == 0:
        if len(sides) > 1:
            cond_tag  = '' if args.condition == 'binaural' else f'_{args.condition}'
            final_dir = paths.make_output_dirs(
                paths.output_dir_for('abr', stem, cond_label, 'both', prefix='lso',
                                     suffix=f'_syn{cond_tag}'),
                subdirs=('figures',))
        else:
            final_dir = output_dirs[sides[0]]

        electrode_names = list(P.ELECTRODES)
        V_uV, V_gen, srate = write_nucleus_abr(parts, final_dir, electrode_names,
                                               'LSO')
        _plot_abr(final_dir, V_uV, electrode_names, srate,
                  cond_label, args.side, args.n_cells, V_gen=V_gen)


if __name__ == '__main__':
    main()
