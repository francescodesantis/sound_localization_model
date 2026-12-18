#!/usr/bin/env python3
"""MSO ABR: population current dipole through the 4-sphere head model.

  mpiexec -n 4 python ABR_reconstruction/main_abr.py --pic-file RESULTS/<f>.pic \
      --angle 0 --side both [--n-cells N] [--condition binaural|left_ear|right_ear]

Two dipole records per side (RESULTS/abr_tmp/dipoles/), written together
with one run_id (axon_template.write_nucleus_records):
  MSO:postsynaptic  the per-cell PROXIMAL edge group (soma ... taper end,
                    axon_template.ProximalDipoleMoment), summed over cells
  MSO:axon          the lemniscal axon beyond the taper end: the axon template
                    convolved with the cells' spikes, K+2 bins each at its own
                    centroid
Outputs in RESULTS/abr_tmp/output_<stem>_<stimulus>_<side>[_<condition>]/:
  ABR.h5                the WHOLE nucleus at the scalp (n_electrodes, T), µV:
                        'data' = both generators of every side, each bin from
                        its own position (head_model.nucleus_scalp, as
                        main_abr_full), plus 'MSO__postsynaptic' / 'MSO__axon'
  population_dipole.h5  per side, the proximal moment (3, T), nA·µm (a single
                        position; the axon's K+2 positioned bins are in the
                        MSO:axon record)
  figures/              ABR waveforms (whole nucleus, generators beneath)
  spikes-MSO_<side>-0.gdf  every cell's spikes at trunk_node[0] (full N only)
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

from LFP_reconstruction.main_reconstruct import (
    MSOPopulation, HOC_BY_SIDE, SYN_SECTIONS, ELLIPSE_RADIUS_X,
    ELLIPSE_RADIUS_Y, LAYER_BOUNDARIES, _extract_spikes, SETTLE_MS,
    remove_resting, MSO_SILENCED, silence_k_yxl,
)

DT, TSTOP = P.DT, P.TSTOP
V_INIT = P.MSO_V_INIT
N_CELLS = P.N_MSO_TOTAL
SRATE = P.SRATE
POPULATIONSEED = 42

# Re-exported for the figure scripts, which read the same head model.
FOUR_SPHERE_RADII = P.FOUR_SPHERE_RADII
FOUR_SPHERE_SIGMAS = P.FOUR_SPHERE_SIGMAS
ELECTRODE_POS = P.ELECTRODE_POS
MSO_POS_UM = P.MSO_POS_UM
ROTATION = P.ROTATION_MSO

_pic_stem = paths.pic_stem
dipoles_dir_for = paths.dipoles_dir_for
save_dipole_record = io_utils.save_dipole_record


def superpose_sources(sources, electrode_names, hi=3000., lo=100.):
    """Kept for the figure scripts: sources are (label, side, p_head, r)."""
    return (head_model.superpose_sources(
        [(label, p_head, r) for label, _side, p_head, r in sources],
        electrode_names, SRATE, lo=lo, hi=hi), SRATE)


def _side_condition(condition, side):
    """Per-MSO acoustic condition, given the stimulated ear and the MSO side.

    condition : 'binaural' | 'left_ear' | 'right_ear'
    side      : 'L' | 'R'
    returns   : 'binaural' | 'ipsilateral' | 'contralateral'
    """
    if condition == 'binaural':
        return 'binaural'
    if (condition == 'left_ear' and side == 'L') or \
       (condition == 'right_ear' and side == 'R'):
        return 'ipsilateral'
    return 'contralateral'


# ---------------------------------------------------------------------------
# Per-side simulation
# ---------------------------------------------------------------------------
def _run_one_side(side, args, meta):
    """Simulate the MSO population of one side -> (dipole (3, T) nA·µm, output
    directory, every cell's spike times, every cell's route); the dipole and
    the spikes on rank 0 only.
    """
    from recon_core.physics.axon_template import ProximalDipoleMoment

    contra_side = 'R' if side == 'L' else 'L'
    X_pops = [f'SBC_{contra_side}', f'SBC_{side}',
               f'MNTBC_{side}', f'LNTBC_{side}']
    side_cond = _side_condition(args.condition, side)
    # Monaural: zero the columns of the inputs driven by the silent ear.
    k_yxl_local = silence_k_yxl(P.MSO_CONVERGENCE, side_cond, MSO_SILENCED)
    # J_yX does not set the synapse conductance: MSOPopulation.insert_all_synapses
    # overrides it with PER_POP_SYN[pop]['weight'].
    j_yx_local    = P.MSO_J_YX
    tau_yx_local  = P.MSO_TAU_YX
    syn_delay_loc = list(P.MSO_DELAYS)

    pic_file   = paths.resolve_pic(args.pic_file)
    stem       = _pic_stem(pic_file)
    cond, cond_label = _condition(args)
    # spikes_dir is keyed by the raw condition value so it matches the cache
    # _extract_spikes builds; output_dir uses the readable label.
    spikes_dir = paths.spikes_dir_for(stem, cond, side)
    cond_tag   = f'_{args.condition}' if args.condition != 'binaural' else ''
    output_dir = paths.make_output_dirs(
        paths.output_dir_for('abr', stem, cond_label, side,
                             suffix=cond_tag),
        subdirs=('figures',))

    k_arr         = np.array(k_yxl_local)
    n_syn_per_pop = {X: int(k_arr[:, j].sum()) for j, X in enumerate(X_pops)}

    networkSim = hybridLFPy.CachedNetwork(
        simtime=TSTOP, dt=DT,
        spike_output_path=spikes_dir,
        label='spikes', ext='gdf',
        GIDs={X: [meta[X]['first_gid'], meta[X]['n_neurons']] for X in X_pops},
        X=X_pops,
    )

    # The per-cell record is the PROXIMAL edge group (soma ... taper end); the
    # cut cell's trunk stub and sealed end are left to the axon template
    # (recon_core/physics/axon_template.py). cell=None: hybridLFPy sets
    # probe.cell before calling get_transformation_matrix() inside cellsim().
    probe     = ProximalDipoleMoment(None)
    pop_label = f'MSO_{side}'

    pop = MSOPopulation(
        n_syn_per_pop=n_syn_per_pop,
        y=pop_label,
        cellParams={
            'morphology': HOC_BY_SIDE[side], 'passive': False, 'v_init': V_INIT,
            'dt': DT, 'tstart': 0., 'tstop': TSTOP, 'nsegs_method': None,
        },
        rand_rot_axis=[],
        simulationParams={'rec_imem': True},
        populationParams={
            'number':             args.n_cells,
            'radius':             ELLIPSE_RADIUS_Y,
            'radius_x':           ELLIPSE_RADIUS_X,
            'radius_y':           ELLIPSE_RADIUS_Y,
            'z_min': -100.0, 'z_max': 100.0,
            'min_cell_interdist': 1.0,
            'min_r':              np.array([[0.], [0.]]),
        },
        layerBoundaries=LAYER_BOUNDARIES,
        probes=[probe],
        savelist=['somapos'],
        savefolder=output_dir,
        dt_output=DT,
        POPULATIONSEED=POPULATIONSEED,
        X=X_pops,
        networkSim=networkSim,
        k_yXL=k_yxl_local,
        synParams={'section': SYN_SECTIONS, 'syntype': 'Exp2Syn'},
        synDelayLoc=syn_delay_loc,
        synDelayScale=[None] * len(X_pops),
        J_yX=j_yx_local,
        tau_yX=tau_yx_local,
    )

    pop.run()   # calls COMM.Barrier() internally
    COMM.Barrier()

    # Sum per-cell dipole moments on this rank.
    # pop.output[i]['ProximalDipoleMoment'] has shape (3, T) float32, nA.µm.
    # Must be grabbed before any collect_data() call.
    local_dipole = None
    for i in pop.RANK_CELLINDICES:
        d = pop.output[i]['ProximalDipoleMoment'].astype(np.float64)  # (3, T)
        if local_dipole is None:
            local_dipole = d.copy()
        else:
            local_dipole += d

    if local_dipole is None:   # this rank got no cells
        local_dipole = np.zeros((3, int(round(TSTOP / DT)) + 1), dtype=np.float64)

    global_dipole = reduce_sum(local_dipole)
    COMM.Barrier()
    spikes = pop.collect_spikes(output_dir, args.n_cells)     # every rank
    return global_dipole, output_dir, spikes, pop.routes


# ---------------------------------------------------------------------------
# Head model projection + saving (rank 0 only)
# ---------------------------------------------------------------------------
# Settling transient (cells start off equilibrium): blanked up to the earliest
# arrival of an active input (SETTLE_MS, main_reconstruct), and the resting DC
# of the axon loop subtracted (remove_resting).


def _to_head(side, p_model):
    """Blank the settling transient, remove the resting DC, rotate into the
    head frame."""
    p_model = remove_resting(p_model, int(round(SETTLE_MS / DT)))
    return head_model.rotate_to_head(p_model, ROTATION[side])


def write_nucleus_abr(parts, output_dir, electrode_names, nucleus):
    """The whole nucleus at the scalp, written as ABR.h5 (main_abr and
    main_abr_lso). parts: (generator, p_head, r_dipole) of every side -- the
    proximal record at the nucleus position and the axon record's bins at their
    own centroids. Returns
    (V_uV whole nucleus, {'<NUC>:<generator>': V_uV}, srate)."""
    lo, hi = P.BAND_DEFAULT
    V = head_model.nucleus_scalp(nucleus, parts, electrode_names, SRATE, lo=lo, hi=hi)
    V_uV = V.pop('composite')
    io_utils.write_abr(output_dir, V_uV, electrode_names, SRATE, generators=V,
                       content=f'{nucleus}: proximal + axon, every bin from its '
                               'own position (as main_abr_full)')
    return V_uV, V, SRATE


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def _plot_abr(output_dir, V_uV, electrode_names, srate, cond_label, side, n_cells,
              derivation='Cz-M1', V_gen=None):
    """Whole-nucleus ABR; V_gen ({'MSO:<generator>': V_uV}) are drawn beneath
    the derivation."""
    import matplotlib.gridspec as gridspec

    n_t  = V_uV.shape[1]
    tvec = np.arange(n_t) / srate * 1e3   # ms

    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    gs  = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1, 1])

    ax_cz  = fig.add_subplot(gs[0, 0])
    ax_m1  = fig.add_subplot(gs[0, 1])
    ax_bot = fig.add_subplot(gs[1, :])

    def _plot_single(ax, label, color, title):
        if label in electrode_names:
            idx = electrode_names.index(label)
            ax.plot(tvec, V_uV[idx], color=color, lw=0.9, label=label)
        ax.axhline(0, color='k', lw=0.4, ls=':')
        ax.set_ylabel('Potential (µV)')
        ax.set_xlabel('Time (ms)')
        ax.set_title(title)
        ax.legend(fontsize=9)

    _plot_single(ax_cz, 'Cz', 'steelblue',
                 f'Cz (vertex)  |  {cond_label}  |  side {side}  |  N={n_cells}')
    _plot_single(ax_m1, 'M1', 'firebrick', 'M1 (left mastoid)')

    # Compute chosen differential
    cz = V_uV[electrode_names.index('Cz')]
    m1 = V_uV[electrode_names.index('M1')]
    m2 = V_uV[electrode_names.index('M2')]
    if derivation == 'Cz-M1':
        diff, deriv_label = cz - m1, 'Cz−M1'
    elif derivation == 'Cz-M2':
        diff, deriv_label = cz - m2, 'Cz−M2'
    else:
        diff, deriv_label = cz - (m1 + m2) / 2.0, 'Cz−(M1+M2)/2'

    ax_bot.plot(tvec, diff, color='darkorchid', lw=0.9, label=deriv_label)
    gen_diffs = {}
    for k, (label, V) in enumerate(sorted((V_gen or {}).items())):
        g = derive(V, electrode_names,
                   derivation if derivation in ('Cz-M1', 'Cz-M2') else 'Cz-avg')[0]
        gen_diffs[label] = g
        ax_bot.plot(tvec, g, color=('0.45', '0.7')[k % 2], lw=0.7,
                    ls=('--', ':')[k % 2], label=label)
    ax_bot.axhline(0, color='k', lw=0.4, ls=':')
    ax_bot.set_ylabel('Amplitude (µV)')
    ax_bot.set_xlabel('Time (ms)')
    ax_bot.set_title(f'{deriv_label}  (vertex-positive upward)')
    ax_bot.legend(fontsize=9)

    fig.suptitle('MSO ABR, whole nucleus (proximal + axon)  |  vertex-positive upward',
                 fontsize=11, fontweight='bold')

    fig_path = os.path.join(output_dir, 'figures', 'mso_abr.png')
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    print(f'ABR figure saved to {fig_path}')

    # Second figure: derivation only, more square aspect ratio
    fig2, ax2 = plt.subplots(figsize=(7, 5), constrained_layout=True)
    ax2.plot(tvec, diff, color='darkorchid', lw=0.9, label=deriv_label)
    for k, (label, g) in enumerate(gen_diffs.items()):
        ax2.plot(tvec, g, color=('0.45', '0.7')[k % 2], lw=0.7,
                 ls=('--', ':')[k % 2], label=label)
    ax2.axhline(0, color='k', lw=0.4, ls=':')
    ax2.set_xlabel('Time (ms)')
    ax2.set_ylabel('Amplitude (µV)')
    ax2.set_title(f'{deriv_label}  |  {cond_label}  |  side {side}  |  N={n_cells}')
    ax2.legend(fontsize=9)
    fig2.suptitle('MSO ABR, whole nucleus (proximal + axon)  |  vertex-positive upward',
                  fontsize=10, fontweight='bold')
    fig2_path = os.path.join(output_dir, 'figures', 'mso_abr_derivation.png')
    fig2.savefig(fig2_path, dpi=150)
    plt.close(fig2)
    print(f'Derivation figure saved to {fig2_path}')


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _condition(args):
    """Return (condition_value, label) for key lookup and directory naming.

    Without --itd-us the value is the integer angle and the label is
    'angle{N}'. With --itd-us the value is the ITD in seconds (us * 1e-6) used
    for the .pic key lookup, and the label is 'itd{us}us'.
    """
    if getattr(args, 'ild_db', None) is not None:
        return float(args.ild_db), f'ild{args.ild_db:g}dB'
    if getattr(args, 'itd_us', None) is None:
        return args.angle, f'angle{args.angle}'
    return args.itd_us * 1e-6, f'itd{args.itd_us:g}us'


def main():
    import argparse
    parser = argparse.ArgumentParser(description='MSO ABR reconstruction')
    parser.add_argument('--pic-file',   type=str, default=None, dest='pic_file')
    parser.add_argument('--angle',      type=int, default=0)
    parser.add_argument('--itd-us',     type=float, default=None, dest='itd_us',
                        help='Select an artificial-ITD condition (microseconds). '
                             'Overrides --angle; key looked up in seconds (us*1e-6).')
    parser.add_argument('--ild-db',     type=float, default=None, dest='ild_db',
                        help='Select an artificial-ILD condition (dB). Overrides '
                             '--itd-us/--angle; key looked up in dB.')
    parser.add_argument('--side',       type=str, default='L',
                        choices=['L', 'R', 'both'])
    parser.add_argument('--n-cells',    type=int, default=N_CELLS, dest='n_cells')
    parser.add_argument('--condition', type=str, default='binaural',
                        choices=['binaural', 'left_ear', 'right_ear'])
    args = parser.parse_args()

    sides = ['L', 'R'] if args.side == 'both' else [args.side]

    parts       = []   # (generator, p_head, r) of every side (rank 0 only)
    output_dirs = {}

    for side in sides:
        meta = broadcast_from_root(
            lambda: _extract_spikes(_condition(args)[0], side,
                                    pic_file=args.pic_file))

        global_dipole, output_dir, spikes, routes = _run_one_side(side, args, meta)
        output_dirs[side] = output_dir

        if RANK == 0:
            # rank-0 work before the next side's collectives: abort, not hang
            with abort_on_error():
                p_head = _to_head(side, global_dipole)
                _stem = _pic_stem(paths.resolve_pic(args.pic_file))
                _, _, axon = write_nucleus_records(
                    _stem, _condition(args)[1], 'MSO', 'postsynaptic', side,
                    p_head, MSO_POS_UM[side], spikes, routes, N_CELLS,
                    args.n_cells, SETTLE_MS, condition=args.condition)
                io_utils.write_population_dipole(output_dir, p_head, SRATE)
                parts += [('postsynaptic', p_head, MSO_POS_UM[side]),
                          ('axon', axon['p_head'], axon['r_head'])]

    if RANK == 0:
        # For bilateral, create a joint output directory
        if len(sides) > 1:
            stem = _pic_stem(paths.resolve_pic(args.pic_file))
            _, cond_label = _condition(args)
            cond_tag = f'_{args.condition}' if args.condition != 'binaural' else ''
            final_dir = paths.make_output_dirs(
                paths.output_dir_for('abr', stem, cond_label, 'both',
                                     suffix=cond_tag),
                subdirs=('figures',))
        else:
            final_dir = output_dirs[sides[0]]

        electrode_names = list(P.ELECTRODES)
        V_uV, V_gen, srate = write_nucleus_abr(parts, final_dir, electrode_names, 'MSO')

        _plot_abr(final_dir, V_uV, electrode_names, srate,
                  _condition(args)[1], args.side, args.n_cells, V_gen=V_gen)


if __name__ == '__main__':
    main()
