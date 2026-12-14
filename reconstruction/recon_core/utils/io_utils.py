"""HDF5 files exchanged between the pipeline stages.

population_dipole.h5    (3, T) nA·µm head-frame dipole of one run.
dipole record           a dipole plus the position it is projected from, one
                        file per (nucleus, generator, side, condition); the
                        input of main_abr_full.
ABR.h5                  (n_electrodes, T) µV scalp potentials, band-passed.
"""

import os

import h5py
import numpy as np

from recon_core.config import params as P
from recon_core.utils import paths

_AXES = 'x=mediolateral, y=anteroposterior, z=inferosuperior'


# ---------------------------------------------------------------------------
# Scalp potentials
# ---------------------------------------------------------------------------
def write_abr(output_dir, V_uV, electrode_names, srate, generators=None, **attrs):
    """Write ABR.h5: 'data' (n_electrodes, T) µV and, if given, one dataset per
    generator trace ('MSO:axon' -> 'MSO__axon'); returns its path."""
    path = write_named_traces(os.path.join(output_dir, 'ABR.h5'),
                              {'data': V_uV, **(generators or {})},
                              electrode_names, srate, **attrs)
    print(f'ABR saved to {path}')
    return path


def read_abr(path):
    """Read ABR.h5 as (V_uV, electrode_names, srate)."""
    with h5py.File(path, 'r') as f:
        V = f['data'][()]
        names = [n.decode() for n in f['electrode_names'][:]]
        srate = float(f['srate'][()])
    return V, names, srate


def write_named_traces(path, traces, electrode_names, srate, **attrs):
    """Write several named (n_electrodes, T) arrays (per generator, per nucleus,
    composite) into one ABR file.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, 'w') as f:
        for label, V in traces.items():
            f.create_dataset(label.replace(':', '__'), data=np.asarray(V))
        f.create_dataset('srate', data=float(srate))
        f.create_dataset('electrode_names',
                         data=np.array(list(electrode_names), dtype='S'))
        f.attrs['units'] = 'µV'
        f.attrs.update({k: str(v) for k, v in attrs.items()})
    return path


def read_named_traces(path):
    """Inverse of write_named_traces: (traces, electrode_names, srate)."""
    reserved = {'srate', 'electrode_names'}
    with h5py.File(path, 'r') as f:
        names = [n.decode() for n in f['electrode_names'][:]]
        srate = float(f['srate'][()])
        traces = {k: f[k][()] for k in f if k not in reserved}
    return traces, names, srate


# ---------------------------------------------------------------------------
# Dipoles
# ---------------------------------------------------------------------------
def write_population_dipole(output_dir, p_head, srate):
    """Write population_dipole.h5 (head frame, nA.um); returns its path."""
    path = os.path.join(output_dir, 'population_dipole.h5')
    with h5py.File(path, 'w') as f:
        f.create_dataset('data', data=np.asarray(p_head))
        f.create_dataset('srate', data=float(srate))
        f.attrs['axes'] = _AXES
        f.attrs['units'] = 'nA·µm'
    print(f'Population dipole saved to {path}')
    return path


def read_population_dipole(path):
    """Read population_dipole.h5 as (p_head, srate)."""
    with h5py.File(path, 'r') as f:
        return f['data'][()], float(f['srate'][()])


#: Synaptic-weight convention written into every dipole record (the NEST
#: weights). Records with another tag are refused by _discover / needs_run.
SYN_WEIGHTS_TAG = 'nest'


def syn_weights_for(variant=None):
    """Weight tag a record must carry ('nest'). ``variant`` is kept for the
    callers."""
    return SYN_WEIGHTS_TAG


def axon_model_current(attrs):
    """True if a record's attrs carry the current MSO/LSO record-set version."""
    return attrs.get('axon_model') == P.AXON_MODEL_VERSION


def mntb_model_current(attrs):
    """True if a record's attrs carry the current MNTB cell version."""
    return attrs.get('mntb_model') == P.MNTB_MODEL_VERSION


def gbc_model_current(attrs):
    """False only for a GBC record (AVCN GBCsoma / GBCaxon) whose gbc_model is
    missing or differs from P.GBC_MODEL_VERSION; other records are not judged."""
    if attrs.get('nucleus') != 'AVCN' or attrs.get('generator') not in ('GBCsoma', 'GBCaxon'):
        return True
    return attrs.get('gbc_model') == P.GBC_MODEL_VERSION


#: Record-set variant whose AVCN SBC records come in pairs with the SBC axon
#: template (paths.dipoles_dir_for variant; NEURON_chain.params.CHAIN_VARIANT).
SBC_AXON_VARIANT = 'chain'
#: The chain's SBC record pair: proximal (soma, dendrites, AIS) + axon template.
SBC_PAIR = ('SBC', 'SBCaxon')


def is_sbc_pair_record(attrs):
    """True for an AVCN SBC / SBCaxon record."""
    return attrs.get('nucleus') == 'AVCN' and attrs.get('generator') in SBC_PAIR


def sbc_axon_model_current(attrs, variant=None):
    """False only for a CHAIN-variant AVCN SBC / SBCaxon record whose
    sbc_axon_model is missing or differs from P.SBC_AXON_MODEL_VERSION. The
    NEST-driven variant (variant None) and every other record are not judged:
    the NEST-driven SBC record has no axon template and no such tag."""
    if variant != SBC_AXON_VARIANT or not is_sbc_pair_record(attrs):
        return True
    return attrs.get('sbc_axon_model') == P.SBC_AXON_MODEL_VERSION


def new_run_id():
    """A fresh id for one population run, stamped into both halves of its
    MSO/LSO record pair (proximal + axon), or of the chain's AVCN SBC + SBCaxon
    pair, as the attribute 'run_id'."""
    import uuid
    return uuid.uuid4().hex


def unpaired_runs(named_attrs, rerun='MSO/LSO'):
    """MSO/LSO record pairs whose halves do not come from the same run (also
    used for the chain's AVCN SBC + SBCaxon pair, with rerun naming it).

    named_attrs: iterable of (file name, attrs) of MSO/LSO records. They are
    grouped per (nucleus, side, condition); a group is refused when its records
    disagree on n_cells or on run_id. A record without run_id (written before
    run ids existed) passes only when no record of its group has one: such a
    legacy pair cannot be checked, only its version (axon_model_current).
    Returns {(nucleus, side, condition): message} for the refused groups; the
    message names the files and ends in 're-run <rerun>'. The one check of
    main_abr_full._discover and pipeline.needs_run."""
    groups = {}
    for name, attrs in named_attrs:
        key = (attrs.get('nucleus'), attrs.get('side'), attrs.get('condition', 'binaural'))
        groups.setdefault(key, []).append((name, attrs))
    bad = {}
    for key, members in groups.items():
        for field in ('n_cells', 'run_id'):
            values = [attrs.get(field) for _name, attrs in members]
            if len({str(v) for v in values}) > 1:
                listing = ', '.join(f'{name} ({field} {v})'
                                    for (name, _a), v in zip(members, values))
                bad[key] = (f'{" ".join(key)}: halves from different runs: '
                            f'{listing}; re-run {rerun}')
                break
    return bad


def save_dipole_record(stem, cond_label, nucleus, generator, side, p_head,
                       r_dipole, n_total, n_cells, srate, condition='binaural',
                       directory=None, labels=None, **attrs):
    """Write one head-frame dipole record into dipoles_dir_for(stem, cond_label)
    (or `directory`).

    `p_head` is (3, T) for a compact generator or (K, 3, T) for an extended one
    (the auditory nerve, binned along its path; the MSO/LSO lemniscal axon),
    with `r_dipole` (3,) or (K, 3). `labels` (K,) names the bins (dataset
    'labels'); further keyword arguments are written as attributes.

    File name: <nucleus>__<generator>__<side>__<condition>.h5. AVCN and MNTB
    always write 'binaural': each side is driven by one ear, so its dipole does
    not depend on the condition. Consumers ask for a condition and fall back to
    binaural.
    """
    p = np.asarray(p_head, dtype=float)
    r = np.asarray(r_dipole, dtype=float)
    if p.ndim == 2:
        p, r = p[None, ...], r[None, ...]
    if p.ndim != 3 or r.shape != (p.shape[0], 3):
        raise ValueError(f'p_head {p.shape} and r_dipole {r.shape} disagree; '
                         'expected (K,3,T) and (K,3)')
    if labels is not None and len(labels) != p.shape[0]:
        raise ValueError(f'{len(labels)} labels for {p.shape[0]} bins')

    directory = directory or paths.dipoles_dir_for(stem, cond_label)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory,
                        f'{nucleus}__{generator}__{side}__{condition}.h5')
    with h5py.File(path, 'w') as f:
        f.create_dataset('p_head', data=p)                                    # (K,3,T) nA·µm
        f.create_dataset('r_dipole', data=r)                                  # (K,3) µm
        f.create_dataset('srate', data=float(srate))
        if labels is not None:
            f.create_dataset('labels', data=np.array(list(labels), dtype='S'))
        f.attrs.update(attrs)
        f.attrs.update(nucleus=nucleus, generator=generator, side=side,
                       condition=condition, n_total=int(n_total),
                       n_cells=int(n_cells), stem=str(stem),
                       cond_label=str(cond_label), n_bins=int(p.shape[0]),
                       axes=_AXES, units='nA·µm', syn_weights=SYN_WEIGHTS_TAG,
                       axon_model=P.AXON_MODEL_VERSION,
                       mntb_model=P.MNTB_MODEL_VERSION,
                       gbc_model=P.GBC_MODEL_VERSION)
    print(f'dipole record saved to {path}  K={p.shape[0]}')
    return path


def read_dipole_record(path):
    """One dipole record -> (attrs dict, p_head (K,3,T), r_dipole (K,3)).

    (3, T) records are promoted to K=1. attrs['srate'] is read from the dataset,
    and attrs['labels'] (K bin names) too when the record has them.
    """
    with h5py.File(path, 'r') as f:
        attrs = dict(f.attrs)
        attrs.setdefault('condition', 'binaural')
        attrs['srate'] = float(f['srate'][()])
        if 'labels' in f:
            attrs['labels'] = [x.decode() for x in f['labels'][()]]
        p = f['p_head'][()]
        r = f['r_dipole'][()]
    if p.ndim == 2:
        p, r = p[None, ...], np.asarray(r)[None, ...]
    attrs.setdefault('n_bins', p.shape[0])
    return attrs, p, r


def collapse_dipole_record(p_head, r_dipole):
    """K-source record -> one equivalent (p_head (3,T), r_dipole (3,)).

    The moment is the exact sum over bins; the position is the centroid weighted
    by each bin's total |moment|. A no-op for K = 1.
    """
    p_head = np.asarray(p_head, dtype=float)
    r_dipole = np.asarray(r_dipole, dtype=float)
    p_sum = p_head.sum(axis=0)
    w = np.abs(p_head).sum(axis=(1, 2))              # (K,) total |current| per bin
    if not np.any(w > 0):
        return p_sum, r_dipole.mean(axis=0)
    r = (w[:, None] * r_dipole).sum(axis=0) / w.sum()
    return p_sum, r


# ---------------------------------------------------------------------------
# Near-field LFP (written by hybridLFPy.PostProcess)
# ---------------------------------------------------------------------------
def read_lfp_sum(output_dir, probe='PointSourcePotential'):
    """Read <probe>_sum.h5 as (lfp_uV (n_channels, T), srate); hybridLFPy stores mV."""
    path = os.path.join(output_dir, f'{probe}_sum.h5')
    with h5py.File(path, 'r') as f:
        return f['data'][()] * 1e3, float(f['srate'][()])
