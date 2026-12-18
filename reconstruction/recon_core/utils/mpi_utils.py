"""
MPI and NEURON mechanism boilerplate.

Every pipeline runs the same way under mpiexec: rank 0 extracts spikes from the
.pic (a slow, single-writer step), broadcasts the resulting metadata, and all
ranks then simulate their share of the population. That handshake and the
repeated-mechanism-load handling live here instead of in every entry point.
"""

import contextlib
import os
import sys
import traceback

import neuron
from mpi4py import MPI

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
SIZE = COMM.Get_size()


#: Directories load_mechanisms has loaded in this process.
_LOADED_MECHANISM_DIRS = set()


def is_root():
    return RANK == 0


def load_mechanisms(*directories):
    """Load compiled NEURON mechanisms, tolerating repeated loads.

    A directory already loaded by this process is skipped (NEURON would print
    "Mechanisms already loaded ... Aborting." again). Importing two model
    packages that share a mechanism (MNTB reuses the MSO klt/kht/ih) makes
    NEURON raise on the second load. That specific error is benign and is the
    only one swallowed here.
    """
    for directory in directories:
        key = os.path.realpath(directory)
        if key in _LOADED_MECHANISM_DIRS:
            continue
        try:
            neuron.load_mechanisms(directory)
        except RuntimeError as exc:
            if 'already exists' not in str(exc):
                raise
        _LOADED_MECHANISM_DIRS.add(key)


def set_temperature(celsius):
    """Set NEURON's global simulation temperature.

    Call it wherever mechanisms are loaded: temperature-scaled mechanisms read
    celsius when their rates are computed, so it has to be right before the
    first finitialize. NEURON defaults to 6.3 degC, which is not a body
    temperature and not what these channels were fitted at.
    """
    neuron.h.celsius = float(celsius)
    return neuron.h.celsius


@contextlib.contextmanager
def abort_on_error():
    """Wrap rank-0-only work that sits between collectives.

    An exception raised on rank 0 alone would leave every other rank waiting
    at the next collective forever (the axon-template build raises by design).
    Under more than one rank it is printed and the job aborted (COMM.Abort);
    serially it propagates as usual.
    """
    try:
        yield
    except BaseException:
        if SIZE > 1:
            traceback.print_exc()
            sys.stderr.flush()
            COMM.Abort(1)
        raise


def broadcast_from_root(compute):
    """Run compute() on rank 0 only, broadcast its result, then barrier.

    Used for spike extraction: the .pic is hundreds of MB and the GDF files are
    a shared cache, so exactly one rank may produce them.
    """
    payload = None
    if is_root():
        with abort_on_error():
            payload = compute()
    payload = COMM.bcast(payload, root=0)
    COMM.Barrier()
    return payload


def reduce_sum(local, root=0):
    """Element-wise sum of an array across ranks; non-root ranks get None.

    The population dipole is a sum over cells split across ranks, so the total
    only exists after this reduction.
    """
    import numpy as np

    local = np.ascontiguousarray(local, dtype=float)
    total = np.zeros_like(local) if RANK == root else None
    COMM.Reduce(local, total, op=MPI.SUM, root=root)
    return total
