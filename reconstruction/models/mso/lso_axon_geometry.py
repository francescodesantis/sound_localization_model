"""NEURON-free geometry of the LSO cell's exit run, shared by build_lso_axon.py
(writes the hoc) and recon_core/config/head_geometry.py (crossed lemniscal
waypoints). One definition: the head model never retypes these numbers.

Model frame, right cell: +x dorsal, +y rostral, +z medial; the left cell is the
right one with model x negated. The soma sits at the model origin.
"""
import numpy as np

DORSAL, ROSTRAL, MEDIAL = np.eye(3)
EXIT_DIR = (DORSAL + MEDIAL) / np.sqrt(2.)     # AIS + exit through the marginal tract
POST_DIR = (DORSAL + ROSTRAL) / np.sqrt(2.)    # after the bend, toward the lemniscus

SOMA_DIA = 12.0
AIS_LEN = 25.0
NODE_LEN = 1.0
N_EXIT = 3
EXIT_INTERNODE_LEN = 75.0


def mirror_x(v, side):
    """The left cell is the right one with model x negated."""
    v = np.array(v, float)
    if side == 'L':
        v[0] = -v[0]
    return v


def exit_end_model_um(side='R'):
    """Distal end of the last exit node, model frame µm (soma at the origin).

    The AIS starts on the medial soma surface and runs AIS_LEN along the exit
    direction, then N_EXIT x (internode + node), exactly as build() lays it out.
    """
    return (MEDIAL * (SOMA_DIA / 2.)
            + mirror_x(EXIT_DIR, side) * (AIS_LEN + N_EXIT * (EXIT_INTERNODE_LEN + NODE_LEN)))
