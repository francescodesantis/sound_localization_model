"""
Delays of the NEURON chain, composed from recon_core.config.params.

Rule: the A -> B conduction term is zero where NEURON carries the action
potential from A to where B is driven (GBC -> MNTB, MNTB -> MSO/LSO: spikes
are taken at the axon terminals). SBC -> MSO/LSO is the measured soma ->
terminal transit of the SBC axon template cell (models/avcn/build_sbc_axon.py)
plus the synapse, the same form as the MNTB. The NEST-driven pipeline keeps
NEST's delays. No delay list carries ANF_CN_CONDUCTION_MS.

Every value is an expression over recon_core constants. Anything not
redefined here falls through to recon_core.config.params.
"""

from recon_core.config import params as _P

#: Suffix on the dipole-record directory, so chain records never mix with NEST
#: ones.
CHAIN_VARIANT = 'chain'

# ANF -> GBC/SBC: the input still comes from the cochlear model; the delay is
# the mean ANF cable transit (the NEST-driven pipeline uses NEST's 0.5 ms).
GBC_DELAYS = [_P.ANF_AVCN_DELAY_MS]
SBC_DELAYS = [_P.ANF_AVCN_DELAY_MS]

# GBC -> MNTB: the GBC axon is modelled up to its calyx terminal, so only the
# synaptic delay remains.
MNTB_DELAYS = [_P.GBC_MNTB_SYNAPTIC_MS]

# SBC -> MSO and LSO: the SBC axon is modelled (template cell), so the delay is
# the measured soma -> terminal transit (dt 1 us) + the synapse. MNTB -> MSO/LSO:
# the trains are the axon-terminal spikes, so only the synaptic delay remains.
# Columns as MSO_CONVERGENCE: SBC_contra, SBC_ipsi, MNTBC_ipsi, LNTBC_ipsi
# (LNTBC is still a NEST train; its weight is 0).
# The SBC transit is the MEAN over the calibre variants; each SBC cell's
# per-target train (SBC2MSOc / SBC2MSOi / SBC2LSO) is shifted by its variant's
# transit - that mean (NEURON_chain.populations.ChainSBCPopulation).
_V = _P.SBC_AXON_TRANSIT.get('variants') or [_P.SBC_AXON_TRANSIT]
_T = {k: sum(float(v[k]) for v in _V) / len(_V) for k in ('contra_mso_ms', 'ipsi_mso_ms', 'lso_ms')}
MSO_DELAYS = [_T['contra_mso_ms'] + _P.SBC_TARGET_SYNAPTIC_MS,  # SBC contra, axon transit
              _T['ipsi_mso_ms'] + _P.SBC_TARGET_SYNAPTIC_MS,    # SBC ipsi,   axon transit
              _P.MNTB_TARGET_SYNAPTIC_MS, # MNTBC,      chained (MSO terminal)
              _P.MSO_DELAYS[3]]           # LNTBC,      NEST

LSO_DELAYS = [_T['lso_ms'] + _P.SBC_TARGET_SYNAPTIC_MS,  # SBC, axon transit
              _P.MNTB_TARGET_SYNAPTIC_MS]     # MNTBC, chained (LSO terminal)


def __getattr__(name):
    """Fall through to recon_core.config.params for everything not defined here."""
    return getattr(_P, name)
