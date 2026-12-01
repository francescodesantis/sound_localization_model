# Brainstem network models

`shared_params.py` defines the values shared by the three networks: the wiring (population sizes,
convergences, synaptic delays) and the synaptic kinetics (reversal potentials, rise/decay times).
Synaptic weights and cell parameters are per network.

| Folder | Network | Parameters |
|---|---|---|
| `lif/` | LIF point network, NEST `iaf_cond_beta` (`BrainstemModel.py`; `BrainstemModel_SPN.py` adds SPN) | `params.py` (defaults: embeds the `shared_params.py` groups, defines weights and membrane constants), `paper_params.py`, `params_ataxia.py` (standalone older sets) |
| `hh_point/` | point-HH network: NESTML cells `hh_rm03` (Rothman & Manis 2003 channels; SBC, GBC, LNTB, MSO, LSO) and `hh_mntb_macica_q10` (MNTB), at 37 degC. `BrainstemModel.py` subclasses the LIF network and swaps only the cells (`cell()`): same populations and wiring (`WIRING` in `lif/BrainstemModel.py`); each cell type starts from its rest state, simulated once per process | `params.py` (`Parameters`, same layout as the LIF one: shared groups, `SYN_WEIGHTS`, `MODEL`, `CELL_<pop>`), built from `hh_populations.py` (model, parameters, species, temperature, validation targets per population; `SYN_WEIGHTS`) |
| `reconstruction/` (repo root) | multicompartment HH network in NEURON for LFP/ABR: `reconstruction/NEURON_chain/`, cells in `reconstruction/models/` | `reconstruction/recon_core/config/params.py`, plus the shared values and the LIF weights read live through `lif/params.py` |

`BrainstemModel/` is an alias of `lif/`: results pickled before the move (2026-12-02) store
classes under `models.BrainstemModel.*`, and the alias keeps them loadable. New code imports
`models.lif`.

Point-HH (run from `simulate/`):

    python models/hh_point/build_module.py       # compile the NESTML module (hhmodule)
    python validate_cell.py --preset GBC         # single-cell validation against the targets
    python main_spike_cache.py run --protocol monaural_smoke_hh --chunk 0   # the network, spike cache

Both point networks run through `main_spike_cache.py`; a protocol's `network` key
(`spike_cache_config.py`, default `lif`) picks the network, and the `*_hh` protocols are the
LIF protocols on the point-HH network. Override cell parameters with dotted paths, e.g.
`{"CELL_GBC.g_KLT": 20.0}`. On the cluster, build the module once before the first run.
