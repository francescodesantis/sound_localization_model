# Brainstem network models

| Folder | Network | Parameters |
|---|---|---|
| `lif/` | LIF point network, NEST `iaf_cond_beta` (`BrainstemModel.py`; `BrainstemModel_SPN.py` adds SPN) | `params.py` (defaults), `paper_params.py`, `params_ataxia.py` |
| `hh_point/` | point-HH cells in NESTML: `hh_rm03` (Rothman & Manis 2003 channels; SBC, GBC, LNTB, MSO, LSO) and `hh_mntb_macica_q10` (MNTB), at 37 degC. The network is not built yet; it will reuse the LIF wiring with these cells | `hh_populations.py` (model, parameters, species, temperature, validation targets per population); synaptic parameters from `lif/params.py` |
| `reconstruction/` (repo root) | multicompartment HH network in NEURON for LFP/ABR: `reconstruction/NEURON_chain/`, cells in `reconstruction/models/` | `reconstruction/recon_core/config/params.py`, plus the shared constants read live from `lif/params.py` |

`BrainstemModel/` is an alias of `lif/`: results pickled before the move (2026-12-02) store
classes under `models.BrainstemModel.*`, and the alias keeps them loadable. New code imports
`models.lif`.

Point-HH (run from `simulate/`):

    python models/hh_point/build_module.py       # compile the NESTML module (hhmodule)
    python validate_cell.py --preset GBC         # single-cell validation against the targets
