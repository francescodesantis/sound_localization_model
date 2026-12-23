# Sound Localization Model

A spiking model of the human auditory periphery and brainstem for studying binaural encoding in the lateral and medial superior olive (LSO, MSO).

1. **Periphery**: a stimulus is spatialised (measured HRTFs, or an artificial ITD/ILD) and passed through the Zilany et al. (2014) cochlear model with human tuning, giving auditory-nerve-fibre (ANF) spike trains for 3,500 CF channels (125 Hz–20 kHz, 10 fibres each).
2. **Brainstem**: the ANF spikes drive a bilateral network of conductance-based leaky integrate-and-fire neurons in NEST (`iaf_cond_beta`): spherical and globular bushy cells, MNTB and LNTB, MSO and LSO.

```
SOFA HRTF / artificial ITD-ILD ─┐
custom stimulus ────────────────┴─► Zilany cochlea (human)
                                     │  ANF spike trains (cached on disk)
                                     ▼
                         NEST LIF brainstem network, left + right
                         SBC, GBC → MNTB, LNTB → MSO, LSO
                                     │  results/<MODE>/<experiment>/*.pic
                                     ▼
                               plot/ notebooks
```

## Repository layout

```
simulate/              stimuli, cochlear model, NEST network (run scripts from here)
  main.py                main simulation script (configured by editing its __main__ block)
  main_linux.py          ITD-only phase-tuning runs; runs the cochlea before importing NEST (Linux)
  main_spike_cache.py    protocol-based runs on a cluster (with scripts/spike_cache/)
  spike_cache_config.py  protocols for main_spike_cache.py
  cochleas/              Zilany front-end (ZilanyCochlea.py)
  models/
    SpikingModel.py        base class
    shared_params.py       wiring (population sizes, convergence, delays) and synaptic kinetics
    lif/                   LIF network (BrainstemModel.py) and its parameters (params.py)
    BrainstemModel/        alias of lif/, so results pickled before the move still load
  utils/                 stimuli, HRTF handling, ANF caching, paths, logging, NEST/brian2hears fixes
plot/                  notebooks and analysis code (plot/simulate and plot/utils link into simulate/)
  paper_plots.ipynb      paper figures
  analyze/report.py      analysis and plotting functions
scripts/               SLURM scripts for CINECA Leonardo (env.sh, spike_cache/)
data/SOFA/RIEC/        RIEC HRTF database (SOFA), used for the HRTF simulations
external/cochlea-1/    fork of the `cochlea` package (git submodule)
```

## Installation

```bash
git clone --recurse-submodules https://github.com/near-nes/sound_localization_model.git
cd sound_localization_model
# if already cloned without submodules:
git submodule update --init --recursive
```

Create the environment (`sl_env`: Python 3.9, NEST 3.8, Brian2/brian2hears) from `environment.yml`:

```bash
mamba env create -f environment.yml
mamba activate sl_env
```

`environment.yml` pins Linux builds. On macOS, create a Python 3.9 environment with `nest-simulator=3.8` from conda-forge and install the remaining packages from `requirements.txt`.

Build the cochlea submodule and create the log directory:

```bash
cd external/cochlea-1 && CFLAGS="-std=c99" python setup.py build_ext --inplace && cd ../..
mkdir -p logs
```

## Running a simulation

Configure the `__main__` block of `simulate/main.py`, then run it from inside `simulate/` (paths such as `../data/` and `../results/` are relative to it):

```bash
cd simulate
python main.py
```

| Setting | Where | Options |
|---|---|---|
| Stimulus | `inputs` | `Tone`, `ToneBurst`, `Click`, `Click_Train`, `WhiteNoise`, `HarmonicComplex` (`utils/custom_sounds.py`) |
| Spatial cue | `MODE` | `"angle"` (HRTF azimuths), `"artificial_itd"` (seconds), `"artificial_ild"` (dB) |
| Condition grid | `loop_range` | azimuths / ITDs / ILDs to sweep |
| Ear noise | `SHARED_EAR_NOISE` | `True` (default; both ears share the spike-generator noise, as in the published results); `False` gives independent noise per ear |
| Network parameters | `params(...)` objects in `ps` | per-instance overrides such as `p.SYN_WEIGHTS.SBCs2LSO`, `p.SYN_DELAYS.MNTBCs2LSO`, RNG seeds |

Default parameters are in `simulate/models/lif/params.py` (weights, membrane constants) and `simulate/models/shared_params.py` (population sizes, convergence, delays, synaptic kinetics). The LNTB→MSO projection has weight 0 by default.

HRTFs come from `Paths.SOFA_DIR` (`simulate/utils/path_utils.py`, RIEC by default); the subject is `hrtf_params['subj_number']` in the cochlea parameters.

On Linux the cochlea must run before `import nest`; `main_linux.py` and `main_spike_cache.py` (`prefetch`, then `run`) do this.

### Outputs

- ANF spike trains are cached with joblib in `data/ANF_SPIKETRAINS/<cochlea>/`; the cache key includes the cochlea parameters.
- Results are written with `dill` to `results/<MODE>/<experiment>/<sound>&<param key>.pic`: the stimuli, the spikes of every population per condition (`cue_to_rate`) and a snapshot of the configuration.

### Cluster (SLURM)

`scripts/spike_cache/submit.sh <protocol> [run_chunk_size] [prefetch_chunk_size]` submits a prefetch array (cochlea only) and then the run array. `scripts/env.sh` holds the module and conda setup for CINECA Leonardo; adapt it to your cluster.

## Figures and data

Run `plot/paper_plots.ipynb` from `plot/` to reproduce the paper figures from the `.pic` results.

The simulation results (`.pic` files, about 100 MB each) are not included in this repository; they can be regenerated with the scripts above (the defaults reproduce the published results). The data behind every figure and table of the paper (the minimal dataset, CSV files written by `plot/paper_plots.ipynb` to `plot/figures/data/`) are deposited on Zenodo: [Zenodo DOI].
