"""
Protocols for the spike cache (main_spike_cache.py). Edit here.

A protocol is a set of stimuli x parameter configurations x seeds. Each (config, stimulus, seed)
is one NEST simulation, whose spike times are saved for the populations in "save". The output
directory of a configuration contains a hash of the full parameter set (params.py defaults +
overrides + NEST kernel settings) and of the BrainstemModel source, so changing params.py while
tuning never reuses stale spikes: the changed model gets a new directory, and old results stay on
disk for comparison.

Stimulus specs are plain dicts; their name (and the stimulus directory) carries a hash of the
spec, so changing a duration or ramp also starts a new directory.
"""
import numpy as np

# NEST virtual processes. NEST random streams depend on it, so it is part of the parameter hash:
# keep it fixed for runs that will be compared (run.slurm requests the same number of CPUs).
THREADS = 16

# Monaural presentation: left ear stimulated, right ear at this level (artificial_ild mode sets
# the right-ear level to the cue). Far below threshold, so the right ANFs fire spontaneously only.
SILENT_DB = -100.0

# ---------------------------------------------------------------------------------------------
# Stimulus timing
# ---------------------------------------------------------------------------------------------
# Tones: long enough for PSTH class, sustained rate, adaptation and VS on the sustained part.
# 2.5 ms ramps, so the onset response (Pri-N notch, first-spike latency) is not smeared.
TONE = dict(pre_ms=20.0, on_ms=100.0, ramp_ms=2.5, post_ms=30.0)
# Clicks: 100 us rectangular, peak level in dB peSPL (brian2hears.click). Clinical ABR
# norms are given in dB nHL; 0 dB nHL is roughly 30-35 dB peSPL for a 100 us click.
CLICK = dict(pre_ms=5.0, click_ms=0.1, total_ms=30.0)


def tone(freq_hz, level_db, cue=SILENT_DB, mode="artificial_ild"):
    return dict(type="tone", freq_hz=float(freq_hz), level_db=float(level_db), mode=mode, cue=float(cue), **TONE)


def click(level_db, cue=SILENT_DB, mode="artificial_ild"):
    return dict(type="click", level_db=float(level_db), mode=mode, cue=float(cue), **CLICK)


# ---------------------------------------------------------------------------------------------
# Monaural tuning (roadmap step 1)
# ---------------------------------------------------------------------------------------------
# Rate-level curves and PSTHs at a low (phase-locking), mid and high (Pri-N) CF; VS vs frequency
# at one level; clicks for first-spike latency and the ABR wave I-III delays.
RL_FREQS = (500, 1000, 4000, 16000)
RL_LEVELS = np.arange(0, 91, 10)
VS_FREQS = (250, 2000, 8000)  # extra frequencies for VS vs frequency (RL_FREQS also count)
VS_LEVEL = 60
CLICK_LEVELS = (60, 80, 100)

# Populations that respond to the left ear alone: ipsilateral ANF/SBC/GBC/LNTB and the
# contralateral MNTB (driven by the left GBCs through the calyx of Held). Their mirror images
# (right ANF/SBC/GBC/LNTB, left MNTB) are driven only by the silent right ear, so they fire
# spontaneously for the whole simulation: monaural_metrics measures the spontaneous rate on them
# (~145 ms per trial instead of the 15 ms of pre-stimulus silence).
_MONO_POPS = ["parrot_ANF", "SBC", "GBC", "LNTBC", "MNTBC"]
MONAURAL_SAVE = {"L": _MONO_POPS, "R": _MONO_POPS}

PROTOCOLS = {
    "monaural": {
        "stimuli": [tone(f, l) for f in RL_FREQS for l in RL_LEVELS]
        + [tone(f, VS_LEVEL) for f in VS_FREQS]
        + [click(l) for l in CLICK_LEVELS],
        "configs": [{}],  # baseline; add dotted-path overrides for sensitivity, e.g. {"SYN_WEIGHTS.ANFs2GBCs": 1.2}
        "n_seeds": 10,
        "save": MONAURAL_SAVE,
    },
    # Quick local check: one tone, one click, one seed.
    "monaural_smoke": {
        "stimuli": [tone(500, 60), click(80)],
        "configs": [{}],
        "n_seeds": 1,
        "save": MONAURAL_SAVE,
    },
    # LNTB tuning check: the smoke stimuli plus a 4 kHz tone (CV and PSTH class targets are
    # defined at CLASS_FREQ = CV_FREQ = 4 kHz in plot/monaural_targets.py).
    "lntb_check": {
        "stimuli": [tone(500, 60), tone(4000, 60), click(80)],
        "configs": [{}],
        "n_seeds": 1,
        "save": MONAURAL_SAVE,
    },
}

# ---------------------------------------------------------------------------------------------
# Point-HH network (models/hh_point/): the same protocols on the HH cells, for the LIF vs point-HH
# comparison that chooses the point-neuron network (roadmap phase 0). "network" defaults to "lif".
# ---------------------------------------------------------------------------------------------
for _name in ("monaural", "monaural_smoke"):
    PROTOCOLS[f"{_name}_hh"] = {**PROTOCOLS[_name], "network": "hh_point"}
