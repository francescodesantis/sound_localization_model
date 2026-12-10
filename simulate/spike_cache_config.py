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
    # Weight sweep after the baseline monaural run (baseline__ec984beb). Reduced stimuli, enough for
    # plot/monaural_targets.py: 4 kHz rate-level (CF_RATE_FREQ = CV/CLASS/FSL_FREQ), VS at 500 Hz
    # (REF_LEVEL), click at CLICK_LEVEL. Same tone()/click() specs, hence stimulus dirs, as "monaural".
    "monaural_wsweep": {
        "stimuli": [tone(4000, l) for l in RL_LEVELS] + [tone(500, VS_LEVEL), click(100)],
        # No baseline config: it is monaural/baseline__ec984beb (same stimuli, same seeds, so paired).
        # MNTB calyx alone (30 nS relays ~1/3 of the GBC spikes, +0.85 ms integration)
        "configs": [{"SYN_WEIGHTS.GBCs2MNTBCs": w} for w in (45, 60, 80)]
        # GBC, with a calyx strong enough for 1:1 relay, so MNTB rate/latency follow the GBC
        + [{"SYN_WEIGHTS.ANFs2GBCs": w, "SYN_WEIGHTS.GBCs2MNTBCs": 60} for w in (6.5, 7, 8, 9)]
        # SBC alone
        + [{"SYN_WEIGHTS.ANFs2SBCs": w} for w in (22, 24, 26, 28, 30)],
        "n_seeds": 10,
        "save": MONAURAL_SAVE,
    },
    # Point-HH SBC weight sweep after monaural_hh/baseline__07ed4587 (12 nS: spont 10, 4 kHz sust 43,
    # click delay 2.65 ms, VS 0.85). Stronger synapse: higher rates, shorter delay, but VS drops further.
    # GBC: with 20 inputs the XM13_II GBC (g_Na 1000) goes into depolarization block at any weight
    # (single-cell Poisson test 2026-12-09: h -> 0.03). The reconstruction GBC (cnmodel XM13_nacncoop,
    # reconstruction/models/avcn/gbc_biophysics.py) has Na 3000 nS at the soma and 5x in the AIS, KLT 80,
    # Ih 30. The point cell takes the WHOLE-CELL totals of that reconstruction (VCN_c09 EM morphology,
    # summed over soma, dendrites, hillock, AIS; scratchpad lumped_gbc.py): Cm 47 pF, Na 6340, KLT 147,
    # KHT 111, Ih 72, leak 5 nS. Single cell, 20 Poisson inputs: no block, rate rises with input rate
    # (5 nS: spont 18 / driven 97 sp/s; 7 nS: 60 / 142).
    "monaural_wsweep_hh": {
        "stimuli": [tone(4000, l) for l in RL_LEVELS] + [tone(500, VS_LEVEL), click(100)],
        "configs": [{"SYN_WEIGHTS.ANFs2SBCs": w} for w in (14, 16, 20, 24)]
        + [{"CELL_GBC.C_m": 47, "CELL_GBC.g_Na": 6340, "CELL_GBC.g_KLT": 147, "CELL_GBC.g_KHT": 111,
            "CELL_GBC.g_h": 72, "CELL_GBC.g_L": 5, "SYN_WEIGHTS.ANFs2GBCs": w} for w in (5, 7, 9, 11)],
        "n_seeds": 10,
        "save": MONAURAL_SAVE,
        "network": "hh_point",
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
