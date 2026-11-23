import os
from datetime import timedelta
from pathlib import Path
from timeit import default_timer as timer

import brian2 as b2
import brian2hears as b2h
import dill
import numpy as np

# ── Project utilities (no NEST yet) ──────────────────────────────────────────
from utils.log_utils import logger, tqdm
from utils.path_utils import Paths, save_current_conf
from utils.custom_sounds import Tone
from utils.anf_utils import ZI_COC_KEY, create_sound_key, load_anf_response
from models.BrainstemModel.params import Parameters as params

# =============================================================================
# CONFIGURATION
# =============================================================================

TIME_SIMULATION = 60      # ms
TIME_ON         = 50      # ms  -> keep equal to the HRTF exploration (Fig. 9)
TIME_OFF        = TIME_SIMULATION - TIME_ON
RAMP_MS         = 5
LEVEL           = 60      # dB SPL -> MUST match the level used in Fig. 9

MODE        = "artificial_itd"   # ITD only, ILD = 0
COCHLEA_KEY = ZI_COC_KEY
RUN_TAG     = "ipd_check"

SEED       = int(os.environ.get("SLURM_SEED", 0))
STIM_INDEX = os.environ.get("STIM_INDEX")   # optional: one frequency per array task

IPD_STEP = 1 / 12          # cycles (30 degrees)

# (tone frequency, max |IPD| in cycles)
# 0.25 kHz: +-1 cycle, to check that MSO peaks repeat with equal height (Fig. 6 issue)
# 0.5 / 1.2 kHz: +-0.5 cycle covers every interaural phase once
STIMULI = [
    (250 * b2.Hz, 1.0),
    (500 * b2.Hz, 0.5),
    (1200 * b2.Hz, 0.5),
]

# Leave EMPTY to use exactly the parameters of the HRTF runs.
# Use dotted paths into the Parameters object, e.g.:
PARAM_OVERRIDES = {
    # "SYN_WEIGHTS.SBCs2LSO":   5,
    # "SYN_WEIGHTS.MNTBCs2LSO": -80,
    # "SYN_DELAYS.MNTBCs2LSO":  0.28,
}

# =============================================================================
# Helpers (no NEST)
# =============================================================================

def ipd_grid(freq, max_cycles, step=IPD_STEP):
    """Symmetric IPD grid in cycles and the corresponding ITDs in seconds."""
    n = int(round(max_cycles / step))
    cycles = np.arange(-n, n + 1) * step
    itd_s = cycles / float(freq / b2.Hz)
    return cycles, itd_s


def set_nested(obj, dotted, value):
    *path, last = dotted.split(".")
    for attr in path:
        obj = getattr(obj, attr)
    setattr(obj, last, value)


def build_params(key):
    """Single source of truth: used for BOTH the ANF prefetch and the NEST run,
    so the joblib ANF cache key is always identical."""
    p = params(key)
    rng = 42 + SEED
    p.cochlea[COCHLEA_KEY]["rng_seed"] = rng
    p.cochlea[COCHLEA_KEY]["hrtf_params"]["simulation_mode"] = MODE
    p.CONFIG.NEST_KERNEL_PARAMS["rng_seed"] = rng
    for k, v in PARAM_OVERRIDES.items():
        set_nested(p, k, v)
    return p


def make_tone(freq):
    return Tone(freq, duration=TIME_ON * b2.ms, level=LEVEL * b2h.dB,
                ramp_ms=RAMP_MS, offset_silence_duration=TIME_OFF * b2.ms)


# Build the job list (one entry per tone frequency)
jobs = []
for i, (freq, max_cycles) in enumerate(STIMULI):
    if STIM_INDEX is not None and i != int(STIM_INDEX):
        continue
    cycles, itds = ipd_grid(freq, max_cycles)
    jobs.append({"freq": freq, "tone": make_tone(freq),
                 "ipd_cycles": cycles, "itd_s": itds})

param = build_params(f"{RUN_TAG}_seed_{SEED}")

# =============================================================================
# PHASE 1 — Pre-generate ANF responses (cochlea runs here, NEST not loaded)
# =============================================================================

logger.info("=== PHASE 1: pre-generating ANF responses (before NEST init) ===")
for job in jobs:
    for itd in job["itd_s"]:
        load_anf_response(job["tone"], itd, COCHLEA_KEY, param.cochlea)
logger.info("=== PHASE 1 complete ===\n")

# =============================================================================
# PHASE 2 — Import NEST (cochlea must never run again)
# =============================================================================

import nest
from models.BrainstemModel.BrainstemModel import BrainstemModel

nest.set_verbosity("M_ERROR")

# =============================================================================
# PHASE 3 — Simulation loop (ANF always from cache)
# =============================================================================

if __name__ == "__main__":

    n_trials = sum(len(job["itd_s"]) for job in jobs)
    pbar = tqdm(total=n_trials, desc="trials")
    logger.info(f"Seed {SEED}: {len(jobs)} frequencies, {n_trials} trials\n")

    for job in jobs:
        tone, freq = job["tone"], job["freq"]
        freq_hz = float(freq / b2.Hz)
        sound_key = create_sound_key(tone)
        ex_key = f"{sound_key}&{param.key}"

        result_dir = Path(Paths.RESULTS_DIR) / MODE / RUN_TAG / f"{freq_hz:.0f}Hz"
        result_dir.mkdir(parents=True, exist_ok=True)

        L_sounds, R_sounds, cue_to_rate = {}, {}, {}
        gated_sound = None
        start = timer()

        for itd in job["itd_s"]:
            nest.ResetKernel()
            nest.SetKernelStatus(param.CONFIG.NEST_KERNEL_PARAMS)

            anf = load_anf_response(tone, itd, COCHLEA_KEY, param.cochlea)
            L_sounds[itd], R_sounds[itd] = anf.left_sound, anf.right_sound
            if gated_sound is None:
                gated_sound = anf.gated_sound

            model = BrainstemModel(param, anf)
            model.simulate(TIME_SIMULATION)
            cue_to_rate[itd] = model.analyze()   # keeps full spike times
            pbar.update(1)

        end = timer()
        result = {
            "sounds": {"base_sound": tone, "gated_sound": gated_sound,
                       "left_sounds": L_sounds, "right_sounds": R_sounds},
            "cue_to_rate": cue_to_rate,          # keyed by ITD in seconds
            "ipd_cycles": job["ipd_cycles"],
            "itd_s": job["itd_s"],
            "freq_hz": freq_hz,
            "level_db": LEVEL,
            "param_overrides": PARAM_OVERRIDES,
            "simulation_time": TIME_SIMULATION,
            "time_on": TIME_ON,
            "times": {"start": start, "end": end,
                      "timetaken": timedelta(seconds=end - start)},
            "conf": save_current_conf(MODE, model, param, COCHLEA_KEY, sound_key),
        }
        result_file = result_dir / f"{ex_key}.pic"
        with open(result_file, "wb") as f:
            dill.dump(result, f)
        logger.info(f"Saved {result_file} ({result['times']['timetaken']})")

    pbar.close()