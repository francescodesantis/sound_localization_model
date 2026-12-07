"""
Monaural tuning metrics (roadmap step 1) from the spike cache (simulate/main_spike_cache.py).

For each tone (frequency f, level L) and population, the neurons with CF within --oct octaves of f
are pooled (ANF: high-SR fibres only, as the reference for the bushy cells). Per (pop, f, L):
  spont        spontaneous rate [sp/s]: on the mirror population of the other side (driven only by the
               silent ear) over the whole simulation, if saved; else in the pre-stimulus silence
               (spont_pre, always reported; first SPONT_SKIP_MS skipped in both)
  rate         mean rate over the whole tone [sp/s]; rate_sust over its sustained part
  onset_ratio  onset peak / sustained rate, on the latency-aligned PSTH (below)
  notch        1 - (minimum just after the onset peak) / sustained rate; notch_width: time below
               90 % of the sustained rate [ms]; peak2_ratio: second peak / onset peak
  psth_class   class of the latency-aligned PSTH (psth_shape(); check the PSTH figure)
               Each neuron's spikes (seeds = trials of one unit) are shifted by that neuron's median
               first-spike latency, so the latency spread across the CF window does not fill in
               the notch. The latency of each seed is taken from the other seeds (leave-one-out):
               aligning a trial on its own first spike would create a refractory notch. With
               fewer than 3 seeds the PSTH is not aligned.
  fsl, fsl_sd  first-spike latency after tone onset: median over (neuron, seed), and the jitter
               (SD across seeds, median over neurons; NaN with < 3 seeds)
  vs           vector strength at f on the sustained part: per neuron (seeds pooled), averaged over
               neurons weighted by spike count; vs_frac_sig = fraction of neurons with Rayleigh p < 0.001
  cv           ISI coefficient of variation on the sustained part (per neuron and seed, median)
  cv_dt        dead-time corrected CV' = SD / (mean - CV_DEAD_MS) (Rothman et al. 1993; the
               GBC range 0.65-0.95 is in CV', Ashida et al. 2019)
Rate-level per (pop, f): threshold (rate > spont + 10 % of the driven range), dynamic range
(10-90 %), maximum rate. Clicks: population PSTH (all CFs) onset latency (half-way from spont to peak), peak latency and first-spike latency
per CF band, relative to the click; differences between populations give the stage delays to
compare with the ABR I-III interpeak interval (parrot_ANF spikes are at the spiral ganglion, so
SBC/GBC - parrot_ANF includes the 1.85 ms ANF->CN delay).

Usage (run from plot/):
    python monaural_metrics.py <config_dir> [--oct 0.05] [--out <dir>] [--ref-level 60]
    e.g. python monaural_metrics.py ../results/spike_cache/monaural/baseline__eda0ccb6
Outputs (<config_dir>/analysis/ by default): tone_metrics.csv, rate_level.csv, click_metrics.csv,
targets_check.csv, psth.pdf, rate_level.pdf, vs.pdf, latency.pdf, click.pdf.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.spike_cache_io import index_config_dir, load_spikes

# CF map of the model (cochleas.consts / cochlea_utils): Greenwood human, 125 Hz - 20 kHz,
# 3500 inner hair cells x 10 ANFs (fibres 0-5 HSR, 6-7 MSR, 8-9 LSR); every other population
# is laid out linearly along the same map.
CFMIN_HZ, CFMAX_HZ, NUM_CF, ANF_PER_HC = 125.0, 20000.0, 3500, 10
HSR = np.arange(6)

POPS = [("L", "parrot_ANF"), ("L", "SBC"), ("L", "GBC"), ("R", "MNTBC"), ("L", "LNTBC")]
# The same population on the other side is driven only by the silent right ear: when it was saved,
# the spontaneous rate is measured on it over the whole simulation (from SPONT_SKIP_MS), not only
# in the pre-stimulus silence.
MIRROR = {"L": "R", "R": "L"}
LABEL = {"parrot_ANF": "ANF (HSR)", "SBC": "SBC", "GBC": "GBC", "MNTBC": "MNTB", "LNTBC": "LNTB"}

HALF_OCT = 0.05
SPONT_SKIP_MS = 5.0  # neurons start at rest: skip the start of the pre-stimulus window
SUST_START_MS = 15.0  # sustained part starts this long after tone onset
PSTH_BIN_MS = 0.2
# PSTH classification (Ashida et al. 2019, Methods "PSTH shapes"): 0.1 ms bins, 5-point
# triangular smoothing, criteria P1-P4 (see psth_shape)
CLASS_BIN_MS = 0.1
NOTCH_LEVEL = 0.9  # P1: notch below 90 % of the sustained rate
NOTCH_WIDTH_MS = (0.15, 1.5)  # P2: width at 90 % of the sustained rate
PEAK2_MAX = 0.5  # P3: second peak below half the onset peak
NOTCH2_MAX_MS = 0.85  # P4: second notch absent or shorter than this
ONSET_MIN_RATIO = 1.3  # below this onset/sustained ratio: no onset peak (not from the literature)
# Onset-L: notch shape but low sustained rate; 100 sp/s (Blackburn & Sachs 1989, Rhode 2008) or
# 150 sp/s (Rothman et al. 1993, adopted by Ashida et al. 2019)
ONSET_L_MAX_SUST = 150.0
NOTCH_NOISE_SE = 2.0
CV_DEAD_MS = 0.5  # dead time of CV' (Rothman et al. 1993; Ashida et al. 2019)
CLICK_BIN_MS = 0.05
RAYLEIGH_P = 1e-3
# Below this frequency the PSTH is modulated at the stimulus period (phase locking), which looks
# like a notch: the notch is not computed and the onset peak is taken on a PSTH smoothed over
# one stimulus cycle. PSTH classes are defined on high-CF units anyway.
NOTCH_MIN_FREQ = 2000.0
CLICK_BANDS = [(250, 1000), (1000, 4000), (4000, 16000)]


def greenwood_cf(n):
    A, a, k = 165.4, 2.1, 1.0
    x = np.linspace(*(np.log10(np.array([CFMIN_HZ, CFMAX_HZ]) / A + k) / a), n)
    return A * (10 ** (a * x) - k)


def neuron_cf(pop, n):
    if pop == "parrot_ANF":
        return np.repeat(greenwood_cf(NUM_CF), ANF_PER_HC)
    return greenwood_cf(n)


def select(pop, n, f_lo, f_hi):
    cf = neuron_cf(pop, n)
    sel = (cf >= f_lo) & (cf <= f_hi)
    if pop == "parrot_ANF":
        sel &= np.isin(np.arange(n) % ANF_PER_HC, HSR)
    return np.flatnonzero(sel)


def window(f, half_oct):
    return f * 2.0 ** -half_oct, f * 2.0 ** half_oct


# =============================================================================
# Loading
# =============================================================================


def load_config(config_dir):
    """List of runs (one per stimulus dir), each {'stim', 'files'}; spikes are loaded lazily."""
    runs = []
    for name, files in index_config_dir(config_dir).items():
        first = load_spikes(files[0])
        runs.append({"name": name, "stim": first["stim"], "files": files})
    return runs


def spikes_of(data, side, pop, idx):
    """(times, neuron) of the neurons in idx; neuron is the position in idx."""
    t, i, n = data[f"{side}_{pop}"]
    lo = np.searchsorted(i, idx, "left")
    hi = np.searchsorted(i, idx, "right")
    parts_t = [t[a:b] for a, b in zip(lo, hi)]
    parts_k = [np.full(b - a, k) for k, (a, b) in enumerate(zip(lo, hi))]
    return (np.concatenate(parts_t) if parts_t else np.zeros(0)), (np.concatenate(parts_k) if parts_k else np.zeros(0, int))


# =============================================================================
# Tone metrics
# =============================================================================


def vector_strength(t_ms, f):
    if len(t_ms) == 0:
        return np.nan, np.nan
    ph = 2 * np.pi * f * t_ms * 1e-3
    r = np.abs(np.mean(np.exp(1j * ph)))
    n = len(t_ms)
    p = np.exp(-n * r ** 2)  # Rayleigh test (large-n approximation)
    return r, p


def _runs_below(x, thr):
    """(start, stop) index pairs of the runs where x < thr."""
    b = np.concatenate([[False], x < thr, [False]]).astype(int)
    d = np.diff(b)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def psth_shape(t, psth, sust, f, n_trials):
    """Onset peak, notch and class of a (latency-aligned) PSTH; t from tone onset [ms].

    Classes: none (no sustained rate), PHL (below NOTCH_MIN_FREQ: phase locking modulates the PSTH,
    no shape class), sustained/flat (no onset peak), Pri (onset peak, no notch below 90 % of the
    sustained rate), Pri-N (Ashida et al. 2019 criteria P1-P4), Onset-L (Pri-N shape with sustained
    rate < ONSET_L_MAX_SUST), dip (notch longer than NOTCH_WIDTH_MS[1], or long second notch),
    chopper-like (second peak >= half the first), undetermined (too few spikes to resolve a notch:
    even an empty bin would be within noise).
    n_trials (neurons x seeds) sets the Poisson noise of the PSTH: a run below 90 % of the
    sustained rate counts as a notch only if its minimum is also NOTCH_NOISE_SE standard errors
    below the sustained rate, so noise in the sustained part is not taken for a notch."""
    out = dict(onset_peak=np.nan, t_peak=np.nan, onset_ratio=np.nan, notch=np.nan, notch_width=np.nan,
               peak2_ratio=np.nan, psth_class="none")
    if not sust > 0:
        return out
    k = np.array([1, 2, 3, 2, 1], float)
    sm = np.convolve(psth, k / k.sum(), mode="same")
    ow = (t >= 0) & (t < 15)
    if not ow.any():
        return out
    ipk = np.flatnonzero(ow)[np.argmax(sm[ow])]
    peak = sm[ipk]
    out.update(onset_peak=peak, t_peak=t[ipk], onset_ratio=peak / sust)
    if f < NOTCH_MIN_FREQ:
        out["psth_class"] = "PHL"
        return out
    if peak / sust < ONSET_MIN_RATIO:
        out["psth_class"] = "sustained/flat"
        return out
    dt = t[1] - t[0]
    after = (t > t[ipk]) & (t < t[ipk] + 10)
    seg, ts = sm[after], t[after]
    out["notch"] = 1 - seg[ts < t[ipk] + 3].min() / sust
    lam = sust * n_trials * dt * 1e-3  # expected spikes per bin at the sustained rate
    se = sust * np.sqrt((k ** 2).sum() / k.sum() ** 2 / lam) if lam > 0 else np.inf
    deep = min(NOTCH_LEVEL * sust, sust - NOTCH_NOISE_SE * se)

    def notches(x):
        return [(a, b) for a, b in _runs_below(x, NOTCH_LEVEL * sust) if x[a:b].min() < deep]

    if deep <= 0:
        out["psth_class"] = "undetermined"
        return out
    runs = notches(seg)
    # first notch: a run below 90 % of sustained starting within 3 ms of the peak (P1)
    runs = [(a, b) for a, b in runs if ts[a] < t[ipk] + 3]
    if not runs:
        out["psth_class"] = "Pri"
        return out
    a1, b1 = runs[0]
    width = (b1 - a1) * dt
    out["notch_width"] = width
    rest = seg[b1:]
    later = notches(rest)
    i2_end = later[0][0] if later else len(rest)
    peak2 = rest[:i2_end].max() if i2_end > 0 else np.nan
    out["peak2_ratio"] = peak2 / peak
    notch2 = (later[0][1] - later[0][0]) * dt if later and ts[b1 + later[0][0]] < t[ipk] + 6 else 0.0
    if width > NOTCH_WIDTH_MS[1] or notch2 >= NOTCH2_MAX_MS:
        cls = "dip"
    elif width < NOTCH_WIDTH_MS[0]:
        cls = "Pri"
    elif np.isfinite(peak2) and peak2 >= PEAK2_MAX * peak:
        cls = "chopper-like"
    else:
        cls = "Onset-L" if sust < ONSET_L_MAX_SUST else "Pri-N"
    out["psth_class"] = cls
    return out


def tone_metrics(run, side, pop, half_oct):
    s = run["stim"]
    f, t0, on, pre = s["freq_hz"], s["pre_ms"], s["on_ms"], s["pre_ms"]
    t_end = t0 + on
    total = pre + on + s["post_ms"]
    edges = np.arange(0, total + PSTH_BIN_MS, PSTH_BIN_MS)
    hist = np.zeros(len(edges) - 1)
    n_spont = n_on = n_sust = 0
    n_mirror, mirror_ms = 0, 0.0
    fsl = []  # [seed][neuron]
    per_neuron_sust = None
    cvs, cvs_dt = [], []
    tone_spk = None  # [neuron][seed] spike times from tone onset
    n_sel = n_seeds = 0
    for fpath in run["files"]:
        d = load_spikes(fpath)
        idx = select(pop, d[f"{side}_{pop}"][2], *window(f, half_oct))
        n_sel = len(idx)
        if n_sel == 0:
            return None
        n_seeds += 1
        t, k = spikes_of(d, side, pop, idx)
        hist += np.histogram(t, edges)[0]
        n_spont += np.sum((t >= SPONT_SKIP_MS) & (t < pre))
        mkey = f"{MIRROR[side]}_{pop}"
        if mkey in d and mirror_ms >= 0:
            tm, _ = spikes_of(d, MIRROR[side], pop, idx)
            n_mirror += np.sum(tm >= SPONT_SKIP_MS)
            mirror_ms += d["sim_time_ms"] - SPONT_SKIP_MS
        else:
            mirror_ms = -1.0  # not saved in every seed: use the pre-stimulus window
        on_mask = (t >= t0) & (t < t_end)
        n_on += on_mask.sum()
        sm = (t >= t0 + SUST_START_MS) & (t < t_end)
        n_sust += sm.sum()
        if per_neuron_sust is None:
            per_neuron_sust = [[] for _ in range(n_sel)]
            tone_spk = [[] for _ in range(n_sel)]
        first = np.full(n_sel, np.nan)
        for kk in range(n_sel):
            tk = t[(k == kk)]
            ton = tk[(tk >= t0) & (tk < t_end)]
            if len(ton):
                first[kk] = ton[0] - t0
            tone_spk[kk].append(tk[(tk >= t0 - 5) & (tk < t_end)] - t0)
            ts = tk[(tk >= t0 + SUST_START_MS) & (tk < t_end)]
            per_neuron_sust[kk].append(ts)
            if len(ts) >= 5:
                isi = np.diff(ts)
                cvs.append(isi.std() / isi.mean())
                cvs_dt.append(isi.std() / (isi.mean() - CV_DEAD_MS))
        fsl.append(first)

    norm = n_sel * n_seeds
    psth = hist / norm / (PSTH_BIN_MS * 1e-3)
    spont_pre = n_spont / norm / ((pre - SPONT_SKIP_MS) * 1e-3)
    if mirror_ms > 0:
        spont, spont_src = n_mirror / n_sel / (mirror_ms * 1e-3), "silent_side"
    else:
        spont, spont_src = spont_pre, "pre_stimulus"
    rate = n_on / norm / (on * 1e-3)
    sust = n_sust / norm / ((on - SUST_START_MS) * 1e-3)

    centers = edges[:-1] + PSTH_BIN_MS / 2

    fsl = np.array(fsl)  # seeds x neurons
    # latency-aligned PSTH: each neuron shifted by its median first-spike latency, leave-one-out
    a_edges = np.arange(-5, on + CLASS_BIN_MS, CLASS_BIN_MS)
    a_hist = np.zeros(len(a_edges) - 1)
    with np.errstate(all="ignore"):
        lat = np.nanmedian(fsl, axis=0)
    ref = np.nanmedian(lat) if np.isfinite(lat).any() else 0.0
    for kk in range(n_sel):
        for j in range(n_seeds):
            others = np.delete(fsl[:, kk], j)
            ok = np.isfinite(others)
            shift = np.median(others[ok]) - ref if n_seeds >= 3 and ok.sum() >= 2 else 0.0
            a_hist += np.histogram(tone_spk[kk][j] - shift, a_edges)[0]
    a_psth = a_hist / norm / (CLASS_BIN_MS * 1e-3)
    shape = psth_shape(a_edges[:-1] + CLASS_BIN_MS / 2, a_psth, sust, f, norm)

    fsl_med = np.nanmedian(fsl) if np.isfinite(fsl).any() else np.nan
    if n_seeds >= 3:
        with np.errstate(all="ignore"):
            sd = np.nanstd(fsl, axis=0)
            sd[np.sum(np.isfinite(fsl), axis=0) < 3] = np.nan
        fsl_sd = np.nanmedian(sd) if np.isfinite(sd).any() else np.nan
    else:
        fsl_sd = np.nan

    vs_list, w_list, sig = [], [], []
    for parts in per_neuron_sust:
        ts = np.concatenate(parts)
        if len(ts) >= 10:
            r, p = vector_strength(ts, f)
            vs_list.append(r)
            w_list.append(len(ts))
            sig.append(p < RAYLEIGH_P)
    vs = np.average(vs_list, weights=w_list) if vs_list else np.nan
    cf = neuron_cf(pop, d[f"{side}_{pop}"][2])[idx]
    return dict(pop=pop, side=side, freq_hz=f, level_db=s["level_db"], left_level_measured=d["left_level"],
                n_neurons=n_sel, cf_lo=cf.min(), cf_hi=cf.max(), n_seeds=n_seeds,
                spont=spont, spont_pre=spont_pre, spont_src=spont_src, rate=rate, rate_sust=sust, **shape, fsl=fsl_med, fsl_sd=fsl_sd,
                vs=vs, vs_frac_sig=np.mean(sig) if sig else np.nan, cv=np.median(cvs) if cvs else np.nan,
                cv_dt=np.median(cvs_dt) if cvs_dt else np.nan,
                _psth=(centers - t0, psth), _psth_aligned=(a_edges[:-1] + CLASS_BIN_MS / 2, a_psth))


def rate_level(df):
    rows = []
    for (pop, f), g in df.groupby(["pop", "freq_hz"]):
        g = g.sort_values("level_db")
        if len(g) < 4:
            continue
        lv, r = g["level_db"].to_numpy(), g["rate"].to_numpy()
        spont = g["spont"].mean()
        rmax = r.max()
        rng = rmax - spont

        def cross(frac):
            target = spont + frac * rng
            above = np.flatnonzero(r >= target)
            if rng <= 0 or len(above) == 0:
                return np.nan
            j = above[0]
            if j == 0:
                return lv[0]
            return np.interp(target, [r[j - 1], r[j]], [lv[j - 1], lv[j]])

        thr, l90 = cross(0.1), cross(0.9)
        top = r[-1] / rmax if rmax > 0 else np.nan
        rows.append(dict(pop=pop, freq_hz=f, spont=spont, max_rate=rmax, rate_sust_max=g["rate_sust"].iloc[-1],
                         threshold_db=thr,
                         dynamic_range_db=l90 - thr, rate_at_max_level_frac=top))
    return pd.DataFrame(rows)


# =============================================================================
# Click metrics
# =============================================================================


def click_metrics(run, side, pop):
    s = run["stim"]
    t0, total = s["pre_ms"], s["total_ms"]
    edges = np.arange(0, total + CLICK_BIN_MS, CLICK_BIN_MS)
    hist = np.zeros(len(edges) - 1)
    band_fsl = {b: [] for b in CLICK_BANDS}
    n_all = n_seeds = 0
    for fpath in run["files"]:
        d = load_spikes(fpath)
        t, i, n = d[f"{side}_{pop}"]
        sel_all = select(pop, n, CFMIN_HZ, CFMAX_HZ)
        n_all, n_seeds = len(sel_all), n_seeds + 1
        tt, _ = spikes_of(d, side, pop, sel_all)
        hist += np.histogram(tt, edges)[0]
        for b in CLICK_BANDS:
            idx = select(pop, n, *b)
            tb, kb = spikes_of(d, side, pop, idx)
            m = (tb >= t0) & (tb < t0 + 10)
            # first spike per neuron after the click
            first = pd.Series(tb[m]).groupby(kb[m]).min().to_numpy() - t0
            band_fsl[b].append(first)
    psth = hist / (n_all * n_seeds) / (CLICK_BIN_MS * 1e-3)
    centers = edges[:-1] + CLICK_BIN_MS / 2 - t0
    win = (centers > 0) & (centers < 10)
    spont = psth[centers < -1].mean()
    peak_lat = centers[win][np.argmax(psth[win])]
    # onset latency: first crossing of the half-way point between spont and the peak
    half = spont + 0.5 * (psth[win].max() - spont)
    onset_lat = centers[win][np.argmax(psth[win] >= half)]
    row = dict(pop=pop, side=side, level_db=s["level_db"], n_seeds=n_seeds, spont=spont,
               onset_latency=onset_lat, peak_latency=peak_lat, peak_rate=psth[win].max(), _psth=(centers, psth))
    for b in CLICK_BANDS:
        v = np.concatenate(band_fsl[b]) if band_fsl[b] else np.zeros(0)
        row[f"fsl_{b[0]}_{b[1]}"] = np.median(v) if len(v) else np.nan
    return row


# =============================================================================
# Targets
# =============================================================================


def check_targets(df, rl, cdf):
    """Compare the metrics with monaural_targets.TARGETS -> DataFrame with status ok / low / high /
    missing (stimulus or population not simulated) / wrong class / warn (psth_class in the
    tolerated classes, the target's hi) / undetermined (too few spikes to classify the PSTH)."""
    import monaural_targets as T

    def tone_val(pop, freq, col):
        r = df[(df["pop"] == pop) & (df["freq_hz"] == freq) & (df["level_db"] == T.REF_LEVEL)] if len(df) else df
        return r[col].iloc[0] if len(r) else None

    def rl_val(pop, col):
        r = rl[(rl["pop"] == pop) & (rl["freq_hz"] == T.CF_RATE_FREQ)] if len(rl) else rl
        return r[col].iloc[0] if len(r) else None

    def click_onset(pop):
        r = cdf[(cdf["pop"] == pop) & (cdf["level_db"] == T.CLICK_LEVEL)] if len(cdf) else cdf
        return r["onset_latency"].iloc[0] if len(r) else None

    rows = []
    for pop, metric, lo, hi, note in T.TARGETS:
        if metric == "spont":
            v = df[df["pop"] == pop]["spont"].mean() if len(df) and (df["pop"] == pop).any() else None
        elif metric in ("rate_sust_max", "dynamic_range_db"):
            v = rl_val(pop, metric)
        elif metric == "vs_low":
            v = tone_val(pop, T.VS_FREQ, "vs")
        elif metric in ("cv", "cv_dt"):
            v = tone_val(pop, T.CV_FREQ, metric)
        elif metric in ("fsl", "fsl_sd"):
            v = tone_val(pop, T.FSL_FREQ, metric)
        elif metric.startswith("fsl_sd_minus_"):
            a, b = tone_val(pop, T.FSL_FREQ, "fsl_sd"), tone_val(metric[len("fsl_sd_minus_"):], T.FSL_FREQ, "fsl_sd")
            v = None if a is None or b is None else a - b
        elif metric == "psth_class":
            v = tone_val(pop, T.CLASS_FREQ, "psth_class")
        elif metric.startswith("click_delay_re_"):
            a, b = click_onset(pop), click_onset(metric[len("click_delay_re_"):])
            v = None if a is None or b is None else a - b
        elif metric == "abr_I_III":
            a, b = click_onset(pop), click_onset("parrot_ANF")
            v = None if a is None or b is None else a - b
        else:
            raise ValueError(metric)
        if v is None or (not isinstance(v, str) and not np.isfinite(v)):
            status = "missing"
        elif metric == "psth_class":
            status = "ok" if v in lo else ("warn" if hi and v in hi else
                                           "undetermined" if v == "undetermined" else "wrong class")
        else:
            status = "ok" if lo <= v <= hi else ("low" if v < lo else "high")
        target = ("/".join(lo) + (f" (warn: {'/'.join(hi)})" if hi else "")) if metric == "psth_class" \
            else f"{lo:g} to {hi:g}"
        rows.append(dict(pop=pop, metric=metric, model=v, target=target, status=status, note=note))
    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================


def plot_psth(df, out, ref_level):
    sub = df[df["level_db"] == ref_level]
    freqs = sorted(sub["freq_hz"].unique())
    pops = [p for _, p in POPS if p in set(sub["pop"])]
    if not freqs or not pops:
        return
    fig, axes = plt.subplots(len(pops), len(freqs), figsize=(3.2 * len(freqs), 1.9 * len(pops)),
                             sharex=True, squeeze=False)
    for r, pop in enumerate(pops):
        for c, f in enumerate(freqs):
            ax = axes[r, c]
            row = sub[(sub["pop"] == pop) & (sub["freq_hz"] == f)]
            if row.empty:
                ax.axis("off")
                continue
            row = row.iloc[0]
            x, y = row["_psth"]
            ax.plot(x, y, lw=0.7, color="0.6", label="pooled")
            xa, ya = row["_psth_aligned"]
            ax.plot(xa, ya, lw=0.7, color="k", label="latency-aligned (classified)")
            ax.set_xlim(-5, 60)
            ax.text(0.98, 0.95, f"{row['psth_class']}\nVS {row['vs']:.2f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7)
            if r == 0:
                ax.set_title(f"{f:g} Hz, {ref_level:g} dB", fontsize=9)
            if c == 0:
                ax.set_ylabel(f"{LABEL[pop]}\n[sp/s]", fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("time from tone onset [ms]")
    fig.tight_layout()
    fig.savefig(out / "psth.pdf")
    plt.close(fig)


def plot_rate_level(df, out):
    freqs = sorted(df["freq_hz"].unique())
    freqs = [f for f in freqs if df[df["freq_hz"] == f]["level_db"].nunique() >= 4]
    if not freqs:
        return
    fig, axes = plt.subplots(1, len(freqs), figsize=(3.5 * len(freqs), 3.2), squeeze=False)
    for ax, f in zip(axes[0], freqs):
        for _, pop in POPS:
            g = df[(df["freq_hz"] == f) & (df["pop"] == pop)].sort_values("level_db")
            if len(g):
                ax.plot(g["level_db"], g["rate"], "o-", ms=3, label=LABEL[pop])
        ax.set_title(f"{f:g} Hz")
        ax.set_xlabel("level [dB SPL]")
    axes[0, 0].set_ylabel("rate during tone [sp/s]")
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "rate_level.pdf")
    plt.close(fig)


def plot_vs_latency(df, out, ref_level):
    sub = df[df["level_db"] == ref_level]
    fig, ax = plt.subplots(figsize=(4.5, 3.3))
    for _, pop in POPS:
        g = sub[sub["pop"] == pop].sort_values("freq_hz")
        if len(g):
            ax.semilogx(g["freq_hz"], g["vs"], "o-", ms=3, label=LABEL[pop])
    ax.set_xlabel("frequency = CF [Hz]")
    ax.set_ylabel("vector strength")
    ax.set_ylim(0, 1)
    ax.set_title(f"{ref_level:g} dB", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "vs.pdf")
    plt.close(fig)

    freqs = sorted(df["freq_hz"].unique())
    freqs = [f for f in freqs if df[df["freq_hz"] == f]["level_db"].nunique() >= 4]
    if not freqs:
        return
    fig, axes = plt.subplots(1, len(freqs), figsize=(3.5 * len(freqs), 3.2), squeeze=False)
    for ax, f in zip(axes[0], freqs):
        for _, pop in POPS:
            g = df[(df["freq_hz"] == f) & (df["pop"] == pop)].sort_values("level_db")
            if len(g):
                ax.errorbar(g["level_db"], g["fsl"], yerr=g["fsl_sd"], fmt="o-", ms=3, capsize=2, label=LABEL[pop])
        ax.set_title(f"{f:g} Hz")
        ax.set_xlabel("level [dB SPL]")
    axes[0, 0].set_ylabel("first-spike latency [ms]\n(bars: jitter SD)")
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "latency.pdf")
    plt.close(fig)


def plot_click(rows, out):
    if not rows:
        return
    levels = sorted({r["level_db"] for r in rows})
    fig, axes = plt.subplots(1, len(levels), figsize=(4 * len(levels), 3.2), squeeze=False, sharey=False)
    for ax, lv in zip(axes[0], levels):
        for r in rows:
            if r["level_db"] == lv:
                x, y = r["_psth"]
                ax.plot(x, y, lw=0.8, label=f"{LABEL[r['pop']]} (onset {r['onset_latency']:.2f} ms)")
        ax.set_xlim(-1, 8)
        ax.set_title(f"click {lv:g} dB peSPL", fontsize=9)
        ax.set_xlabel("time from click [ms]")
        ax.legend(fontsize=6)
    axes[0, 0].set_ylabel("population rate, all CFs [sp/s]")
    fig.tight_layout()
    fig.savefig(out / "click.pdf")
    plt.close(fig)


# =============================================================================


def analyze(config_dir, half_oct=HALF_OCT, out=None, ref_level=60):
    config_dir = Path(config_dir)
    out = Path(out) if out else config_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_config(config_dir)
    tone_rows, click_rows = [], []
    for run in runs:
        for side, pop in POPS:
            if run["stim"]["type"] == "tone":
                r = tone_metrics(run, side, pop, half_oct)
                if r:
                    tone_rows.append(r)
            elif run["stim"]["type"] == "click":
                click_rows.append(click_metrics(run, side, pop))
    df = pd.DataFrame(tone_rows)
    if len(df):
        df.drop(columns=["_psth", "_psth_aligned"]).sort_values(["pop", "freq_hz", "level_db"]).to_csv(out / "tone_metrics.csv", index=False)
        rl = rate_level(df)
        rl.to_csv(out / "rate_level.csv", index=False)
        plot_psth(df, out, ref_level)
        plot_rate_level(df, out)
        plot_vs_latency(df, out, ref_level)
    else:
        rl = pd.DataFrame()
    cdf = pd.DataFrame(click_rows)
    if len(cdf):
        cdf.drop(columns="_psth").sort_values(["level_db", "onset_latency"]).to_csv(out / "click_metrics.csv", index=False)
        plot_click(click_rows, out)
    chk = check_targets(df, rl, cdf)
    chk.to_csv(out / "targets_check.csv", index=False)
    return df, cdf, chk, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config_dir")
    ap.add_argument("--oct", type=float, default=HALF_OCT, help="half-width of the CF window [octaves]")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ref-level", type=float, default=60, help="level for the PSTH and VS figures [dB]")
    a = ap.parse_args()
    df, cdf, chk, out = analyze(a.config_dir, a.oct, a.out, a.ref_level)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    if len(df):
        print(df[df["level_db"] == a.ref_level][["pop", "freq_hz", "n_neurons", "spont", "rate", "rate_sust",
                                                  "onset_ratio", "notch", "notch_width", "psth_class", "fsl", "fsl_sd",
                                                  "vs", "cv", "cv_dt"]].round(3).to_string(index=False))
    if len(cdf):
        print(cdf.drop(columns="_psth").round(3).to_string(index=False))
    print("\nTargets (plot/monaural_targets.py; sources in the MONAURAL_TARGETS slides):")
    c = chk.copy()
    c["model"] = c["model"].map(lambda v: v if isinstance(v, str) or v is None else round(float(v), 3))
    print(c[["pop", "metric", "model", "target", "status"]].to_string(index=False))
    n_ok, n_tot = int((c["status"] == "ok").sum()), int((c["status"] != "missing").sum())
    print(f"{n_ok}/{n_tot} checked targets in range ({int((c['status'] == 'missing').sum())} missing)")
    print(f"\noutputs: {out}")
