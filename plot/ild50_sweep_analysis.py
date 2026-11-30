"""
Analysis of an ILD50 parameter sweep produced by simulate/main_ild50_sweep.py.

For every configuration, the rate-vs-contra-level curve of the LSO neurons in a
CF window around the tone frequency (|log2(CF / f_tone)| <= --oct, default
0.01 octave, i.e. 19 neurons at 16 kHz) is pooled over the window, averaged
across seeds and fitted with the same 4-parameter sigmoid used in
paper_plots.ipynb (extract_ild50_metrics); ILD50 = ipsi_level - half-point.
--oct 0 selects only the neuron with CF closest to the tone. Neighbouring
neurons share inputs, so they are not independent samples: seeds are the
resampling unit. Seeds are bootstrapped to get confidence intervals, and
differences from the baseline are paired (same bootstrap seed indices for
both), since all configurations share the same seeds. Every output reports the
window (half-width in octaves, number of neurons, CF range in Hz).

CF profile: ILD50 depends strongly on the CF offset from the tone, so neurons
are not pooled across the whole responding band. The same analysis is repeated
in windows of the same half-width centred at PROFILE_CENTERS octaves from the
tone (profile.csv, profile_*.pdf). Disable it with --no-profile.

Usage (run from plot/):
    python ild50_sweep_analysis.py <sweep_dir>                 # e.g. .../ild50_sweep/oat/tone_16000Hz_60dB
    python ild50_sweep_analysis.py <sweep_dir> --pilot         # SE(ILD50) vs number of seeds
    python ild50_sweep_analysis.py <oat_dir> <oat2_dir> --out <dir>  # merge sweeps sharing seeds
Options: --pop LSO --side L --oct 0.01 --n-boot 500 --split --no-profile --n-boot-profile 200 --jobs -1

Outputs go to <sweep_dir>/analysis/: summary.csv (centre window), profile.csv (all windows), and figures
for one-at-a-time effects, tornado, seed-averaged curves, baseline curve with fit, CF profiles, 2D grids
and (with --pilot) seed count.
If MNTBC counts were saved, also the MNTB diagnostic (mntb_*.pdf, mntb in
summary.csv): rate-level curves of the MNTB inhibiting the analysed LSO
(same side, driven by contra GBCs) and the shift of its half-max level
against the shift of the LSO half-point.
Functions can also be imported in a notebook.
"""
import argparse
import json
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brian2 import Hz

from analyze.report import extract_ild50_metrics, greenwood_cf_array, take_closest
from cochleas.consts import CFMAX, CFMIN

R2_MIN = 0.9  # fits below this are flagged
MIN_DYN_RANGE = 0.1  # (max-min)/max below this -> curve considered flat
MIN_MAX_RATE = 20.0  # Hz (~1 spike per trial in 60 ms); below this the LSO is considered silent
# Non-sigmoid curves (R² stays > 0.9 for them, so it does not catch them). ILD50 is only defined if
# the sigmoid describes the curve:
# - PLATEAU_TOL: both fitted plateaus must lie within this fraction of the data range (max - min) of
#   the highest / lowest measured rate. Catches curves that do not level off within 0-90 dB (the fit
#   extrapolates a plateau) and step + slowly falling tail (the tail goes below the fitted floor).
# - MIN_SPAN_STEPS: the 10-90 % transition of the fit (4.39 x width) must span at least this many
#   level steps; otherwise the whole transition lies between two measured levels and the half-point
#   is not resolved.
PLATEAU_TOL = 0.15
MIN_SPAN_STEPS = 2

HALF_OCT = 0.01  # default half-width of the CF window [octaves]: 19 LSO neurons at 16 kHz
# Window centres of the CF profile [octaves from the tone]. At 16 kHz / ipsi 60 dB the left LSO
# responds over about -0.13 ... +0.23 octave (CF 14.6-18.7 kHz).
PROFILE_CENTERS = (-0.15, -0.1, -0.05, -0.025, 0.0, 0.025, 0.05, 0.1, 0.15, 0.2)

# =============================================================================
# Loading
# =============================================================================


def select_neurons(n_neurons, target_cf_hz, bw=0):
    """Indices of the neuron closest to target_cf_hz (+- bw neighbours), as in get_avg_rate_vs_cue.
    Used for the single neuron whose timing is recorded; the ILD50 analysis uses cf_window."""
    cf = greenwood_cf_array(CFMIN / Hz, CFMAX / Hz, n_neurons) / Hz
    _, idx = take_closest(cf, target_cf_hz)
    idx = min(idx, n_neurons - 1)
    return np.arange(max(0, idx - bw), min(n_neurons - 1, idx + bw) + 1), cf[idx]


def cf_window(n_neurons, tone_hz, half_oct=HALF_OCT, center_oct=0.0):
    """Neurons with |log2(CF / (tone_hz * 2**center_oct))| <= half_oct (Greenwood map as in the model).
    half_oct = 0, or a window holding no neuron, gives the single neuron with CF closest to the centre.
    Returns (indices, info): info has the window centre and half-width [oct], the number of neurons
    and their CF range [Hz]."""
    cf = greenwood_cf_array(CFMIN / Hz, CFMAX / Hz, n_neurons) / Hz
    dist = np.abs(np.log2(cf / (tone_hz * 2.0 ** center_oct)))
    idx = np.flatnonzero(dist <= half_oct + 1e-12)
    if len(idx) == 0:
        idx = np.array([int(np.argmin(dist))])
    info = dict(center_oct=float(center_oct), half_oct=float(half_oct), n_neurons=int(len(idx)),
                cf_lo=float(cf[idx[0]]), cf_hi=float(cf[idx[-1]]))
    return idx, info


def window_label(w):
    if w["n_neurons"] == 1:
        return f"single neuron, CF {w['cf_lo']:.0f} Hz"
    return (f"CF {w['center_oct']:+g} oct ± {w['half_oct']:g} oct: {w['n_neurons']} neurons, "
            f"{w['cf_lo']:.0f}–{w['cf_hi']:.0f} Hz")


def load_sweep(sweep_dir, pop="LSO", side="L", half_oct=HALF_OCT, centers=(0.0,)):
    """
    Returns {config_name: {"values", "overrides", "seeds", "rates" (n_seeds x n_cues, Hz, centre window),
    "window" (centre window info, see cf_window), "profile" {centre_oct: rates}, "windows"
    {centre_oct: info}, "cues", "ipsi_level", "tone_hz", "threads"}}. Rates are the mean rate per
    neuron of the window. The centre window (0 octave) is always included.
    """
    sweep_dir = Path(sweep_dir)
    centers = sorted({float(k) for k in centers} | {0.0})
    configs = {}
    for cfg_dir in sorted(p for p in sweep_dir.iterdir() if p.is_dir() and p.name != "analysis"):
        files = sorted(cfg_dir.glob("seed_*.npz"))
        if not files:
            continue
        seeds, prof, windows, ipsi, threads = [], {k: [] for k in centers}, {}, [], set()
        for f in files:
            d = np.load(f)
            counts = d[f"counts_{side}_{pop}"]
            for k in centers:
                sel, windows[k] = cf_window(counts.shape[1], float(d["tone_freq_hz"]), half_oct, k)
                prof[k].append(counts[:, sel].sum(axis=1) / (len(sel) * float(d["sim_time_ms"]) / 1000))
            seeds.append(int(d["seed"]))
            ipsi.append(float(d["ipsi_level"]))
            threads.add(int(d["threads"]))
        order = np.argsort(seeds)
        profile = {k: np.asarray(v)[order] for k, v in prof.items()}
        configs[cfg_dir.name] = {
            "values": json.loads(str(d["values"])),
            "overrides": json.loads(str(d["overrides"])),
            "seeds": np.asarray(seeds)[order],
            "rates": profile[0.0],
            "window": windows[0.0],
            "profile": profile,
            "windows": windows,
            "cues": np.asarray(d["cues"], dtype=float),
            "ipsi_level": float(np.mean(ipsi)),
            "tone_hz": float(d["tone_freq_hz"]),
            "threads": threads,
        }
    all_threads = set().union(*(c["threads"] for c in configs.values())) if configs else set()
    if len(all_threads) > 1:
        warnings.warn(f"Runs used different NEST thread counts {all_threads}: seeds are not paired across them.")
    return configs


def load_sweeps(sweep_dirs, pop="LSO", side="L", half_oct=HALF_OCT, centers=(0.0,)):
    """load_sweep over several sweep dirs (e.g. oat + oat2) merged into one dict.
    A config present in more than one dir (the baseline) must have identical data on the shared
    seeds, otherwise the sweeps are not paired; its seeds are pooled. Every config gets the values
    of all swept params (defaults filled in), so OAT tables span all sweeps."""
    merged = {}
    for d in sweep_dirs:
        for name, c in load_sweep(d, pop, side, half_oct, centers).items():
            if name not in merged:
                merged[name] = c
                continue
            m = merged[name]
            common = np.intersect1d(m["seeds"], c["seeds"])
            mi, ci = np.searchsorted(m["seeds"], common), np.searchsorted(c["seeds"], common)
            if not all(np.array_equal(m["profile"][k][mi], c["profile"][k][ci]) for k in m["profile"]):
                raise ValueError(f"'{name}' differs between sweeps on the shared seeds {common}: not paired")
            new = ~np.isin(c["seeds"], m["seeds"])
            seeds = np.concatenate([m["seeds"], c["seeds"][new]])
            order = np.argsort(seeds)
            m["seeds"] = seeds[order]
            m["profile"] = {k: np.concatenate([v, c["profile"][k][new]])[order] for k, v in m["profile"].items()}
            m["rates"] = m["profile"][0.0]
            m["values"] = {**c["values"], **m["values"]}
            m["threads"] |= c["threads"]
    # default of each swept param: its value in any config that does not override it (configs of
    # different sweeps record different params, so the baseline alone may not list them all)
    defaults = {}
    for c in merged.values():
        for k, v in c["values"].items():
            if k not in c["overrides"]:
                defaults.setdefault(k, v)
    for c in merged.values():
        c["values"] = {**defaults, **c["values"]}
    return merged


# =============================================================================
# Fitting / bootstrap
# =============================================================================


def fit_curve(cues, rate, ipsi_level):
    """ILD50 metrics of one (seed-averaged) curve; NaNs if the fit fails."""
    out = dict(ild50=np.nan, half=np.nan, slope=np.nan, steepness=np.nan, max_rate=float(np.max(rate)),
               min_rate=float(np.min(rate)), r2=np.nan, plateau_err=np.nan, span_db=np.nan, ok=False,
               flag="no fit")
    if out["max_rate"] <= 0:
        out["flag"] = "silent"
        return out
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = extract_ild50_metrics(cues, rate, normalize=False)
    except (RuntimeError, ValueError):
        return out
    fp = m["fit_params"]
    # slope is the sigmoid width in dB (larger = flatter); steepness is the rate change per dB at the
    # half-point, |top - bottom| / (4 * slope), larger = steeper
    out.update(ild50=ipsi_level - m["ild50"], half=m["ild50"], slope=m["slope"],
               steepness=float(abs(fp["top"] - fp["bottom"]) / (4 * abs(fp["slope"]))), r2=m["r_squared"])
    flat = (out["max_rate"] - out["min_rate"]) / out["max_rate"] < MIN_DYN_RANGE
    in_range = cues.min() <= m["ild50"] <= cues.max()
    silent = out["max_rate"] < MIN_MAX_RATE
    # sigmoid shape: fitted plateaus vs measured extremes, and transition resolved by the level grid
    rng = out["max_rate"] - out["min_rate"]
    top, bot = max(fp["top"], fp["bottom"]), min(fp["top"], fp["bottom"])
    out["plateau_err"] = float(max(top - out["max_rate"], bot - out["min_rate"]) / rng) if rng > 0 else np.nan
    out["span_db"] = float(4.39 * abs(fp["slope"]))
    step = float(np.min(np.diff(np.unique(cues))))
    reasons = [r for r, bad in (("silent", silent), ("flat", flat), ("half out of range", not in_range),
                                (f"R2<{R2_MIN:g}", m["r_squared"] < R2_MIN),
                                ("plateau not reached", not out["plateau_err"] <= PLATEAU_TOL),
                                ("transition unresolved", out["span_db"] < MIN_SPAN_STEPS * step)) if bad]
    out["ok"] = not reasons
    out["flag"] = "; ".join(reasons)
    return out


def bootstrap_ild50(rates, cues, ipsi_level, boot_idx):
    """ILD50 of the seed-averaged curve for each row of boot_idx (seed indices)."""
    return np.array([fit_curve(cues, rates[idx].mean(axis=0), ipsi_level)["ild50"] for idx in boot_idx])


def _boot_idx(n_seeds, n_boot):
    # same generator seed -> same resamples for configs with the same seed set (paired deltas)
    return np.random.default_rng(0).integers(0, n_seeds, size=(n_boot, n_seeds))


def summarize(configs, n_boot=500, baseline="baseline"):
    base = configs.get(baseline)
    base_vals = base["values"] if base else {}
    base_boot_cache = {}
    rows = []
    for name, c in configs.items():
        fit = fit_curve(c["cues"], c["rates"].mean(axis=0), c["ipsi_level"])
        boot = bootstrap_ild50(c["rates"], c["cues"], c["ipsi_level"], _boot_idx(len(c["seeds"]), n_boot))
        row = {"config": name, "n_seeds": len(c["seeds"]), **c["window"], "ipsi_level": c["ipsi_level"],
               **c["values"], **fit,
               "ild50_lo": np.nanpercentile(boot, 2.5), "ild50_hi": np.nanpercentile(boot, 97.5),
               "boot_fail_frac": float(np.mean(np.isnan(boot)))}

        varied = [k for k, v in c["values"].items() if k in base_vals and not np.isclose(v, base_vals[k])]
        row["varied"] = ",".join(varied)
        if base is not None:
            # paired delta on the seeds shared with the baseline
            common = np.intersect1d(c["seeds"], base["seeds"])
            ci = np.searchsorted(c["seeds"], common)
            bi = np.searchsorted(base["seeds"], common)
            idx = _boot_idx(len(common), n_boot)
            key = tuple(common)
            if key not in base_boot_cache:
                base_boot_cache[key] = bootstrap_ild50(base["rates"][bi], base["cues"], base["ipsi_level"], idx)
            d = bootstrap_ild50(c["rates"][ci], c["cues"], c["ipsi_level"], idx) - base_boot_cache[key]
            base_fit = fit_curve(base["cues"], base["rates"][bi].mean(axis=0), base["ipsi_level"])
            sub_fit = fit_curve(c["cues"], c["rates"][ci].mean(axis=0), c["ipsi_level"])
            row.update(delta_ild50=sub_fit["ild50"] - base_fit["ild50"],
                       delta_lo=np.nanpercentile(d, 2.5), delta_hi=np.nanpercentile(d, 97.5),
                       n_paired=len(common))
            if not (base_fit["ok"] and sub_fit["ok"]):  # ILD50 undefined for one of the two: no delta
                row.update(delta_ild50=np.nan, delta_lo=np.nan, delta_hi=np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def profile_view(configs, center):
    """configs with "rates"/"window" replaced by those of the window centred at `center` octaves."""
    return {n: {**c, "rates": c["profile"][center], "window": c["windows"][center]} for n, c in configs.items()}


def summarize_profile(configs, n_boot=200, n_jobs=-1, baseline="baseline"):
    """summarize() in every CF window of the profile (one row per config and window, column
    center_oct). The windows run in parallel; bootstrap resamples are the same in every window,
    so profiles of one config are resampled jointly over seeds."""
    from joblib import Parallel, delayed
    centers = sorted(next(iter(configs.values()))["profile"])
    dfs = Parallel(n_jobs=n_jobs)(delayed(summarize)(profile_view(configs, k), n_boot, baseline) for k in centers)
    return pd.concat(dfs, ignore_index=True)


def half_max_level(cues, rate):
    """Level where an increasing rate-level curve first crosses (min+max)/2 (linear interpolation)."""
    lo, hi = float(np.min(rate)), float(np.max(rate))
    if hi <= 0 or (hi - lo) / hi < MIN_DYN_RANGE:
        return np.nan
    mid = (lo + hi) / 2
    i = int(np.argmax(rate >= mid))
    if i == 0:
        return float(cues[0])
    return float(np.interp(mid, [rate[i - 1], rate[i]], [cues[i - 1], cues[i]]))


def summarize_mntb(mntb_configs, baseline="baseline"):
    """Per config: MNTB max/min rate and half-max level of the seed-averaged curve, and its shift
    vs the baseline computed on the seeds shared with it (paired, like delta_ild50)."""
    base = mntb_configs.get(baseline)
    rows = []
    for name, c in mntb_configs.items():
        r = c["rates"].mean(axis=0)
        row = {"config": name, "mntb_max_rate": float(r.max()), "mntb_min_rate": float(r.min()),
               "mntb_half": half_max_level(c["cues"], r), "delta_mntb_half": np.nan}
        if base is not None:
            common = np.intersect1d(c["seeds"], base["seeds"])
            sub = c["rates"][np.searchsorted(c["seeds"], common)].mean(axis=0)
            ref = base["rates"][np.searchsorted(base["seeds"], common)].mean(axis=0)
            row["delta_mntb_half"] = half_max_level(c["cues"], sub) - half_max_level(base["cues"], ref)
        rows.append(row)
    return pd.DataFrame(rows)


def seed_count_curve(c, ns=None, n_rep=200):
    """SD of ILD50 across resamples of n seeds (with replacement): ≈ SE of ILD50 with n seeds."""
    n_tot = len(c["seeds"])
    ns = ns or [n for n in (3, 5, 8, 10, 15, 20, 25, 30, 40, 50) if n < n_tot] + [n_tot]
    rng = np.random.default_rng(0)
    out = []
    for n in ns:
        idx = rng.integers(0, n_tot, size=(n_rep, n))
        v = bootstrap_ild50(c["rates"], c["cues"], c["ipsi_level"], idx)
        out.append({"n_seeds": n, "se_ild50": np.nanstd(v), "fail_frac": float(np.mean(np.isnan(v)))})
    return pd.DataFrame(out)


# =============================================================================
# Plots
# =============================================================================


def _grid(n, ncols=4, size=(3.2, 2.6)):
    nrows = max(1, math.ceil(n / ncols))
    ncols = min(n, ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def oat_table(df):
    """{param: rows varying only that param, plus the baseline row, sorted by value}."""
    base = df[df["config"] == "baseline"]
    out = {}
    for p in sorted({v for v in df["varied"] if v and "," not in v}):
        out[p] = pd.concat([df[df["varied"] == p], base]).sort_values(p)
    return out


def _draw_oat(ax, p, t, metric):
    ok = t["ok"].astype(bool)
    y = t[metric].astype(float)
    ax.plot(t[p][ok], y[ok], "-", color="k", lw=1, zorder=1)
    if metric == "ild50":
        g = t[ok]
        yerr = np.vstack([g[metric] - g["ild50_lo"], g["ild50_hi"] - g[metric]])
        ax.errorbar(g[p], g[metric], yerr=yerr, fmt="none", ecolor="k", lw=1, capsize=2, zorder=1)
        span = pd.concat([g["ild50_lo"], g["ild50_hi"]])
    else:
        span = y[ok]
    # y range from the valid fits only; flagged points outside it are pinned to the edge (triangles)
    if span.notna().any():
        lo, hi = np.nanmin(span), np.nanmax(span)
        pad = 0.1 * (hi - lo) if hi > lo else 1.0
        lo, hi = lo - pad, hi + pad
        ax.set_ylim(lo, hi)
        bad = ~ok & y.notna()
        below, above = bad & (y < lo), bad & (y > hi)
        ax.plot(t[p][below], np.full(below.sum(), lo), "v", mfc="w", mec="k", ms=6, clip_on=False, zorder=2)
        ax.plot(t[p][above], np.full(above.sum(), hi), "^", mfc="w", mec="k", ms=6, clip_on=False, zorder=2)
    ax.plot(t[p][ok], y[ok], "o", color="k", ms=4, zorder=2)
    ax.plot(t[p][~ok], y[~ok], "o", mfc="w", mec="k", ms=4, zorder=2, label="flagged fit")
    b = t[t["config"] == "baseline"]
    ax.plot(b[p], b[metric], "D", color="C3", ms=6, zorder=3, label="baseline")
    ax.set_xlabel(p, fontsize=8)
    ax.set_ylabel({"ild50": "ILD50 [dB]", "max_rate": "max rate [Hz]", "slope": "sigmoid width [dB]", "steepness": "steepness at half-point [Hz/dB]",
                   "mntb_half": "MNTB half-max level [dB]",
                   "mntb_max_rate": "MNTB max rate [Hz]"}.get(metric, metric))


def plot_oat(df, metric="ild50"):
    tables = oat_table(df)
    fig, axes = _grid(len(tables))
    for ax, (p, t) in zip(axes, tables.items()):
        _draw_oat(ax, p, t, metric)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_tornado(df):
    """ΔILD50 at the lowest/highest tested value with a valid fit (flagged fits are excluded,
    and listed in the label), with paired 95% CI whiskers."""
    rows = []
    for p, t in oat_table(df).items():
        t = t[t["config"] != "baseline"]
        good = t[t["ok"].astype(bool)]
        bad = t[~t["ok"].astype(bool)][p]
        if good.empty:
            continue
        lo, hi = good.iloc[0], good.iloc[-1]  # smallest / largest value with a valid fit
        label = f"{p}  [{lo[p]:g} … {hi[p]:g}]"
        if len(bad):
            label += "  ✕ fails at " + ", ".join(f"{v:g}" for v in bad)
        rows.append((label, lo, hi))
    rows.sort(key=lambda r: np.nanmax(np.abs([r[1]["delta_ild50"], r[2]["delta_ild50"]])))
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.2))
    y = np.arange(len(rows))
    for off, k, color, name in ((-0.2, 1, "C0", "lowest valid value"), (0.2, 2, "C3", "highest valid value")):
        d = np.array([r[k]["delta_ild50"] for r in rows])
        err = np.vstack([d - [r[k]["delta_lo"] for r in rows], [r[k]["delta_hi"] for r in rows] - d])
        ax.barh(y + off, d, height=0.4, color=color, label=name)
        ax.errorbar(d, y + off, xerr=err, fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("ΔILD50 vs baseline [dB]", fontsize=11)
    ax.set_title("whiskers: paired 95% CI;  ✕: values with failed fit (excluded)", fontsize=8)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def _draw_curves(ax, p, t, configs, ylabel):
    cmap = plt.get_cmap("viridis", len(t))
    for i, (_, row) in enumerate(t.iterrows()):
        c = configs[row["config"]]
        is_base = row["config"] == "baseline"
        ax.plot(c["cues"], c["rates"].mean(axis=0), "-", color="C3" if is_base else cmap(i),
                lw=2 if is_base else 1.2, label=f"{row[p]:g}")
    ax.set_title(p, fontsize=8)
    ax.set_xlabel("contra level [dB]", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.legend(fontsize=6, ncol=2)


def plot_curves(configs, df, ylabel="rate [Hz]"):
    tables = oat_table(df)
    fig, axes = _grid(len(tables))
    for ax, (p, t) in zip(axes, tables.items()):
        _draw_curves(ax, p, t, configs, ylabel)
    fig.tight_layout()
    return fig


def save_split(df, folder, draw, legend=False, dpi=200):
    """One PNG per OAT parameter in `folder` (same panel as the grid figure): draw(ax, param, table)."""
    folder.mkdir(parents=True, exist_ok=True)
    for p, t in oat_table(df).items():
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        draw(ax, p, t)
        # the grid panels use small hard-coded label sizes: make single panels uniform
        for txt in (ax.xaxis.label, ax.yaxis.label, ax.title):
            txt.set_fontsize(11)
            txt.set_fontweight("normal")
        ax.tick_params(labelsize=10)
        if legend:
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(folder / f"{p}.png", dpi=dpi)
        plt.close(fig)


def plot_mntb_vs_lso(df):
    """Shift of the LSO half-point vs shift of the MNTB half-max level, one point per OAT config.
    On the identity line the parameter moves ILD50 only by moving the MNTB threshold."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    base_half = df.loc[df["config"] == "baseline", "half"].iloc[0]
    tables = oat_table(df)
    cmap = plt.get_cmap("tab20")
    for i, (p, t) in enumerate(tables.items()):
        t = t[t["config"] != "baseline"]
        ok = t["ok"].astype(bool)
        x, y = t["delta_mntb_half"], t["half"] - base_half
        color, marker = cmap(i % 20), "osD^"[i // 20 % 4]  # tab20 has 20 colours: change marker after
        ax.plot(x[ok], y[ok], marker, color=color, ms=5, label=p)
        ax.plot(x[~ok], y[~ok], marker, mfc="w", mec=color, ms=5)
    lim = np.nanmax(np.abs(ax.get_xlim() + ax.get_ylim()))
    ax.plot([-lim, lim], [-lim, lim], "--", color="0.5", lw=0.8, zorder=0)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("Δ MNTB half-max level [dB]")
    ax.set_ylabel("Δ LSO half-point [dB]  (= −ΔILD50)")
    ax.legend(fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    return fig


def plot_grids(df):
    """Heatmap of ILD50 for every pair of params varied together (plus their 1D/baseline rows)."""
    figs = {}
    pairs = sorted({v for v in df["varied"] if v.count(",") == 1})
    for pair in pairs:
        p1, p2 = pair.split(",")
        t = df[df["varied"].isin([pair, p1, p2, ""])]
        piv = t.pivot_table(index=p2, columns=p1, values="ild50")
        if piv.shape[0] < 2 or piv.shape[1] < 2:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(piv.shape[1]), [f"{v:g}" for v in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [f"{v:g}" for v in piv.index])
        for (i, j), v in np.ndenumerate(piv.values):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7, color="w")
        ax.set_xlabel(p1)
        ax.set_ylabel(p2)
        fig.colorbar(im, ax=ax, label="ILD50 [dB]")
        fig.tight_layout()
        figs[pair] = fig
    return figs


def plot_baseline_curve(c, title="baseline"):
    """Rate vs contra level: single seeds (thin), seed mean ± SEM, sigmoid fit and ILD50."""
    rates, cues = c["rates"], c["cues"]
    mean = rates.mean(axis=0)
    sem = rates.std(axis=0, ddof=1) / np.sqrt(len(rates)) if len(rates) > 1 else np.zeros_like(mean)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for r in rates:
        ax.plot(cues, r, "-", color="0.8", lw=0.6, zorder=1)
    ax.errorbar(cues, mean, yerr=sem, fmt="o", color="k", ms=4, capsize=2, zorder=3,
                label=f"mean ± SEM ({len(rates)} seeds)")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = extract_ild50_metrics(cues, mean, normalize=False)
    x = np.linspace(cues.min(), cues.max(), 300)
    ax.plot(x, m["fit_curve_fn"](x), "-", color="C3", lw=1.5, zorder=2, label="sigmoid fit")
    ax.axvline(m["ild50"], color="C3", ls="--", lw=1)
    ax.set_title(f"{title}: ILD50 = {c['ipsi_level'] - m['ild50']:.1f} dB "
                 f"(half-point {m['ild50']:.1f} dB, ipsi {c['ipsi_level']:g} dB)", fontsize=9)
    ax.set_xlabel("contra level [dB]", fontsize=11)
    ax.set_ylabel("LSO rate per neuron [Hz]", fontsize=11)
    ax.legend(fontsize=8, title=window_label(c["window"]), title_fontsize=7)
    fig.tight_layout()
    return fig


def _cf_top_axis(ax, tone_hz):
    top = ax.secondary_xaxis("top", functions=(lambda x: tone_hz * 2.0 ** x / 1000,
                                               lambda k: np.log2(np.maximum(k, 1e-9) * 1000 / tone_hz)))
    top.set_xlabel("window centre CF [kHz]", fontsize=8)


def plot_profile(prof, configs, name="baseline"):
    """ILD50 (95% CI) and max/min rate vs CF window centre for one config; window sizes on top."""
    t = prof[prof["config"] == name].sort_values("center_oct")
    ok = t["ok"].astype(bool)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ax = axes[0]
    ax.errorbar(t["center_oct"][ok], t["ild50"][ok], yerr=[t["ild50"][ok] - t["ild50_lo"][ok],
                t["ild50_hi"][ok] - t["ild50"][ok]], fmt="o-", color="k", ms=4, capsize=2)
    ax.set_ylabel("ILD50 [dB]")
    for _, r in t.iterrows():
        ax.annotate(f"{r['n_neurons']}", (r["center_oct"], 0), xycoords=("data", "axes fraction"),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6, color="0.4")
    axes[1].plot(t["center_oct"], t["max_rate"], "o-", ms=4, label="max")
    axes[1].plot(t["center_oct"], t["min_rate"], "o-", ms=4, label="min")
    axes[1].set_ylabel("rate per neuron [Hz]")
    axes[1].legend(fontsize=8)
    tone = configs[name]["tone_hz"]
    for ax in axes:
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set_xlabel("CF window centre [oct from tone]")
        _cf_top_axis(ax, tone)
    fig.suptitle(f"{name}: windows ± {t['half_oct'].iloc[0]:g} oct (grey numbers: neurons per window)",
                 fontsize=9)
    fig.tight_layout()
    return fig


def _draw_profile_oat(ax, p, t, prof):
    """ΔILD50 vs CF window centre, one line per value of OAT parameter p (flagged fits discarded)."""
    t = t[t["config"] != "baseline"]
    cmap = plt.get_cmap("viridis", max(len(t), 2))
    valid = []
    for i, (_, row) in enumerate(t.iterrows()):
        g = prof[prof["config"] == row["config"]].sort_values("center_oct")
        ok = g["ok"].astype(bool)
        valid.append(g["delta_ild50"][ok])
        ax.plot(g["center_oct"][ok], g["delta_ild50"][ok], "o-", color=cmap(i), ms=3, lw=1, label=f"{row[p]:g}")
    # y range from the valid fits only (flagged points outside it are clipped)
    v = pd.concat(valid).dropna() if valid else pd.Series(dtype=float)
    if len(v):
        lo, hi = min(v.min(), 0), max(v.max(), 0)
        pad = 0.1 * (hi - lo) if hi > lo else 1.0
        ax.set_ylim(lo - pad, hi + pad)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(0, color="0.6", lw=0.6)
    ax.set_title(p, fontsize=8)
    ax.set_xlabel("CF window centre [oct]", fontsize=8)
    ax.set_ylabel("ΔILD50 vs baseline [dB]", fontsize=8)
    ax.legend(fontsize=6, ncol=2)


def plot_profile_oat(prof, df):
    tables = oat_table(df)
    fig, axes = _grid(len(tables))
    for ax, (p, t) in zip(axes, tables.items()):
        _draw_profile_oat(ax, p, t, prof)
    fig.tight_layout()
    return fig


def plot_seed_count(sc, target_se=None):
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(sc["n_seeds"], sc["se_ild50"], "o-", color="k")
    if target_se:
        ax.axhline(target_se, color="C3", ls="--", lw=1, label=f"target {target_se} dB")
        ax.legend(fontsize=8)
    ax.set_xlabel("number of seeds")
    ax.set_ylabel("SE of ILD50 [dB]")
    fig.tight_layout()
    return fig


# =============================================================================
# CLI
# =============================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dirs", nargs="+", help="one sweep dir, or several to merge (e.g. oat and oat2)")
    ap.add_argument("--out", help="output dir (default <sweep_dir>/analysis; required when merging)")
    ap.add_argument("--pop", default="LSO")
    ap.add_argument("--side", default="L")
    ap.add_argument("--oct", type=float, default=HALF_OCT,
                    help="half-width of the CF window around the tone [octaves]; 0 = nearest neuron only")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--pilot", action="store_true", help="SE(ILD50) vs number of seeds for the baseline")
    ap.add_argument("--target-se", type=float, default=1.0, help="dB, used by --pilot")
    ap.add_argument("--split", action="store_true",
                    help="also save every OAT panel as its own PNG, in one folder per figure")
    ap.add_argument("--no-profile", action="store_true", help="skip the CF profile (PROFILE_CENTERS windows)")
    ap.add_argument("--n-boot-profile", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers for the CF profile")
    args = ap.parse_args()

    if len(args.sweep_dirs) > 1 and not args.out:
        ap.error("--out is required when merging several sweep dirs")
    out = Path(args.out) if args.out else Path(args.sweep_dirs[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    centers = (0.0,) if args.no_profile else PROFILE_CENTERS
    configs = load_sweeps(args.sweep_dirs, args.pop, args.side, args.oct, centers)
    print(f"loaded {len(configs)} configs, seeds per config: "
          f"{sorted({len(c['seeds']) for c in configs.values()})}")
    print(f"analysed window: {window_label(next(iter(configs.values()))['window'])}")

    if args.pilot:
        sc = seed_count_curve(configs["baseline"])
        print(sc.to_string(index=False))
        enough = sc[sc["se_ild50"] <= args.target_se]
        print(f"-> smallest n with SE <= {args.target_se} dB: "
              f"{int(enough['n_seeds'].min()) if len(enough) else 'not reached'}")
        sc.to_csv(out / "seed_count.csv", index=False)
        plot_seed_count(sc, args.target_se).savefig(out / "seed_count.pdf")

    df = summarize(configs, n_boot=args.n_boot)
    if "baseline" in configs:
        plot_baseline_curve(configs["baseline"]).savefig(out / "baseline_curve.png", dpi=200)
    mntb_configs = None
    if args.pop == "LSO":
        try:
            mntb_configs = load_sweeps(args.sweep_dirs, "MNTBC", args.side, args.oct)
            df = df.merge(summarize_mntb(mntb_configs), on="config", how="left")
        except KeyError:
            print("no MNTBC counts saved: skipping MNTB diagnostic")
    df.to_csv(out / "summary.csv", index=False)
    cols = ["config", "n_seeds", "ild50", "ild50_lo", "ild50_hi", "delta_ild50", "delta_lo", "delta_hi",
            "max_rate", "slope", "steepness", "r2", "ok"]
    print(df[[c for c in cols if c in df]].round(2).to_string(index=False))

    if any(v and "," not in v for v in df["varied"]):
        metrics = ["ild50", "max_rate", "steepness"] + (["mntb_half", "mntb_max_rate"] if mntb_configs is not None else [])
        for metric in metrics:
            plot_oat(df, metric).savefig(out / f"oat_{metric}.pdf")
        plot_tornado(df).savefig(out / "tornado.pdf")
        plot_curves(configs, df).savefig(out / "curves.pdf")
        if mntb_configs is not None:
            plot_curves(mntb_configs, df, ylabel="MNTB rate [Hz]").savefig(out / "mntb_curves.pdf")
            plot_mntb_vs_lso(df).savefig(out / "mntb_vs_lso.pdf")
        if args.split:
            for metric in metrics:
                save_split(df, out / f"oat_{metric}", lambda ax, p, t, m=metric: _draw_oat(ax, p, t, m), legend=True)
            save_split(df, out / "curves", lambda ax, p, t: _draw_curves(ax, p, t, configs, "rate [Hz]"))
            if mntb_configs is not None:
                save_split(df, out / "mntb_curves",
                           lambda ax, p, t: _draw_curves(ax, p, t, mntb_configs, "MNTB rate [Hz]"))
            for name, fig in (("tornado", plot_tornado(df)),) + (
                    (("mntb_vs_lso", plot_mntb_vs_lso(df)),) if mntb_configs is not None else ()):
                (out / name).mkdir(exist_ok=True)
                fig.savefig(out / name / f"{name}.png", dpi=200)
    for pair, fig in plot_grids(df).items():
        fig.savefig(out / f"grid_{pair.replace(',', '__')}.pdf")

    if not args.no_profile:
        prof = summarize_profile(configs, n_boot=args.n_boot_profile, n_jobs=args.jobs)
        prof.to_csv(out / "profile.csv", index=False)
        if "baseline" in configs:
            b = prof[prof["config"] == "baseline"].sort_values("center_oct")
            print("\nbaseline CF profile:")
            print(b[["center_oct", "n_neurons", "cf_lo", "cf_hi", "ild50", "ild50_lo", "ild50_hi", "max_rate",
                     "r2", "ok"]].round(2).to_string(index=False))
            plot_profile(prof, configs).savefig(out / "profile_baseline.pdf")
        if any(v and "," not in v for v in df["varied"]):
            plot_profile_oat(prof, df).savefig(out / "profile_oat_delta.pdf")
            if args.split:
                save_split(df, out / "profile_oat_delta", lambda ax, p, t: _draw_profile_oat(ax, p, t, prof))
    print(f"results in {out.resolve()}")
