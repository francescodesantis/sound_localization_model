"""
Relative excitation/inhibition timing at the LSO vs ILD50 (sweeps "dt" and "dt_invariance" of
simulate/ild50_sweep_config.py, optionally merged with the delay configs of the oat results).

Sign convention: dt < 0 inhibition leads, dt > 0 excitation leads.
- dt_syn = (ANFs2GBCs + GBCs2MNTBCs + MNTBCs2LSO) - (ANFs2SBCs + SBCs2LSO): synaptic delays only.
- dt_eff(L) = t_inh - t_exc measured at the analysed LSO neuron, as the half-rise times of the
  seed-averaged g_in and g_ex onsets at each contra level L. It includes the ANF latencies and the
  integration times of SBC, GBC and MNTB. Stage latencies (half-rise of the input-tree PSTHs,
  at the spiking neuron, before the synaptic delay to the next stage) decompose it.
  Only sweeps run with "timing": True have these recordings. For the other delay configs dt_eff is
  predicted as baseline dt_eff(L) + (dt_syn - dt_syn_baseline) (the network is feedforward, so
  synaptic delays add to the arrival times); the configs with recordings check this additivity.
  dt_eff at ILD 0 (contra = ipsi level) is the top x axis of ild50_vs_dt.pdf and column dt_eff_ild0.

Invariance: configs with the same dt_syn must have identical LSO and MNTB spike counts on every
shared seed (a common shift of both branches only delays the LSO output).

Neurons: ILD50 is fitted on the LSO neurons of a CF window around the tone (--oct half-width, default
0.01 octave = 19 neurons at 16 kHz, see ild50_sweep_analysis.cf_window), and the CF profile repeats it
in windows centred at PROFILE_CENTERS octaves from the tone (dt_profile.csv, dt_profile.pdf). The timing
recordings exist only for the single neuron with CF closest to the tone, so dt_eff is that neuron's,
evaluated at the half-point of the window fit (--oct 0 makes both the same neuron).

Usage (run from plot/):
    python ild50_dt_analysis.py <dt_dir> [<dt_invariance_dir> <oat_dir>] [--out <dir>]
Options: --oct 0.01 --n-boot 500 --window 50 --no-profile --n-boot-profile 200 --jobs -1
Outputs (<dt_dir>/analysis/ by default): dt_summary.csv, dt_profile.csv, invariance.csv, latencies.csv,
ild50_vs_dt.pdf, dt_curves.pdf, dt_profile.pdf, dt_curves_profile.pdf, latencies.pdf, dt_eff.pdf.
"""
import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ild50_sweep_analysis import (HALF_OCT, PROFILE_CENTERS, cf_window, load_sweeps, select_neurons, summarize,
                                  summarize_profile, window_label)
from simulate.models.BrainstemModel.params import Parameters

EXC_PATH = ["SYN_DELAYS.ANFs2SBCs", "SYN_DELAYS.SBCs2LSO"]
INH_PATH = ["SYN_DELAYS.ANFs2GBCs", "SYN_DELAYS.GBCs2MNTBCs", "SYN_DELAYS.MNTBCs2LSO"]
STAGES = ["ANF_ipsi", "SBC", "ANF_contra", "GBC", "MNTBC"]
PSTH_BIN = 0.1  # ms
PSTH_SMOOTH = 5  # bins (boxcar)
G_IN_MIN_PEAK = 0.1  # g_in onset below this fraction of its largest peak (over levels) -> no inhibition
REF_LEVEL = 60.0  # contra level [dB] where the nominal ILD is 0 (ipsi 60 dB): reference for dt_eff

_P = Parameters()


def _default(path):
    group, attr = path.split(".")
    return float(getattr(getattr(_P, group), attr))


def dt_syn(values):
    v = lambda k: float(values.get(k, _default(k)))
    return round(sum(v(k) for k in INH_PATH) - sum(v(k) for k in EXC_PATH), 6)


def is_delay_config(values):
    return all(k.startswith("SYN_DELAYS.") for k, v in values.items() if not np.isclose(v, _default(k)))


def config_dirs(sweep_dirs):
    """{config name: [dirs holding it]} (a config may appear in several sweeps, e.g. the baseline)."""
    out = {}
    for d in sweep_dirs:
        for p in sorted(Path(d).iterdir()):
            if p.is_dir() and p.name != "analysis" and any(p.glob("seed_*.npz")):
                out.setdefault(p.name, []).append(p)
    return out


# =============================================================================
# Invariance
# =============================================================================


def check_invariance(groups, dirs, half_oct=HALF_OCT):
    """Within each dt_syn group, compare every config with the first one on shared seeds.
    Reports the absolute spike-count difference of the analysed LSO window and of all left
    LSO and MNTB neurons. Only relative timing is preserved: the absolute arrival time differs,
    so neurons whose response overlaps the start (initial V_m relaxing to E_L) or the end of the
    simulation can differ; the analysed neuron is the one the ILD50 claim rests on."""
    rows = []
    for dt, names in groups.items():
        ref = names[0]
        for name in names[1:]:
            files = {f.name: f for f in dirs[name][0].glob("seed_*.npz")}
            ref_files = {f.name: f for f in dirs[ref][0].glob("seed_*.npz")}
            shared = sorted(set(files) & set(ref_files))
            n_sel = n_lso = n_mntb = 0
            for s in shared:
                a, b = np.load(files[s]), np.load(ref_files[s])
                d_lso = np.abs(a["counts_L_LSO"].astype(int) - b["counts_L_LSO"].astype(int))
                sel, _ = cf_window(d_lso.shape[1], float(a["tone_freq_hz"]), half_oct)
                n_sel += int(d_lso[:, sel].sum())
                n_lso += int(d_lso.sum())
                n_mntb += int(np.abs(a["counts_L_MNTBC"].astype(int) - b["counts_L_MNTBC"].astype(int)).sum())
            rows.append(dict(dt_syn=dt, config=name, reference=ref, n_seeds=len(shared),
                             diff_analysed=n_sel, diff_all_LSO=n_lso, diff_all_MNTB=n_mntb,
                             identical_analysed=n_sel == 0 and len(shared) > 0,
                             identical_all=n_sel + n_lso + n_mntb == 0 and len(shared) > 0))
    return pd.DataFrame(rows)


# =============================================================================
# Timing
# =============================================================================


def half_rise(t, y, window, min_peak=0.0):
    """First time y reaches half of its maximum within t < window (linear interpolation)."""
    m = t < window
    t, y = t[m], y[m]
    peak = y.max() if len(y) else 0.0
    if peak <= min_peak:
        return np.nan
    i = int(np.argmax(y >= peak / 2))
    if i == 0:
        return float(t[0])
    return float(np.interp(peak / 2, [y[i - 1], y[i]], [t[i - 1], t[i]]))


def load_timing(cfg_dir, window):
    """Seed-averaged g traces and tree PSTHs of one config -> per-level arrival times (ms)."""
    files = sorted(cfg_dir.glob("seed_*.npz"))
    if not files or "timing_g_ex" not in np.load(files[0]).files:
        return None
    d0 = np.load(files[0])
    cues, t, sim = d0["cues"], d0["timing_t"].astype(float), float(d0["sim_time_ms"])
    sel, _ = select_neurons(d0["counts_L_LSO"].shape[1], float(d0["tone_freq_hz"]))
    if int(d0["timing_idx_LSO"][0]) != int(sel[0]):
        raise ValueError(f"{cfg_dir}: recorded LSO neuron {d0['timing_idx_LSO']} is not the analysed one {sel}")
    g_ex = np.mean([np.load(f)["timing_g_ex"] for f in files], axis=0)
    g_in = np.mean([np.load(f)["timing_g_in"] for f in files], axis=0)
    edges = np.arange(0, sim + PSTH_BIN, PSTH_BIN)
    centers = edges[:-1] + PSTH_BIN / 2
    kernel = np.ones(PSTH_SMOOTH) / PSTH_SMOOTH
    out = {"cues": cues, "g_ex": [], "g_in": []}
    g_in_floor = G_IN_MIN_PEAK * g_in[:, t < window].max()
    for i in range(len(cues)):
        out["g_ex"].append(half_rise(t, g_ex[i], window))
        out["g_in"].append(half_rise(t, g_in[i], window, g_in_floor))
    for stage in STAGES:
        times = np.concatenate([np.load(f)[f"timing_{stage}_times"] for f in files])
        level = np.concatenate([np.load(f)[f"timing_{stage}_level"] for f in files])
        out[stage] = [half_rise(centers, np.convolve(np.histogram(times[level == i], edges)[0], kernel, "same"),
                                window) for i in range(len(cues))]
    out = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    out["dt_eff"] = out["g_in"] - out["g_ex"]
    return out


def at_level(cues, y, level):
    ok = np.isfinite(y)
    if np.isnan(level) or ok.sum() < 2 or not (cues[ok].min() <= level <= cues[ok].max()):
        return np.nan
    return float(np.interp(level, cues[ok], y[ok]))


# =============================================================================
# Plots
# =============================================================================


def plot_ild50_vs_dt(df, eff_offset=None):
    """eff_offset = dt_eff(ILD 0) - dt_syn at baseline: adds a top axis in dt_eff at ILD 0."""
    df = df.sort_values("dt_syn")
    ok = df["ok"].astype(bool)
    base = df[df["config"] == "baseline"]["dt_syn"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    # discarded fits become NaN so that the line breaks at them instead of bridging the gap
    nan = lambda col: df[col].where(ok)
    ax.errorbar(df["dt_syn"], nan("ild50"), yerr=[nan("ild50") - nan("ild50_lo"), nan("ild50_hi") - nan("ild50")],
                fmt="o-", color="k", ms=4, capsize=2)
    ax.axhline(float(df[df["config"] == "baseline"]["ild50"].iloc[0]), color="C3", ls=":", lw=0.8)
    ax.set_ylabel("ILD50 [dB]")
    axes[1].plot(df["dt_syn"], df["max_rate"], "o-", ms=4, label="max")
    axes[1].plot(df["dt_syn"], df["min_rate"], "o-", ms=4, label="min")
    axes[1].set_ylabel("LSO rate [Hz]")
    axes[1].legend(fontsize=8)
    axes[2].plot(df["dt_syn"], nan("steepness"), "o-", color="k", ms=4)
    axes[2].set_ylabel("steepness [Hz/dB]")
    axes[2].set_title("at the half-point (larger = steeper)", fontsize=9)
    for ax in axes:
        ax.axvline(0, color="0.6", lw=0.8)
        for b in base:
            ax.axvline(b, color="C3", ls="--", lw=0.8)
        ax.set_xlabel("Δt_syn [ms]")
        if eff_offset is not None and np.isfinite(eff_offset):
            top = ax.secondary_xaxis("top", functions=(lambda x: x + eff_offset, lambda x: x - eff_offset))
            top.set_xlabel("Δt_eff at ILD 0 [ms]")
    note = "Δt < 0: inhibition leads.  Red dashed: baseline."
    if (~ok).any():
        note += f"  {int((~ok).sum())} non-sigmoid / failed fits discarded (Δt_syn " + \
                ", ".join(f"{x:+.2f}" for x in df["dt_syn"][~ok].drop_duplicates()) + ")."
    if eff_offset is not None and np.isfinite(eff_offset):
        note += f"  Top axis: Δt_eff at contra {REF_LEVEL:g} dB (ILD 0)."
    fig.text(0.5, 0.01, note, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def plot_latencies(tm, title="baseline"):
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for k, style in [("ANF_ipsi", "C2:"), ("SBC", "C2-"), ("g_ex", "C2o-"),
                     ("ANF_contra", "C3:"), ("GBC", "C3--"), ("MNTBC", "C3-"), ("g_in", "C3o-")]:
        ax.plot(tm["cues"], tm[k], style, ms=3, label=k + (" (at LSO)" if k.startswith("g_") else ""))
    ax.set_xlabel("contra level [dB]")
    ax.set_ylabel("half-rise time of onset [ms]")
    ax.set_title(f"{title}: stage latencies (green exc, red inh)", fontsize=9)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    return fig


def plot_dt_eff(df, timing, eff_offset=None):
    """A: measured dt_eff vs contra level (ILD 0 line, ILD50 half-point dots). B: dt_eff at ILD 0 vs
    dt_syn, the timing a given dt_syn produces at a fixed level (feedforward: dt_syn + constant).
    C: dt_eff at the ILD50 level vs dt_syn, constant if ILD50 were set by a fixed inhibitory lag.
    Filled = measured (timing recordings), hollow = predicted from the baseline by additivity."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    cmap = plt.get_cmap("viridis")
    lo, hi = df["dt_syn"].min(), df["dt_syn"].max()
    for name, tm in timing.items():
        row = df[df["config"] == name].iloc[0]
        c = cmap((row["dt_syn"] - lo) / (hi - lo or 1))
        axes[0].plot(tm["cues"], tm["dt_eff"], "-", color=c, lw=1.2, label=f"Δt_syn {row['dt_syn']:g} ms")
        if bool(row["ok"]):
            axes[0].plot(row["half"], row["dt_eff_at_half"], "o", color=c, ms=5)
    axes[0].axhline(0, color="0.6", lw=0.8)
    axes[0].axvline(REF_LEVEL, color="k", ls=":", lw=0.8)
    axes[0].set_xlabel("contra level [dB]")
    axes[0].set_ylabel("Δt_eff = t_inh − t_exc [ms]")
    axes[0].set_title(f"A. measured; dotted: ILD 0 (contra {REF_LEVEL:g} dB); dot: ILD50 level", fontsize=9)
    axes[0].legend(fontsize=7)
    for ax, col, title in ((axes[1], "dt_eff_ild0", "B. at ILD 0"),
                           (axes[2], "dt_eff_at_half", "C. at the ILD50 level (constant = fixed-lag rule)")):
        d = df.drop_duplicates("dt_syn") if col == "dt_eff_ild0" else df[df["ok"].astype(bool)]
        for src, mfc in (("predicted", "none"), ("measured", "k")):
            m = d["dt_eff_source"] == src
            ax.plot(d["dt_syn"][m], d[col][m], "o", mfc=mfc, mec="k", ms=5 if src == "measured" else 4, label=src)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(0, color="0.6", lw=0.8)
        for b in df.loc[df["config"] == "baseline", "dt_syn"]:
            ax.axvline(b, color="C3", ls="--", lw=0.8)
        ax.set_xlabel("Δt_syn [ms]")
        ax.set_ylabel(f"Δt_eff {title.split(' ', 1)[1].split(' (')[0]} [ms]")
        ax.set_title(title, fontsize=9)
    if eff_offset is not None and np.isfinite(eff_offset):
        x = np.array([lo, hi])
        axes[1].plot(x, x + eff_offset, "-", color="C0", lw=1, zorder=0,
                     label=f"Δt_syn + {eff_offset:.3f} ms (baseline)")
    axes[1].legend(fontsize=8)
    fig.text(0.5, 0.01, "Δt < 0: inhibition leads.  Red dashed: baseline.  Filled: measured (timing recordings); "
             "hollow: predicted = baseline Δt_eff + (Δt_syn − baseline Δt_syn).", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


DT_CURVES = (-2.0, -1.5, -1.0, -0.72, -0.25, 0.25, 0.75, 1.25)  # dt_syn values shown in dt_curves.pdf


def _pick_dt(df, dts):
    """Rows of df closest to the requested dt_syn values (baseline kept for its dt_syn, since the
    dt_invariance configs share it), and a function row -> (colour, line width): black = baseline,
    blue = inhibition earlier than baseline, red = later."""
    d = df.assign(_b=df["config"] != "baseline").sort_values(["_b", "dt_syn"]).drop_duplicates("dt_syn")
    pick = []
    for t in dts:
        row = d.iloc[int(np.argmin(np.abs(d["dt_syn"].values - t)))]
        if row["config"] not in [r["config"] for r in pick]:
            pick.append(row)
    base_dt = float(d.loc[d["config"] == "baseline", "dt_syn"].iloc[0])
    lim = max(abs(r["dt_syn"] - base_dt) for r in pick) or 1
    cmap, norm = plt.get_cmap("coolwarm"), plt.Normalize(-lim, lim)
    return pick, lambda r: ("k", 2.2) if r["config"] == "baseline" else (cmap(norm(r["dt_syn"] - base_dt)), 1.3)


def plot_dt_curves_profile(df, configs, prof=None, dts=DT_CURVES, ncols=5):
    """dt_curves (seed mean ± SEM) in every CF window of the profile, one panel per window, same
    y axis. Panel titles give the window's neurons, CF range and, if prof is given, baseline ILD50;
    flagged windows (baseline fit not ok) are marked."""
    pick, color = _pick_dt(df, dts)
    centers = sorted(next(iter(configs.values()))["profile"])
    nrows = int(np.ceil(len(centers) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 3.0 * nrows), sharey=True, squeeze=False)
    for ax in axes.flat[len(centers):]:
        ax.set_visible(False)
    for ax, k in zip(axes.flat, centers):
        for r in pick:
            c = configs[r["config"]]
            col, lw = color(r)
            rates = c["profile"][k]
            mean = rates.mean(axis=0)
            sem = rates.std(axis=0, ddof=1) / np.sqrt(len(rates))
            ax.plot(c["cues"], mean, "-", color=col, lw=lw, label=f"{r['dt_syn']:+.2f} ms")
            ax.fill_between(c["cues"], mean - sem, mean + sem, color=col, alpha=0.15, lw=0)
        w = next(iter(configs.values()))["windows"][k]
        title = f"{k:+g} oct: {w['n_neurons']} n, {w['cf_lo'] / 1000:.2f}–{w['cf_hi'] / 1000:.2f} kHz"
        if prof is not None:
            b = prof[(prof["config"] == "baseline") & np.isclose(prof["center_oct"], k)]
            if len(b):
                title += f"\nbaseline ILD50 {b['ild50'].iloc[0]:.1f} dB" + ("" if bool(b["ok"].iloc[0]) else " (flagged)")
        ax.set_title(title, fontsize=8)
        ax.axvline(REF_LEVEL, color="0.6", ls=":", lw=0.8)
        ax.set_xlabel("contra level [dB]", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("rate per neuron [Hz]", fontsize=8)
    axes.flat[0].legend(fontsize=6, title="Δt_syn", title_fontsize=6)
    fig.suptitle(f"Seed mean ± SEM per CF window (± {w['half_oct']:g} oct).  Black: baseline; blue: inhibition "
                 f"earlier, red: later.  Dotted: ILD 0.", fontsize=9)
    fig.tight_layout()
    return fig


def plot_dt_curves(df, configs, dts=DT_CURVES):
    """Rate-level curves of the analysed neuron(s) for a sample of dt_syn values. Left: seed mean ± SEM;
    right: fitted sigmoids with the half-point (ILD50 level) marked. Blue = inhibition earlier than
    baseline, red = later, black = baseline."""
    from analyze.report import extract_ild50_metrics
    pick, color = _pick_dt(df, dts)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for r in pick:
        c = configs[r["config"]]
        is_base = r["config"] == "baseline"
        col, lw = color(r)
        lab = f"{r['dt_syn']:+.2f} ms" + (" (baseline)" if is_base else "") + ("" if bool(r["ok"]) else " (not sigmoid)")
        mean = c["rates"].mean(axis=0)
        sem = c["rates"].std(axis=0, ddof=1) / np.sqrt(len(c["rates"]))
        axes[0].plot(c["cues"], mean, "o-", color=col, lw=lw, ms=3, label=lab)
        axes[0].fill_between(c["cues"], mean - sem, mean + sem, color=col, alpha=0.15, lw=0)
        if not bool(r["ok"]):  # ILD50 discarded: no fit drawn
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = extract_ild50_metrics(c["cues"], mean, normalize=False)
        x = np.linspace(c["cues"].min(), c["cues"].max(), 300)
        axes[1].plot(x, m["fit_curve_fn"](x), "-", color=col, lw=lw, label=lab)
        axes[1].plot(m["ild50"], m["fit_curve_fn"](m["ild50"]), "o", color=col, ms=6, mec="w", zorder=3)
    w = next(iter(configs.values()))["window"]
    axes[0].set_ylabel("LSO rate per neuron [Hz]")
    axes[0].set_title("seed mean ± SEM", fontsize=9)
    axes[1].set_title("sigmoid fits; dot = half-point (ILD50 = ipsi level − half-point)", fontsize=9)
    for ax in axes:
        ax.set_xlabel("contra level [dB]")
        ax.axvline(REF_LEVEL, color="0.6", ls=":", lw=0.8)
    axes[1].legend(fontsize=8, title="Δt_syn", title_fontsize=8)
    fig.suptitle(f"{window_label(w)};  {len(next(iter(configs.values()))['seeds'])} seeds.  "
                 f"Blue: inhibition earlier than baseline, red: later.  Dotted: ILD 0.", fontsize=9)
    fig.tight_layout()
    return fig


def plot_dt_profile(prof):
    """ILD50 vs dt_syn in every CF window (left), and ΔILD50 vs baseline as a CF offset x dt_syn map
    (right; flagged fits blank)."""
    prof = prof.sort_values(["center_oct", "dt_syn"])
    centers = sorted(prof["center_oct"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.15]})
    lim = max(abs(min(centers)), abs(max(centers))) or 1
    norm = plt.Normalize(-lim, lim)
    cmap = plt.get_cmap("coolwarm")
    for c in centers:
        g = prof[prof["center_oct"] == c]
        ok = g["ok"].astype(bool)
        w = g.iloc[0]
        lw, col = (2, "k") if c == 0 else (1, cmap(norm(c)))
        axes[0].plot(g["dt_syn"], g["ild50"].where(ok), "o-", ms=2.5, lw=lw, color=col,
                     label=f"{c:+g} oct ({w['n_neurons']} n, {w['cf_lo'] / 1000:.2f}–{w['cf_hi'] / 1000:.2f} kHz)")
    base = prof.loc[prof["config"] == "baseline", "dt_syn"].iloc[0]
    axes[0].axvline(base, color="C3", ls="--", lw=0.8)
    axes[0].axvline(0, color="0.6", lw=0.8)
    axes[0].set_xlabel("Δt_syn [ms]")
    axes[0].set_ylabel("ILD50 [dB]")
    axes[0].legend(fontsize=7, title="CF window centre", title_fontsize=7, ncol=2,
                   loc="upper center", bbox_to_anchor=(0.5, -0.15))
    piv = prof.assign(d=np.where(prof["ok"].astype(bool), prof["delta_ild50"], np.nan)).pivot_table(
        index="center_oct", columns="dt_syn", values="d", dropna=False)
    v = np.nanmax(np.abs(piv.values)) if np.isfinite(piv.values).any() else 1
    im = axes[1].pcolormesh(np.arange(piv.shape[1] + 1), np.arange(piv.shape[0] + 1), piv.values,
                            cmap="RdBu_r", vmin=-v, vmax=v)
    # columns are the dt_syn values present (not evenly spaced): label the ones closest to round values
    cols = piv.columns.values
    ticks = sorted({int(np.argmin(np.abs(cols - x))) for x in np.arange(np.ceil(cols.min() * 2) / 2, cols.max() + 1e-9, 0.5)})
    axes[1].set_xticks(np.array(ticks) + 0.5, [f"{cols[i]:g}" for i in ticks])
    axes[1].set_yticks(np.arange(piv.shape[0]) + 0.5, [f"{y:+g}" for y in piv.index])
    j = int(np.argmin(np.abs(piv.columns.values - base)))
    axes[1].axvline(j + 0.5, color="k", ls="--", lw=0.8)
    axes[1].set_xlabel("Δt_syn [ms]")
    axes[1].set_ylabel("CF window centre [oct from tone]")
    fig.colorbar(im, ax=axes[1], label="ΔILD50 vs baseline [dB]")
    axes[1].set_title("paired ΔILD50 (blank: non-sigmoid / failed fit, here or in the baseline)", fontsize=9)
    fig.text(0.5, 0.01, f"Δt < 0: inhibition leads.  Red/black dashed: baseline.  Windows ± {prof['half_oct'].iloc[0]:g} oct.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


# =============================================================================
# Main
# =============================================================================


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dirs", nargs="+", help="dt sweep dir, optionally dt_invariance / oat dirs")
    ap.add_argument("--out", help="output dir (default <first sweep_dir>/analysis)")
    ap.add_argument("--oct", type=float, default=HALF_OCT,
                    help="half-width of the CF window around the tone [octaves]; 0 = nearest neuron only")
    ap.add_argument("--no-profile", action="store_true", help="skip the CF profile (PROFILE_CENTERS windows)")
    ap.add_argument("--n-boot-profile", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers for the CF profile")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--window", type=float, default=50.0, help="ms; onset peaks are searched before this time")
    args = ap.parse_args()

    out = Path(args.out) if args.out else Path(args.sweep_dirs[0]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    centers = (0.0,) if args.no_profile else PROFILE_CENTERS
    configs = load_sweeps(args.sweep_dirs, "LSO", "L", args.oct, centers)
    configs = {k: c for k, c in configs.items() if is_delay_config(c["values"])}
    dirs = config_dirs(args.sweep_dirs)
    print(f"{len(configs)} delay configs (incl. baseline)")
    print(f"analysed window: {window_label(configs['baseline']['window'])}")

    # one row per config: ILD50 metrics with paired CIs vs baseline, and dt_syn
    df = summarize(configs, n_boot=args.n_boot)
    df["dt_syn"] = [dt_syn(configs[n]["values"]) for n in df["config"]]

    # invariance: identical spike counts within each dt_syn group
    groups = {}
    for n in sorted(configs, key=lambda n: (n != "baseline", n)):
        groups.setdefault(dt_syn(configs[n]["values"]), []).append(n)
    inv = check_invariance({k: v for k, v in groups.items() if len(v) > 1}, dirs, args.oct)
    inv.to_csv(out / "invariance.csv", index=False)
    if len(inv):
        print(f"\ninvariance vs the reference with the same dt_syn: analysed window identical in "
              f"{int(inv['identical_analysed'].sum())}/{len(inv)} configs, whole LSO+MNTB in "
              f"{int(inv['identical_all'].sum())}/{len(inv)}")
        print(inv.to_string(index=False))

    # timing: measured where recorded, otherwise predicted from the baseline by additivity
    timing = {}
    for n in configs:
        for d in dirs[n]:
            tm = load_timing(d, args.window)
            if tm is not None:
                timing[n] = tm
                break
    print(f"timing recordings for {len(timing)} configs")
    base_tm = timing.get("baseline")
    dt0 = dt_syn(configs["baseline"]["values"])
    meas, src, err, ref = [], [], [], []
    for _, row in df.iterrows():
        tm = timing.get(row["config"])
        pred = None if base_tm is None else base_tm["dt_eff"] + (row["dt_syn"] - dt0)
        if tm is not None:
            meas.append(at_level(tm["cues"], tm["dt_eff"], row["half"]))
            ref.append(at_level(tm["cues"], tm["dt_eff"], REF_LEVEL))
            src.append("measured")
            err.append(np.nanmax(np.abs(tm["dt_eff"] - pred)) if pred is not None and np.isfinite(tm["dt_eff"] - pred).any()
                       else np.nan)
        else:
            meas.append(np.nan if pred is None else at_level(base_tm["cues"], pred, row["half"]))
            ref.append(np.nan if pred is None else at_level(base_tm["cues"], pred, REF_LEVEL))
            src.append("none" if pred is None else "predicted")
            err.append(np.nan)
    df["dt_eff_at_half"], df["dt_eff_source"], df["additivity_err_ms"] = meas, src, err
    df["dt_eff_ild0"] = ref
    df = df.sort_values("dt_syn")
    df.to_csv(out / "dt_summary.csv", index=False)
    cols = ["config", "dt_syn", "ild50", "delta_ild50", "delta_lo", "delta_hi", "max_rate", "min_rate", "slope", "steepness",
            "half", "dt_eff_ild0", "dt_eff_at_half", "dt_eff_source", "additivity_err_ms", "plateau_err", "span_db", "ok", "flag"]
    print(df[cols].round(3).to_string(index=False))

    eff_offset = (at_level(base_tm["cues"], base_tm["dt_eff"], REF_LEVEL) - dt0) if base_tm is not None else None
    plot_ild50_vs_dt(df, eff_offset).savefig(out / "ild50_vs_dt.pdf")
    plot_dt_curves(df, configs).savefig(out / "dt_curves.pdf")
    if base_tm is not None:
        lat = pd.DataFrame({k: v for k, v in base_tm.items()})
        lat.to_csv(out / "latencies.csv", index=False)
        print("\nbaseline half-rise times [ms] per contra level:")
        print(lat.round(3).to_string(index=False))
        plot_latencies(base_tm).savefig(out / "latencies.pdf")
    if timing:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plot_dt_eff(df, timing, eff_offset).savefig(out / "dt_eff.pdf")
    if not args.no_profile:
        prof = summarize_profile(configs, n_boot=args.n_boot_profile, n_jobs=args.jobs)
        prof["dt_syn"] = [dt_syn(configs[n]["values"]) for n in prof["config"]]
        prof = prof.sort_values(["center_oct", "dt_syn"])
        prof.to_csv(out / "dt_profile.csv", index=False)
        piv = prof.assign(d=np.where(prof["ok"].astype(bool), prof["delta_ild50"], np.nan)).pivot_table(
            index="dt_syn", columns="center_oct", values="d", dropna=False)
        print("\nΔILD50 vs baseline [dB] per CF window (columns: centre [oct]; NaN = flagged fit):")
        print(piv.round(2).to_string())
        plot_dt_profile(prof).savefig(out / "dt_profile.pdf")
        plot_dt_curves_profile(df, configs, prof).savefig(out / "dt_curves_profile.pdf")
    print(f"results in {out.resolve()}")
