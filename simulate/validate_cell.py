"""
Single-cell validation of a NEST neuron model for one brainstem population, side by side with the
LIF (iaf_cond_beta) the network currently uses for that population. Step 1 of the point-HH network:
each HH cell must match its source paper (and the physiology) before it goes into the network
(models/hh_point/BrainstemModel.py, run through main_spike_cache.py with the *_hh protocols).

Protocols (current is injected through I_e, so any NEST model works; defined in cell_protocols.py,
shared with the reconstruction's NEURON cells, reconstruction/models/validate_cell_neuron.py):
  rest       resting potential after 300 ms without input
  passive    -20 pA step: input resistance (steady state) and membrane time constant (63 %)
  fI         100 ms steps from STEP_MIN to STEP_MAX pA: spike count -> f-I curve, rheobase,
             firing pattern (phasic = median spike count over suprathreshold steps <= 2, as MNTB/GBC
             type II; a burst near rheobase does not change it)
  AP         first spike at 1.5 x rheobase: peak, half-width, max dV/dt, AHP minimum
  rebound    -100 pA for 50 ms, then release: spikes within 20 ms after release
  following  synchronous volleys of the population's main input (convergence x weight from
             params.py) at FOLLOW_RATES Hz for 100 ms: fraction of volleys followed by a spike
             within 2 ms, latency and jitter

Usage (run from simulate/):
    python validate_cell.py --preset GBC [--set g_KLT=150 ...]     (models/hh_point/hh_populations.py)
    python validate_cell.py --model hh_mntb_macica_neuron --pop MNTBC [--set celsius=37 ...]
Outputs: results/cell_validation/<model>_<pop>[_<overrides>]/ (summary.json, cell.pdf); the LIF of
the same population is always simulated alongside (--no-lif to skip).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models.lif.params import Parameters
from models.shared_params import SharedParameters
from models.hh_point.build_module import load_module
from models.hh_point.hh_populations import PRESETS, SYN_WEIGHTS as HH_SYN_WEIGHTS
from models.hh_point.params import syn_params

import cell_protocols
from cell_protocols import FOLLOW_RATES

DT = 0.01  # ms, as the network (CONFIG.NEST_KERNEL_PARAMS)

# Main excitatory input per population: (weight path, convergence path)
MAIN_INPUT = {
    "SBC": ("ANFs2SBCs", "ANFs2SBCs"),
    "GBC": ("ANFs2GBCs", "ANFs2GBCs"),
    "MNTBC": ("GBCs2MNTBCs", "GBCs2MNTBCs"),
    "LNTBC": ("GBCs2LNTBCs", "GBCs2LNTBCs"),
    "LSO": ("SBCs2LSO", "SBCs2LSOs"),
    "MSO": ("SBCs2MSO", "SBCs2MSOs"),
}


def _g(group, pop, default=None):
    return getattr(group, pop, default)


def lif_params(P, pop):
    """iaf_cond_beta parameters of `pop`, as BrainstemModel builds them."""
    d = {"C_m": _g(P.MEMB_CAPS, pop), "g_L": _g(P.G_LEAK, pop), "E_L": _g(P.E_L, pop), "V_m": _g(P.E_L, pop),
         "V_reset": _g(P.V_RESET, pop), "V_th": _g(P.V_TH, pop), "t_ref": _g(P.T_REF, pop),
         "E_ex": _g(P.EXC_REV, pop), "E_in": _g(P.INH_REV, pop),
         "tau_rise_ex": _g(P.TAUS_EX_RISE, pop), "tau_decay_ex": _g(P.TAUS_EX_DECAY, pop),
         "tau_rise_in": _g(P.TAUS_IN_RISE, pop), "tau_decay_in": _g(P.TAUS_IN_DECAY, pop)}
    return {k: v for k, v in d.items() if v is not None}


hh_syn_params = syn_params  # models/hh_point/params.py, shared with the network


class NestSim:
    """cell_protocols simulator for one NEST model with fixed parameters."""
    dt = DT

    def __init__(self, nest, model, params):
        self.nest, self.model, self.params = nest, model, params

    def _make(self):
        nest = self.nest
        nest.ResetKernel()
        load_module(nest)
        nest.SetKernelStatus({"resolution": DT, "local_num_threads": 1})
        cell = nest.Create(self.model, params=self.params)
        mm = nest.Create("multimeter", params={"record_from": ["V_m"], "interval": DT})
        sr = nest.Create("spike_recorder")
        nest.Connect(mm, cell)
        nest.Connect(cell, sr)
        return cell, mm, sr

    def _read(self, mm, sr):
        ev = mm.get("events")
        return np.asarray(ev["times"]), np.asarray(ev["V_m"]), np.asarray(sr.get("events")["times"])

    def current(self, schedule):
        cell, mm, sr = self._make()
        for dur, i in schedule:
            cell.I_e = float(i)
            self.nest.Simulate(dur)
        return self._read(mm, sr)

    def volleys(self, times, weight, tstop):
        cell, mm, sr = self._make()
        sg = self.nest.Create("spike_generator", params={"spike_times": times})
        self.nest.Connect(sg, cell, syn_spec={"weight": float(weight), "delay": DT})
        self.nest.Simulate(tstop)
        return self._read(mm, sr)


def characterize(nest, model, params, w_main, conv, steps=None):
    return cell_protocols.characterize(NestSim(nest, model, params), w_main * conv, steps)


def plot(results, out_file, pop):
    names = list(results)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for name in names:
        _, tr = results[name]
        t, v = tr["passive"]
        axes[0, 0].plot(t, v, label=name)
        x, f = tr["fI"]
        axes[0, 1].plot(x, f, "o-", ms=3, label=name)
        if "AP" in tr:
            axes[0, 2].plot(*tr["AP"], label=name)
        t, v = tr["rebound"]
        axes[1, 0].plot(t, v, label=name)
        t, v = tr["follow400"]
        axes[1, 1].plot(t, v, lw=0.7, label=name)
        fol = results[name][0]["following"]
        axes[1, 2].plot(list(fol), [fol[r]["frac"] for r in fol], "o-", label=name)
    axes[0, 0].set(xlim=(-10, 140), title="-20 pA step", xlabel="ms", ylabel="V_m [mV]")
    axes[0, 1].set(title="f-I (100 ms steps)", xlabel="I [pA]", ylabel="rate [sp/s]")
    axes[0, 2].set(title="first AP at 1.5 x rheobase", xlabel="ms from spike")
    axes[1, 0].set(xlim=(-10, 90), title="rebound: -100 pA, 50 ms", xlabel="ms")
    axes[1, 1].set(xlim=(0, 30), title="main input, 400 Hz volleys", xlabel="ms")
    axes[1, 2].set(ylim=(0, 1.05), title="following (spike within 2 ms)", xlabel="input rate [Hz]")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(pop)
    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)


def parse_set(items):
    out = {}
    for it in items or []:
        k, v = it.split("=")
        out[k] = float(v)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=list(PRESETS), help="population preset (sets --model and --pop)")
    ap.add_argument("--model")
    ap.add_argument("--pop", choices=list(MAIN_INPUT))
    ap.add_argument("--set", nargs="*", help="model parameter overrides, e.g. celsius=37 g_K_LT=40")
    ap.add_argument("--no-lif", action="store_true")
    a = ap.parse_args()
    preset = PRESETS[a.preset] if a.preset else {}
    if a.preset:
        a.model, a.pop = preset["model"], a.pop or a.preset
    if not (a.model and a.pop):
        ap.error("give --preset, or --model and --pop")

    import nest
    nest.set_verbosity("M_ERROR")
    load_module(nest)
    P = Parameters()           # LIF network (its cells and weights)
    S = SharedParameters()     # wiring and synaptic kinetics, shared by all networks
    w_path, c_path = MAIN_INPUT[a.pop]
    conv = getattr(S.POP_CONV, c_path)
    w_main = getattr(P.SYN_WEIGHTS, w_path)    # LIF weight
    w_hh = HH_SYN_WEIGHTS[w_path]              # point-HH weight (hh_populations.SYN_WEIGHTS)
    overrides = parse_set(a.set)

    runs = {}
    hh = {**hh_syn_params(S, a.pop), **preset.get("params", {}), **overrides}
    steps = preset.get("steps")
    runs[a.model] = characterize(nest, a.model, hh, w_hh, conv, steps)
    if not a.no_lif:
        lif = characterize(nest, "iaf_cond_beta", lif_params(P, a.pop), w_main, conv, steps)
        lif[0].update({k: "n/a" for k in cell_protocols.LIF_NA})  # no spike shape, no active currents
        runs[f"LIF (iaf_cond_beta, params.py)"] = lif

    tag = "_".join(f"{k}={v:g}" for k, v in sorted(overrides.items()))
    name = f"preset_{a.preset}" if a.preset else a.model
    out = Path("../results/cell_validation") / ("_".join(x for x in (name, a.pop, tag) if x))
    out.mkdir(parents=True, exist_ok=True)
    summary = {name: r[0] for name, r in runs.items()}
    summary["_input"] = dict(weight_nS_hh=w_hh, weight_nS_lif=w_main, convergence=conv, path=w_path)
    if a.preset:
        summary["_preset"] = {k: v for k, v in preset.items()}
        summary["_params"] = hh
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    plot(runs, out / "cell.pdf", a.pop)

    keys = ["rest_mV", "Rin_MOhm", "tau_m_ms", "spont_spikes", "rheobase_pA", "pattern", "max_spikes_100ms",
            "AP_peak_mV", "AP_halfwidth_ms", "AP_max_dVdt_V_s", "AHP_min_mV", "rebound_spikes"]
    print(f"{'':22s}" + "".join(f"{n[:28]:>30s}" for n in runs))
    for k in keys:
        row = []
        for n in runs:
            v = runs[n][0].get(k, "-")
            row.append(f"{v:>30.3f}" if isinstance(v, float) else f"{str(v):>30s}")
        print(f"{k:22s}" + "".join(row))
    for rate in FOLLOW_RATES:
        print(f"follow {rate:4d} Hz       " + "".join(
            f"{'%.2f (lat %.2f, jit %.2f)' % tuple(runs[n][0]['following'][rate][x] for x in ('frac', 'latency_ms', 'jitter_ms')):>30s}"
            for n in runs))
    print(f"\ninput: {conv} x ({w_hh} nS HH, {w_main} nS LIF) ({w_path}); outputs: {out}")
    if a.preset:
        print("\ntargets (value, sd, source)  ->  model")
        for k, (val, sd, src) in preset["targets"].items():
            got = runs[a.model][0].get(k, "-")
            got = f"{got:.3g}" if isinstance(got, float) else got
            print(f"  {k:16s} {val!s:>10} {'' if sd is None else '± %s' % sd:>8}  {src}  ->  {got}")
