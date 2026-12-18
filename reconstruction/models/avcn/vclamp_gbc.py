"""Simulated somatic voltage clamp of the reconstruction GBC, as in Spirou et al. 2023.

Spirou et al. 2023 (eLife 12:e83393, "Conductance Scaling", pp. 32-33) set the channel densities
of their compartmental bushy cells so that a simulated somatic voltage clamp of the whole cell
(soma + dendrites) measures the gKLT recorded in mouse bushy cells, 80 nS (Cao et al. 2007), and
then scaled the other channels by the same factor. This script measures, on the cell the
reconstruction uses (VCN_c09 + gbc_biophysics.decorate_gbc), what such a clamp reads:

  capacitance  step -80 -> -90 mV, fastest charging time constant / series resistance
  gKLT         KLT + leak only (Na, KHT, Ih set to 0), steps from -80 mV to -80..+20 mV, 100 ms;
               steady-state KLT current (leak-only run subtracted), membrane voltage corrected
               for the drop across the series resistance, chord conductance I/(Vm - EK) fitted
               with a Boltzmann: gKLT = its maximum
  scaling      rescales KLT everywhere (dendrite/soma ratios kept) until the clamp reads the
               target, as Spirou did; reports the factor and the conductances it implies

It only measures: decorate_gbc and its densities are not changed.

    python reconstruction/models/avcn/vclamp_gbc.py [--celsius 33 37] [--target 80] [--rs 1.0]
        [--morph dryad|extended|sbc]     (from the repository root; sbc: SBC_S113, Type II-I)
"""
import argparse
import os
import sys

import numpy as np
from scipy.optimize import curve_fit

_HERE = os.path.dirname(os.path.abspath(__file__))
_RECON = os.path.dirname(os.path.dirname(_HERE))
sys.path[:0] = [_RECON, _HERE]

from neuron import h  # noqa: E402

h.load_file("stdrun.hoc")
from recon_core.utils.mpi_utils import load_mechanisms  # noqa: E402

if not hasattr(h, "kltbc"):
    load_mechanisms(_HERE)
import gbc_biophysics as gb  # noqa: E402

MORPH = {
    "dryad": os.path.join(_HERE, "morphology", "dryad", "VCN_c09_Full_MeshInflate.hoc"),
    "extended": os.path.join(_HERE, "morphology", "extended", "VCN_c09_extended_axon.hoc"),
    "sbc": os.path.join(_HERE, "morphology", "neuromorpho", "SBC_S113.hoc"),
}
CELL_TYPE = {"dryad": "II", "extended": "II", "sbc": "II-I"}
OTHER = ("nacncoop", "khtbc", "ihvcn")
V_HOLD = -80.0
V_STEPS = np.arange(-80.0, 20.1, 10.0)
STEP_MS = 100.0
SETTLE_MS = 300.0
SS_WIN_MS = 10.0  # steady state: last 10 ms of the step


def build(morph):
    for s in list(h.allsec()):
        h.delete_section(sec=s)
    h.load_file(1, MORPH[morph])
    gb.decorate_gbc(set_nseg=True, cell_type=CELL_TYPE[morph])
    soma = [s for s in h.allsec() if gb._classify_sections().get(s.name(), "soma") == "soma"][0]
    return soma


def segs_with(mech):
    return [seg for sec in h.allsec() for seg in sec if hasattr(seg, mech)]


def set_gbar(mech, values):
    for seg, g in zip(segs_with(mech), values):
        getattr(seg, mech).gbar = g


def get_gbar(mech):
    return np.array([getattr(seg, mech).gbar for seg in segs_with(mech)])


def area_sum(mech):
    """Plain sum of gbar x area over the cell, nS (no temperature factor)."""
    return sum(getattr(seg, mech).gbar * seg.area() * 10.0 for seg in segs_with(mech))


def clamp(soma, vcmd, rs, dt=0.025):
    """Steady-state clamp current (nA) at the end of a step from V_HOLD to vcmd."""
    vc = h.SEClamp(soma(0.5))
    vc.rs = rs
    vc.dur1, vc.amp1 = SETTLE_MS, V_HOLD
    vc.dur2, vc.amp2 = STEP_MS, vcmd
    vc.dur3, vc.amp3 = 1.0, V_HOLD
    i = h.Vector().record(vc._ref_i)
    t = h.Vector().record(h._ref_t)
    h.dt = dt
    h.finitialize(V_HOLD)
    h.continuerun(SETTLE_MS + STEP_MS)
    t, i = np.array(t), np.array(i)
    m = (t > SETTLE_MS + STEP_MS - SS_WIN_MS) & (t <= SETTLE_MS + STEP_MS)
    return float(i[m].mean())


def capacitance(soma, rs):
    """Input capacitance seen by the electrode: fastest charging tau / Rs (pF)."""
    vc = h.SEClamp(soma(0.5))
    vc.rs = rs
    vc.dur1, vc.amp1 = 20.0, V_HOLD
    vc.dur2, vc.amp2 = 5.0, V_HOLD - 10.0
    i = h.Vector().record(vc._ref_i)
    t = h.Vector().record(h._ref_t)
    h.dt = 0.001
    h.finitialize(V_HOLD)
    h.continuerun(25.0)
    t, i = np.array(t) - 20.0, np.array(i)
    m = (t > 0.002) & (t < 0.1)
    i_ss = i[(t > 4.0) & (t < 5.0)].mean()
    y = np.abs(i[m] - i_ss)
    k = y > 0.05 * y.max()
    tau = -1.0 / np.polyfit(t[m][k][:20], np.log(y[k][:20]), 1)[0]  # ms, fastest component
    return tau / rs * 1e3, tau * 1e3  # pF (ms / MOhm = nF), us


def boltz(v, gmax, vh, k):
    return gmax / (1.0 + np.exp(-(v - vh) / k))


def measure_gklt(soma, rs):
    ek = soma(0.5).ek
    klt0 = get_gbar("kltbc")
    i_tot = np.array([clamp(soma, v, rs) for v in V_STEPS])
    set_gbar("kltbc", 0 * klt0)
    i_leak = np.array([clamp(soma, v, rs) for v in V_STEPS])
    set_gbar("kltbc", klt0)
    vm = V_STEPS - i_tot * rs  # mV: nA x MOhm
    g = (i_tot - i_leak) / (vm - ek) * 1e3  # nS
    p, _ = curve_fit(boltz, vm, g, p0=[g.max(), -50.0, 6.0], maxfev=20000)
    return p, vm, g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--celsius", type=float, nargs="+", default=[33.0, 37.0])
    ap.add_argument("--target", type=float, default=80.0, help="gKLT to reach, nS (Cao et al. 2007)")
    ap.add_argument("--rs", type=float, default=1.0, help="uncompensated series resistance, MOhm")
    ap.add_argument("--morph", choices=list(MORPH), default="dryad")
    a = ap.parse_args()

    soma = build(a.morph)
    ref = {m: area_sum(m) for m in ("nacncoop", "kltbc", "khtbc", "ihvcn", "leak")}
    others0 = {m: get_gbar(m) for m in OTHER}
    print(f"morphology {a.morph}; plain sum of gbar x area (nS, no temperature factor): "
          + ", ".join(f"{m} {v:.0f}" for m, v in ref.items()))

    for T in a.celsius:
        h.celsius = T
        set_gbar("kltbc", get_gbar("kltbc"))  # densities untouched until the scaling loop
        for m in OTHER:
            set_gbar(m, 0 * others0[m])
        cm, tau = capacitance(soma, a.rs)
        qg = 2.0 ** ((T - 22.0) / 10.0)  # klt.mod q10g = 2 applied to gbar
        klt_start = get_gbar("kltbc")
        p, vm, g = measure_gklt(soma, a.rs)
        print(f"\n== {T:g} degC  (klt.mod scales gbar by q10g^((T-22)/10) = {qg:.2f})")
        print(f"capacitance seen by the electrode: {cm:.1f} pF (fastest tau {tau:.1f} us, Rs {a.rs} MOhm)")
        print(f"as decorated: clamp gKLT = {p[0]:.1f} nS (V1/2 {p[1]:.1f} mV, k {p[2]:.1f});"
              f"  plain sum x qg = {ref['kltbc'] * qg:.1f} nS")
        print("  Vm (mV): " + " ".join(f"{v:6.1f}" for v in vm))
        print("  g (nS):  " + " ".join(f"{x:6.1f}" for x in g))
        factor = 1.0
        for it in range(8):
            if abs(p[0] - a.target) / a.target < 0.01:
                break
            r = a.target / p[0]
            factor *= r
            set_gbar("kltbc", get_gbar("kltbc") * r)
            p, _, _ = measure_gklt(soma, a.rs)
            print(f"  iteration {it + 1}: factor {factor:.4f} -> clamp gKLT {p[0]:.1f} nS")
        print(f"scaling factor for {a.target:g} nS at {T:g} degC: {factor:.4f}")
        print("implied channel totals with this factor (plain sum x factor, nS; Spirou applies the same "
              "factor to every channel): " + ", ".join(f"{m} {ref[m] * factor:.0f}" for m in
                                                       ("nacncoop", "kltbc", "khtbc", "ihvcn")))
        set_gbar("kltbc", klt_start)
        for m in OTHER:
            set_gbar(m, others0[m])


if __name__ == "__main__":
    main()
