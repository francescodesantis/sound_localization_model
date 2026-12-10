"""
Beta-conductance time constants from measured synaptic currents (used for the TAUS_* values in
shared_params.py).

The conductance is g(t) ~ exp(-t/tau_decay) - exp(-t/tau_rise), peak-normalised (NEST
iaf_cond_beta, NEURON Exp2Syn, the NESTML point-HH synapses). A recorded current gives a 10-90 %
rise time R and a decay time constant D (single exponential fitted to the falling phase). fit()
finds (tau_rise, tau_decay) whose conductance has the same R and D, the decay being measured on
the model as on a recording: log-linear fit between 80 % and 20 % of the peak.

A beta conductance cannot have R/D above 0.368, the alpha limit (tau_rise = tau_decay, where
R = 0.570 tau and D = 1.548 tau). Somatic recordings of fast synapses often exceed it. alpha()
then matches D exactly and returns tau_rise = tau_decay = D / 1.548.

    python models/syn_kinetics_fit.py        (from simulate/; prints the values in shared_params)
"""
import numpy as np
from scipy.optimize import least_squares


def shape(tau_rise, tau_decay):
    t = np.linspace(0, 15 * tau_decay, 60001)
    if abs(tau_rise - tau_decay) < 1e-9:
        g = t * np.exp(-t / tau_decay)
    else:
        g = np.exp(-t / tau_decay) - np.exp(-t / tau_rise)
    return t, g / g.max()


def metrics(tau_rise, tau_decay):
    """(10-90 % rise time, falling-phase decay time constant) of the conductance."""
    t, g = shape(tau_rise, tau_decay)
    k = g.argmax()
    rise = np.interp(0.9, g[:k], t[:k]) - np.interp(0.1, g[:k], t[:k])
    m = (np.arange(len(g)) > k) & (g < 0.8) & (g > 0.2)
    decay = -1 / np.polyfit(t[m], np.log(g[m]), 1)[0]
    return rise, decay


ALPHA_RISE, ALPHA_DECAY = metrics(1.0, 1.0)  # 0.570, 1.548
MAX_RATIO = ALPHA_RISE / ALPHA_DECAY  # 0.368


def alpha(decay):
    """tau_rise = tau_decay matching the measured decay."""
    tau = decay / ALPHA_DECAY
    return tau, tau


def fit(rise, decay):
    """(tau_rise, tau_decay) matching both, or the alpha limit if rise/decay > MAX_RATIO."""
    if rise / decay >= MAX_RATIO:
        return alpha(decay)
    par = lambda x: (np.exp(x[0]), np.exp(x[0]) + np.exp(x[1]))  # keeps tau_rise < tau_decay
    res = lambda x: np.array(metrics(*par(x))) / np.array([rise, decay]) - 1
    best = min((least_squares(res, np.log([r0 * rise, d0 * decay]))
                for r0 in (0.1, 0.3, 1.0) for d0 in (0.05, 0.5, 1.0)), key=lambda s: s.cost)
    return par(best.x)


# (measured 10-90 % rise, measured decay) in ms; sources in shared_params.py
MEASURED = {
    "EX SBC/GBC": (0.14, 0.34),
    "EX MNTBC": (None, 0.17),  # rise of mature calyx EPSCs at 35 degC not reported in numbers
    "EX MSO": (0.25, 0.271),
    "EX LSO": (0.54, 0.77),
    "IN MSO": (0.53, 1.76),
    "IN LSO": (0.48, 0.87),
    "IN SBC": (0.46, 23.7),
    "IN GBC": (0.46, 11.12),
}

if __name__ == "__main__":
    for name, (r, d) in MEASURED.items():
        tr, td = alpha(d) if r is None else fit(r, d)
        mr, md = metrics(tr, td)
        lim = " (alpha limit)" if r is None or r / d >= MAX_RATIO else ""
        print(f"{name:10s} tau_rise {tr:.3f}  tau_decay {td:.3f}{lim}   "
              f"model rise {mr:.3f} (measured {r}), decay {md:.3f} (measured {d})")
