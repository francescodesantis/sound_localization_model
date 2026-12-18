: MNTB high-threshold K (Kv3.1), Wang et al. 1998 J Physiol 509:183 (IHT,
: 20-22 degC; ModelDB 3454 ht.mod): g = gbar*n^3*(1 - gamma + gamma*p).
: Rates carry Q10 = 2.0 (effective; unsourced, kept from the previous model)
: from 21 degC; gbar unscaled.

NEURON {
    SUFFIX kht_mntb
    USEION k READ ek WRITE ik
    RANGE gbar
    GLOBAL q10, tref
}

UNITS { (mV) = (millivolt) (S) = (mho) (mA) = (milliamp) }

PARAMETER {
    gbar = 0.015 (S/cm2)
    gamma = 0.1
    q10 = 2.0
    tref = 21 (degC)
    kan = 0.2719 (/ms)  ean = 0.04 (/mV)
    kbn = 0.1974 (/ms)  ebn = 0 (/mV)
    kap = 0.00713 (/ms) eap = -0.1942 (/mV)
    kbp = 0.0935 (/ms)  ebp = 0.0058 (/mV)
}

ASSIGNED { v (mV) ek (mV) ik (mA/cm2) celsius (degC) tadj ninf pinf ntau (ms) ptau (ms) }

STATE { n p }

BREAKPOINT {
    SOLVE states METHOD cnexp
    ik = gbar * n^3 * (1 - gamma + gamma * p) * (v - ek)
}

INITIAL {
    rates(v)
    n = ninf
    p = pinf
}

DERIVATIVE states {
    rates(v)
    n' = (ninf - n) / ntau
    p' = (pinf - p) / ptau
}

PROCEDURE rates(v (mV)) { LOCAL an, bn, ap, bp
    tadj = q10^((celsius - tref) / 10)
    an = kan * exp(ean * v)
    bn = kbn * exp(ebn * v)
    ap = kap * exp(eap * v)
    bp = kbp * exp(ebp * v)
    ninf = an / (an + bn)
    ntau = 1 / ((an + bn) * tadj)
    pinf = ap / (ap + bp)
    ptau = 1 / ((ap + bp) * tadj)
}
