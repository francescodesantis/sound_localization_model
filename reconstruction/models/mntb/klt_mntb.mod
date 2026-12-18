: MNTB low-threshold K (Kv1), Wang et al. 1998 J Physiol 509:183 (ILT, fitted
: to mouse MNTB, 20-22 degC; ModelDB 3454 lt.mod): g = gbar*l*r.
: Rates carry Q10 = 3.0 from 21 degC (midpoint of Wang's 20-22); gbar unscaled.

NEURON {
    SUFFIX klt_mntb
    USEION k READ ek WRITE ik
    RANGE gbar
    GLOBAL q10, tref
}

UNITS { (mV) = (millivolt) (S) = (mho) (mA) = (milliamp) }

PARAMETER {
    gbar = 0.002 (S/cm2)
    q10 = 3.0
    tref = 21 (degC)
    kal = 1.2 (/ms)    eal = 0.03512 (/mV)
    kbl = 0.2248 (/ms) ebl = -0.0319 (/mV)
    kar = 0.0438 (/ms) ear = -0.0053 (/mV)
    kbr = 0.0562 (/ms) ebr = -0.0047 (/mV)
}

ASSIGNED { v (mV) ek (mV) ik (mA/cm2) celsius (degC) tadj linf rinf ltau (ms) rtau (ms) }

STATE { l r }

BREAKPOINT {
    SOLVE states METHOD cnexp
    ik = gbar * l * r * (v - ek)
}

INITIAL {
    rates(v)
    l = linf
    r = rinf
}

DERIVATIVE states {
    rates(v)
    l' = (linf - l) / ltau
    r' = (rinf - r) / rtau
}

PROCEDURE rates(v (mV)) { LOCAL al, bl, ar, br
    tadj = q10^((celsius - tref) / 10)
    al = kal * exp(eal * v)
    bl = kbl * exp(ebl * v)
    ar = kar * exp(ear * v)
    br = kbr * exp(ebr * v)
    linf = al / (al + bl)
    ltau = 1 / ((al + bl) * tadj)
    rinf = ar / (ar + br)
    rtau = 1 / ((ar + br) * tadj)
}
