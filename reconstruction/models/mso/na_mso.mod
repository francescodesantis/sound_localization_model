: MSO principal-cell sodium channel (NaV), gerbil MSO kinetics of
: Scott, Mathews & Golding 2010, J Neurosci 30:2039-2050 (nucleated and
: cell-attached patches from MSO somata), as used by Brughera, Dunai & Hartmann
: 2013, JASA 133:2839 ("for sodium (Na), the equations for gerbil MSO neurons
: in Scott et al. (2010)") and Lehnert et al. 2014, J Neurosci 34:5370 ("the
: specific model for the sodium channel was taken from Scott et al. (2010)").
:
: PORTED, not re-derived: the gating functions below are copied verbatim from
: the Golding lab's published NEURON mechanism (Golding is the senior author
: of Scott 2010), github.com/golding-lab/golding_mso,
: golding_mso/mechanisms/scott_na.mod (SUFFIX scott_na). Brughera's own .mod is
: not public (no ModelDB entry, no supplementary code).
: CHECKED against the paper's Appendix (Scott 2010, J Neurosci 30:2039, p 2049,
: "INa"): g = gmax m^4 [(0.993 h) + 0.007]; m_inf = 1/{1+exp[(v+46)/-11]};
: h_inf = 1/{1+exp[(v+62.5)/7.77]}; tau_m = [0.141 - 0.0826/{1+exp[(-20.5-v)
: /10.8]}]/3; tau_h = [4.00 - 3.74/{1+exp[(-40.6-v)/5.05]}]/3, "temperature is
: 35 degC". scott_na.mod is identical to these equations; nothing differs.
: (h_inf V1/2 -62.5 is the model fit; the -77.4 mV of Fig. 2 is a Boltzmann
: fit to steady-state inactivation data.)
:
: Changes from scott_na.mod:
:  * SUFFIX na_mso (unique across reconstruction/models; the AVCN/MSO/MNTB
:    mechanism directories share one process and colliding SUFFIXes fail
:    silently, see NEURON_chain/runner.REQUIRED_MECHANISMS).
:  * Temperature. The tau_m and tau_h below are the Appendix expressions as
:    written (including their "/3"), i.e. the paper's 35 degC model values:
:      p 2049, Appendix: "gating variable time constants are in ms, and
:        temperature is 35 degC."
:      p 2041, Methods: "all simulations were performed at 35 degC, and when
:        necessary channel kinetics were adjusted using a temperature
:        coefficient (Q10) of 3."
:    So they are scaled from 35 degC with Q10 3: tadj = 3^((celsius - 35)/10),
:    ~1.246 at 37 degC. The patch recordings were made
:    at room temperature, 25 degC (p 2040); the Appendix tau are the 35 degC
:    model values. scott_na.mod has no temperature dependence.
:  * ena is READ from the ion (set per section in the hoc, 62.1 mV = the
:    reversal Scott 2010 measured, Brughera 2013 Table II) instead of a
:    PARAMETER default of 59 mV.
: The m^4 activation, the 0.7% non-inactivating fraction (Scott 2010: "a small
: persistent component (<2%)") and every voltage dependence are unchanged.

NEURON {
    SUFFIX na_mso
    USEION na READ ena WRITE ina
    RANGE gbar, g
    GLOBAL q10
}

UNITS {
    (S)  = (siemens)
    (mV) = (millivolt)
    (mA) = (milliamp)
}

PARAMETER {
    q10 = 3.0
    tref = 35 (degC)        : Scott 2010 Appendix temperature, p 2049
    gbar = 0.02 (S/cm2)     : soma, Lehnert et al. 2014 Table 2 (set per section in the hoc)
}

ASSIGNED {
    celsius (degC)
    tadj
    v   (mV)
    ena (mV)
    ina (mA/cm2)
    g   (S/cm2)
}

STATE { m h }

BREAKPOINT {
    SOLVE states METHOD cnexp
    g = gbar * m^4 * ((0.993 * h) + 0.007)
    ina = g * (v - ena)
}

INITIAL {
    tadj = q10^((celsius - tref) / 10)
    m = m_inf(v)
    h = h_inf(v)
}

DERIVATIVE states {
    m' = (m_inf(v) - m) * tadj / m_tau(v)
    h' = (h_inf(v) - h) * tadj / h_tau(v)
}

: scott_na.mod, verbatim
FUNCTION m_inf(Vm (mV)) {
    UNITSOFF
    m_inf = 1/(1+exp((Vm+46)/(-11)))
    UNITSON
}

FUNCTION h_inf(Vm (mV)) {
    UNITSOFF
    h_inf = 1/(1+exp((Vm+62.5)/(7.77)))
    UNITSON
}

: scott_na.mod and the Appendix, verbatim (35 degC values)
FUNCTION m_tau(Vm (mV)) (ms) {
    UNITSOFF
    m_tau = (0.141 + (-0.0826/(1+exp((-20.5 - Vm)/10.8))))/3
    UNITSON
}

FUNCTION h_tau(Vm (mV)) (ms) {
    UNITSOFF
    h_tau = (4 + (-3.74/(1+exp((-40.6 - Vm)/5.05))))/3
    UNITSON
}
