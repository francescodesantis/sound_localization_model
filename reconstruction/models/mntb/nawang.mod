TITLE nawang.mod  MNTB sodium current, Wang et al. 1998

COMMENT
Sodium current of the mouse MNTB principal-cell model of
  Wang LY, Gan L, Forsythe ID & Kaczmarek LK (1998) Contribution of the Kv3.1
  potassium channel to high-frequency firing in mouse auditory neurones.
  J Physiol 509:183-194.
Equations as ModelDB accession 3454 (nach.mod):
  I = gbar m^3 h (v - ena),  alpha = k exp(eta v),  beta = k exp(eta v).
kbm = 6.930852 /ms as in ModelDB 3454, which marks the paper's 0.0381 /ms as a
typo (personal communication from L. Kaczmarek).
Wang fitted the model at 20-22 degC and ModelDB applies no temperature scaling.
Here the rates scale with q10^((celsius - 21)/10), q10 = 3.0: not sourced for
this channel; chosen to match the Wang Kv1 of this cell (klt_mntb, q10 3.0).
The cell sets ena = 50 mV where this mechanism is inserted (Wang: 50 - V).
Unique SUFFIX: the AVCN, MSO and MNTB mechanism directories share one process.
ENDCOMMENT

NEURON {
	SUFFIX nawang
	USEION na READ ena WRITE ina
	RANGE gbar
	GLOBAL q10
}

UNITS {
	(mV) = (millivolt)
	(S) = (mho)
	(mA) = (milliamp)
}

PARAMETER {
	gbar = 0.05 (S/cm2)
	q10 = 3.0
	kam = 76.4 (/ms)
	eam = 0.037 (/mV)
	kbm = 6.930852 (/ms)
	ebm = -0.043 (/mV)
	kah = 0.00013 (/ms)
	eah = -0.1216 (/mV)
	kbh = 1.999 (/ms)
	ebh = 0.0384 (/mV)
}

ASSIGNED {
	v (mV)
	ena (mV)
	ina (mA/cm2)
	celsius (degC)
	minf
	mtau (ms)
	hinf
	htau (ms)
}

STATE { m h }

INITIAL {
	rates(v)
	m = minf
	h = hinf
}

BREAKPOINT {
	SOLVE states METHOD cnexp
	ina = gbar*m^3*h*(v - ena)
}

DERIVATIVE states {
	rates(v)
	m' = (minf - m)/mtau
	h' = (hinf - h)/htau
}

PROCEDURE rates(v (mV)) {
	LOCAL am, bm, ah, bh, qt
	qt = q10^((celsius - 21)/10)
	am = kam*exp(eam*v)*qt
	bm = kbm*exp(ebm*v)*qt
	ah = kah*exp(eah*v)*qt
	bh = kbh*exp(ebh*v)*qt
	minf = am/(am + bm)
	mtau = 1/(am + bm)
	hinf = ah/(ah + bh)
	htau = 1/(ah + bh)
}
