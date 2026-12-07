"""
Checkable monaural tuning targets. Sources with verbatim quotes: the MONAURAL_TARGETS slides
(one table per population: metric, value, species and setup, reference). Used by
monaural_metrics.check_targets.

Each target: (population, metric, lo, hi, note). Metrics, as computed by monaural_metrics:
  spont             spontaneous rate [sp/s], mean over tone frequencies
  rate_sust_max     sustained rate at CF at the highest level [sp/s] (CF_RATE_FREQ)
  dynamic_range_db  10-90 % of the rate-level curve at CF_RATE_FREQ (narrower than the
                    threshold-to-saturation range most papers report)
  vs_low            vector strength at VS_FREQ (sustained part, REF_LEVEL)
  cv                ISI CV of the sustained response at CV_FREQ, REF_LEVEL
  cv_dt             dead-time corrected CV' = SD / (mean - 0.5 ms) (Rothman et al. 1993)
  psth_class        class of the latency-aligned PSTH at CLASS_FREQ, REF_LEVEL (Ashida et al. 2019
                    criteria P1-P4): lo = accepted classes, hi = tolerated classes (status warn)
  fsl, fsl_sd       first-spike latency [ms] and its jitter (SD across seeds) at FSL_FREQ, REF_LEVEL
  fsl_sd_minus_X    jitter minus that of population X [ms]
  click_delay_re_X  click onset latency minus that of population X [ms] (CLICK_LEVEL)
  abr_I_III         SBC or GBC click onset minus ANF onset, vs the human I-III interpeak interval:
                    only a proxy, the real check is the reconstructed ABR
"""

REF_LEVEL = 60
CF_RATE_FREQ = 4000
VS_FREQ = 500
CV_FREQ = 4000
CLASS_FREQ = 4000
FSL_FREQ = 4000
CLICK_LEVEL = 100  # dB peSPL, ~70 dB nHL: closest to the 80 dB nHL ABR norms

INF = float("inf")

TARGETS = [
    # ANF high-SR: reference stage (the cochlea is not tuned, but it must be in range)
    ("parrot_ANF", "spont", 18, 120, "HSR > 18 sp/s, mode ~40-110 (cat, Liberman 1978)"),
    ("parrot_ANF", "rate_sust_max", 130, 240, "cat 160-240 whole burst (Liberman 1978); gerbil steady 143 (Kopp-Scheinpflug 2002)"),
    ("parrot_ANF", "dynamic_range_db", 15, 35, "gerbil 35 +- 10 dB, threshold-to-max (Kopp-Scheinpflug 2002)"),
    ("parrot_ANF", "vs_low", 0.70, 0.88, "cat Rmax range ~0.72-0.87 below 1 kHz (Johnson 1980 via Yin et al. 2019 Fig 11E)"),
    ("parrot_ANF", "cv", 0.5, 0.8, "SD 50-80 % of mean ISI (cat, Rothman et al. 1993)"),
    ("parrot_ANF", "psth_class", ("Pri",), None, "AN fibres are the primary-like reference (Kiang 1965)"),
    # SBC
    ("SBC", "spont", 30, 70, "gerbil 60 +- 44, 56 +- 23, 43 +- 18 (Kopp-Scheinpflug 2002; Kuenzel 2011; Keine 2017)"),
    ("SBC", "rate_sust_max", 60, 170, "gerbil steady 62, 119 +- 68 at +50 dB (Kopp-Scheinpflug 2002); 97 +- 34 (Keine 2017)"),
    ("SBC", "dynamic_range_db", 20, 40, "gerbil 46 +- 14 dB threshold-to-max (Kopp-Scheinpflug 2002)"),
    ("SBC", "vs_low", 0.86, 0.97, "cat SBC/PHL ~0.86-0.97 at 0.2-0.7 kHz (Joris 1994a via Yin et al. 2019 Fig 11E)"),
    ("SBC", "cv", 0.5, 0.8, "as regular as the AN input (Rothman et al. 1993)"),
    ("SBC", "psth_class", ("Pri",), ("Pri-N",), "all 39 SBCs primary-like (gerbil, Kuenzel 2011)"),
    ("SBC", "click_delay_re_parrot_ANF", 1.85, 2.4, "ANF->CN delay 1.85 ms (conduction, as the reconstruction) + "
     "integration; pre- to postsynaptic 0.83 +- 0.04 ms (gerbil, Kopp-Scheinpflug 2002)"),
    # GBC
    ("GBC", "spont", 0, 30, "mostly 0-30 (Ashida et al. 2019); cat mean 12 (Smith et al. 1998)"),
    ("GBC", "rate_sust_max", 150, 350, "cat PLn ~300 sp/s (Rhode 2008); > 150 (Ashida et al. 2019)"),
    ("GBC", "dynamic_range_db", 20, 40, "unverified (Typlt 2012 not read)"),
    ("GBC", "vs_low", 0.88, 0.98, "cat GBC ~0.90-0.95 at 0.3-0.6 kHz (Joris 1994a via Yin et al. 2019 Fig 11E)"),
    ("GBC", "cv_dt", 0.65, 0.95, "CV' 0.65-0.95 at high CF (cat, Rothman et al. 1993; Ashida et al. 2019)"),
    ("GBC", "psth_class", ("Pri-N", "Onset-L"), ("Pri",), "cat 14 PLn, 13 PL, 5 OnL of 32 (Rhode 2008)"),
    ("GBC", "fsl_sd", 0.2, 0.4, "cat GBC jitter 0.34 ms (Smith et al. 1998)"),
    ("GBC", "fsl_sd_minus_parrot_ANF", -INF, 0.0, "GBC jitter below its AN input (Wang 2026)"),
    ("GBC", "click_delay_re_parrot_ANF", 1.85, 2.4, "as SBC"),
    # MNTB
    ("MNTBC", "spont", 0, 100, "can exceed 100 Hz in vivo (Kandler et al. 2020); cat mean 27 (Smith et al. 1998)"),
    ("MNTBC", "rate_sust_max", 80, 350, "max rate as GBC (gerbil, Kopp-Scheinpflug 2011)"),
    ("MNTBC", "vs_low", 0.75, 0.95, "cat single cell 0.89 (Smith et al. 1998)"),
    ("MNTBC", "psth_class", ("Pri-N", "Pri"), ("Onset-L",), "often Pri-N (cat, Smith et al. 1998); no onset-only units reported"),
    ("MNTBC", "fsl", 3.0, 5.0, "onset latency 3-5 ms (Kandler et al. 2020)"),
    ("MNTBC", "fsl_sd_minus_GBC", 0.0, INF, "jitter >= GBC (cat 0.76 vs 0.34 ms, Smith et al. 1998)"),
    ("MNTBC", "click_delay_re_GBC", 0.4, 0.8, "synaptic delay ~0.4-0.5 ms (Kopp-Scheinpflug 2011; Kandler et al. 2020)"),
    # LNTB: unverified (Franken et al. 2016 not in Zotero when written)
    ("LNTBC", "vs_low", 0.75, 0.95, "pvLNTB examples 0.91 @300 Hz, 0.78 @400 Hz (Franken 2016, unverified)"),
    ("LNTBC", "cv", 0.5, 1.0, "pvLNTB CV > 0.5 (Franken 2016, unverified)"),
    ("LNTBC", "psth_class", ("Pri-N", "dip"), None, "pvLNTB Pri-N, notch ~2.5 ms (Franken 2016, unverified)"),
    # ABR proxy (human, 80 dB nHL: I-III 2.20 +- 0.19 ms R, 2.25 +- 0.26 L, n = 244, Sanfins et al. 2026
    # Table 4; 2.15-2.29 ms, Sanfins et al. 2022 Table 2). Wave I is the distal, II the proximal nerve,
    # III the cochlear nucleus (Kerneis et al. 2023), so I-III is mostly ANF conduction: the ANF->CN
    # delay (1.85 ms, as in the reconstruction) + CN integration. MNTB generates wave IV, so it is
    # checked only relative to the GBC (click_delay_re_GBC).
    ("SBC", "abr_I_III", 1.8, 2.6, "proxy: SBC onset - ANF onset vs I-III interval"),
    ("GBC", "abr_I_III", 1.8, 2.6, "proxy: GBC onset - ANF onset vs I-III interval"),
]
