"""
Checkable monaural tuning targets (ranges are starting points; sources and confidence in
docs/MONAURAL_TARGETS.txt). Used by monaural_metrics.check_targets.

Each target: (population, metric, lo, hi, note). Metrics, as computed by monaural_metrics:
  spont             spontaneous rate [sp/s], mean over tone frequencies
  rate_sust_max     sustained rate at CF at the highest level [sp/s] (CF_RATE_FREQ)
  dynamic_range_db  10-90 % of the rate-level curve at CF_RATE_FREQ
  vs_low            vector strength at VS_FREQ (sustained part, REF_LEVEL)
  cv                ISI CV of the sustained response at CV_FREQ, REF_LEVEL
  psth_class        expected class at CLASS_FREQ, REF_LEVEL (lo = accepted classes, hi unused)
  click_delay_re_X  click onset latency minus that of population X [ms] (CLICK_LEVEL)
  abr_I_III         SBC or MNTB click onset minus ANF onset, vs the human I-III interpeak interval:
                    only a proxy, the real check is the reconstructed ABR
"""
REF_LEVEL = 60
CF_RATE_FREQ = 4000
VS_FREQ = 500
CV_FREQ = 4000
CLASS_FREQ = 4000
CLICK_LEVEL = 100  # dB peSPL, ~70 dB nHL: closest to the 80 dB nHL ABR norms

TARGETS = [
    # ANF high-SR: reference stage (the cochlea is not tuned, but it must be in range)
    ("parrot_ANF", "spont", 20, 100, "HSR > 18 sp/s; gerbil 96 +- 52"),
    ("parrot_ANF", "rate_sust_max", 140, 250, "gerbil 143 at 80-90 dB; cat ~150-250 (check)"),
    ("parrot_ANF", "dynamic_range_db", 20, 35, "cat 20-30 dB; gerbil 35 +- 10"),
    ("parrot_ANF", "vs_low", 0.75, 0.9, "VS < 0.9 in cat ANF (Joris 1994a)"),
    ("parrot_ANF", "cv", 0.55, 0.8, "cat ~0.68"),
    # SBC
    ("SBC", "spont", 30, 70, "cat mean 59; gerbil 60 +- 44"),
    ("SBC", "rate_sust_max", 60, 170, "gerbil 119 +- 68 at +50 dB; PL max 163 (Typlt 2012)"),
    ("SBC", "dynamic_range_db", 20, 40, "gerbil PL ~30 dB"),
    ("SBC", "vs_low", 0.85, 0.99, "high-sync >= 0.9, enhanced over ANF"),
    ("SBC", "cv", 0.4, 0.75, "cat high-sync 0.45"),
    ("SBC", "psth_class", ("Pri",), None, "primary-like"),
    ("SBC", "click_delay_re_parrot_ANF", 0.5, 1.0, "endbulb ~0.5 ms + integration (check)"),
    # GBC
    ("GBC", "spont", 0, 30, "mostly 0-30; high-sync mean 16"),
    ("GBC", "rate_sust_max", 150, 250, "Pri-N 150-250; Typlt max 183"),
    ("GBC", "dynamic_range_db", 20, 40, "gerbil Pri-N ~30 dB"),
    ("GBC", "vs_low", 0.9, 0.99, "Joris 1994b: up to >= 0.95 at 500 Hz"),
    ("GBC", "cv", 0.65, 0.95, "high CF (Rothman 1993)"),
    ("GBC", "psth_class", ("Pri-N", "onset-like"), None, "Pri-N or onset-L at high CF, high level"),
    ("GBC", "click_delay_re_parrot_ANF", 0.5, 1.0, "(check)"),
    # MNTB
    ("MNTBC", "spont", 0, 40, "gerbil mostly < 40"),
    ("MNTBC", "rate_sust_max", 80, 250, "gerbil avg 80 +- 37 (tones), 132 (noise); bursts to 500"),
    ("MNTBC", "vs_low", 0.85, 0.99, "~= GBC, >= calyx input below 1 kHz"),
    ("MNTBC", "psth_class", ("Pri-N", "onset-like"), None, "copies GBC: Pri-N above 1 kHz"),
    ("MNTBC", "click_delay_re_GBC", 0.4, 0.8, "calyx ~0.5 ms (+ axonal conduction)"),
    # LNTB: weakly constrained (Franken 2016, ~10 gerbil cells)
    ("LNTBC", "vs_low", 0.75, 0.95, "pvLNTB examples 0.91 @300 Hz, 0.78 @400 Hz"),
    ("LNTBC", "cv", 0.5, 1.0, "pvLNTB CV > 0.5"),
    ("LNTBC", "psth_class", ("Pri-N",), None, "pvLNTB Pri-N, notch ~2.5 ms"),
    # ABR proxy (human, 80 dB nHL: I-III 2.20 +- 0.2 ms; Sanfins 2026)
    ("SBC", "abr_I_III", 1.8, 2.6, "proxy: SBC onset - ANF onset vs I-III interval"),
    ("MNTBC", "abr_I_III", 1.8, 2.6, "proxy: MNTB onset - ANF onset vs I-III interval"),
]
