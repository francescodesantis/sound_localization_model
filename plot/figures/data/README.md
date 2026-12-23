# Minimal dataset of the paper

Values plotted in each figure and reported in the tables of *A spiking model of the human early auditory
pathway to study binaural encoding in LSO and MSO*. All files are written by `plot/paper_plots.ipynb`
(run from `plot/`) from the simulation results, which are not in the repository (about 100 MB per
simulation; the code in this release regenerates them with its default settings).

## Figure files: `<figure>.csv`

One file per figure PNG (same name), one row per plotted value:

| column | meaning |
|---|---|
| `panel` | index of the axes in the figure |
| `title`, `xlabel`, `ylabel` | axes title and labels (units as in the figure) |
| `series` | legend label of the curve; bands and error bars take the label of the curve of the same colour |
| `kind` | `line` (plotted point), `band` (shaded mean ± SEM band: `y_low`, `y_high`), `errorbar` (error bar: `y_low`, `y_high`), `points` (scatter) |
| `x`, `y`, `y_low`, `y_high` | values in the plotted units (ITD axes of rate–ITD figures are in seconds) |

In the HRTF figures (`lso<f>.csv`, `mso<f>.csv`), `group k (L|R)` is the k-th HRTF subject of the figure
(subjects 0, 1, 2 of the RIEC set used in the notebook at 0.25–4 kHz; 1, 2, 4 at 16 kHz) and the left or
right nucleus.

| file | paper item |
|---|---|
| `ild_neurons.csv` | Fig 2 |
| `ild50.csv` | Fig 3B |
| `lso_itd.csv` | Fig 4 (model curve) |
| `lso_itd_delays.csv` | Fig 5 |
| `mso_itd.csv` | Fig 6B |
| `mso_blocked.csv` | Fig 7 |
| `mso_itd_cf.csv` | Fig 8 |
| `lso<f>.csv`, `mso<f>.csv` | Fig 9, rows A–E (f = 0.25, 0.5, 1.2, 4, 16 kHz) |
| `supp_ipd_tuning.csv` | S1 Fig |
| `supp_vector_strength.csv` | S2 Fig |
| `ild50_cf.csv` | ILD50 vs CF (not in the paper) |

## Table and text values

| file | content |
|---|---|
| `table2_lso_neurons.csv` | per LSO neuron (CF 11–19.9 kHz): seeds, ILD50, maximum rate, first-spike latency (Table 2 = median [IQR] of these) |
| `table2_lso_neurons_old10seeds.csv` | the same with the earlier 10-seed selection |
| `fig6_mso_cf250_best_itd.csv`, `fig6_mso_cf250_cp_cd.csv` | best ITD/IPD per tone and CP–CD fit of the CF = 250 Hz MSO neuron |
| `fig7_mso_blocked_best_itd.csv` | best ITD with and without inhibition |
| `fig8_mso_best_itd_vs_cf.csv` | best ITD/IPD of the ten MSO neurons |
| `figS2_vector_strength.csv` | vector strength per population and tone |
| `summary_vs_paper_text.csv` | numbers quoted in the text, as recomputed by the notebook |
