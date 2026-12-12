# Targeted Observation Method with an EAKF

Reference implementation of

> Shen (2026), *Targeted Observation Method using Ensemble Adjustment Kalman
> Filter with Localization: Rigorous Derivation*

The original single-file script is kept as `revision_script.py` for reference;
the working code lives in the `eakf_tom/` package with one runnable script per
figure in `scripts/`.

## Layout

| Module | Contents |
| --- | --- |
| `eakf_tom/config.py` | `Config` (model, assimilation and I/O settings), protocol constants, directory layout |
| `eakf_tom/datasets.py` | `L96Data`: spin-up state, truth trajectory and observations, cached under `DATA/` |
| `eakf_tom/lorenz96.py` | Lorenz-96 right-hand side, RK4 step, trajectory integration, observation operator |
| `eakf_tom/localization.py` | Gaspari-Cohn correlation function and the localization matrix |
| `eakf_tom/eakf.py` | Prior inflation, scalar observation increment, single-site and multi-site EAKF analysis |
| `eakf_tom/ovr.py` | The OVR / unlocalized OVR / ORVR metrics, greedy site selection, selection counts |
| `eakf_tom/experiments.py` | Single runs: targeted assimilation, prescribed sites, fixed networks, evaluation, timing |
| `eakf_tom/studies.py` | Multi-network and multi-localization studies that the figures compare |
| `eakf_tom/figures.py` | One function per paper figure — plotting only, no assimilation |
| `eakf_tom/io_utils.py` | Reading and writing the `.npz` caches |
| `eakf_tom/cli.py` | The shared command-line options of the scripts |

## Running

From the repository root:

```bash
python scripts/fig1_observation_sites.py            # one stage, figure window
python scripts/fig4_fixed_networks.py --save        # write figure/figure4.pdf
python scripts/run_all.py                           # every stage, in order
python scripts/run_all.py 1 2 --refresh             # stages 1-2, recompute caches
```

Common options, accepted by every script:

| Option | Effect |
| --- | --- |
| `--case-dir PATH` | where `DATA/`, `INITENS/`, `output/` and `figure/` live (default: repository root) |
| `--refresh` | recompute the experiment results in `output/` instead of reusing them |
| `--refresh-data` | additionally regenerate `DATA/` and `INITENS/` — overwrites the cached truth, observations and initial ensembles |
| `--save` | write the figure to `figure/<name>.pdf` |
| `--no-show` | do not open a figure window (combine with `--save` for batch runs) |
| `--ensemble-size`, `--localization`, `--inflation`, `--obs-dim`, `--n-steps`, `--numpy-seed`, … | override the settings of `Config` |

Each stage reuses the caches written by earlier stages and rebuilds them on the
fly if they are missing, so any single script can also be run on its own.
`run_all.py` runs the stages in separate processes, one per figure.

Scripts 3 and 5 additionally need `pandas` and `seaborn` for their violin panels
and say so explicitly if they are missing.

**Cost.** The full run takes several minutes: figure 4 assimilates 50 networks
over the whole 1000-step period (~80 s here), and figure 7 times 120
assimilation runs (3 half widths × 20 observation counts × fixed and targeted).

## Cache files

`DATA/` and `INITENS/` keep their original file and key names
(`L96spinup_data.npz` with `x0`/`dt`/`L`, `L96true_data.npz` with `Xtrue`,
`L96_obs.npz` with `OBS`/`var`, `L96_InitialEns{N}.npz` with `E0`), so the data
already on disk keeps working. The `output/` files use the same file names as
before but store descriptive keys (`analysis_mean`, `sites_order`,
`metric_values`, `prior_members`, …) instead of the positional `arr_0`,
`arr_1`, … of the original.

| File | Written by | Contains |
| --- | --- | --- |
| `output/prior_posterior_spread.npz` | figure 1 | prior/posterior spread and RMSE for random, equidistant and targeted networks |
| `output/adaptive_assim.npz` | figure 2 (reused by 3) | targeted run: analysis series, selected sites, OVR, prior members |
| `output/varies_fix_obs.npz` | figure 4 | RMSE and RMSS time series of the 50 fixed networks |
| `output/adaptive_assim_nolocaltvr.npz` | figure 5 | targeted run with the unlocalized metric |
| `output/diff_loc_results.npz` | figure 6 | sites and OVR selected under `c = 4, 8, 16` from one prior |
| `output/run_timesLoc<c>.npz` | figure 7 | assimilation times against the number of observations |

## Where the original script went

| `revision_script.py` | Now |
| --- | --- |
| initialisation, directories, `random.seed(354)` | `config.py` (`Config`, `apply_seeds`, `prepare_directories`) |
| `RK45`, `L96_rhs`, `L96_adv_1step`, `H_op` | `lorenz96.py` (`rk4_step`, `l96_rhs`, `l96_step`, `H_op`) |
| spin-up / truth / observations blocks | `datasets.py` (`build_l96_data`, three caches) |
| `comp_cov_factor`, `LOC_LL*` construction | `localization.py` (`gaspari_cohn`, `localization_matrix`) |
| `obs_increment_eakf`, `eakf_analysis_1obs`, `eakf_analysis_noinf` | `eakf.py` (`obs_increment`, `eakf_analysis_1obs`, `eakf_analysis_sequential`) |
| `comp_OVR`, `comp_OVR_nolocal`, `comp_ORVR`, `max_OVR` | `ovr.py` (`observation_variance_reduction`, `observation_variance_reduction_nolocal`, `relative_variance_reduction`, `max_ovr_site`) |
| initial-ensemble block | `experiments.py` (`initial_ensemble`) |
| `assim_input_obs` | `experiments.py` (`assimilate_given_sites`) |
| the targeted-selection loop inside each experiment | `experiments.py` (`greedy_targeted_cycle`) |
| 1000-step targeted experiment | `experiments.py` (`run_targeted_da`, `cached_targeted_run`) |
| "same sites, different order" block | `experiments.py` (`run_preselected_sites_da`) |
| `fix_obs_DA`, `varies_fix_obs` block | `experiments.py` (`run_fixed_site_da`), `studies.py` (`fixed_network_study`) |
| 200-step pilot block | `studies.py` (`prior_posterior_spread_study`) |
| `diff_localization_OBS` block | `studies.py` (`targeted_sites_for_localization`, `compare_localization_matrices`) |
| `evaluate_OVR_DA`, `evaluate_ORVR_DA` | `experiments.py` (`evaluate_targeted_da`, with the metric passed in) |
| `DA_adaptive_time_Nobs`, `DA_fixed_time_Nobs` | `experiments.py` (`time_targeted_da`, `time_fixed_da`), `studies.py` (`timing_study`) |
| the seven figure blocks | `figures.py` (`figure1_observation_sites` … `figure7_da_timing`) |

## Verification

The refactor was checked against the original script on the same cached
`DATA/` and `INITENS/` data, with the original patched only where it could not
run (see the first deviation below): the pilot experiment and the 1000-step
targeted run reproduce **bit-for-bit** (`analysis_mean`, `analysis_spread`,
selected sites, OVR values, prior members and the final ensemble all identical),
and all seven figures render.
## Deviations from the original script

Two changes were needed to make the code run at all, and the rest are small
corrections. Everything that produces numbers used by the figures was left
alone, including the parts that look inconsistent across experiments (the
prior-spread recording stage in particular — see the last item).

1. **The original script does not parse.** Line 260 reads
   `i(case_dir+'output/prior_posterior_spread.npz'):`, a truncated
   `if not os.path.exists(...):`. Restored to its evident meaning in
   `scripts/fig1_observation_sites.py`; `revision_script.py` itself is left
   untouched.
2. **The pilot experiment reported `nan`.** Its `RMSE[200::]` slice is empty for
   a 200-step run, so "mean RMSE is nan" was printed. The reported mean now
   covers the whole record when the run is shorter than the discarded spin-up
   (`mean_after_spinup`).
3. **Three caches were written relative to the current directory** rather than
   through `case_dir` (`varies_fix_obs.npz`, `diff_loc_results.npz` and
   `run_timesLoc*.npz`), so they only landed in the right place when the script
   was run from its own directory. All caches now go through `Config`.
4. **Figure 5's "Observation Count" panel used placeholder data.** The original
   filled it with `np.random.randint(0, 100, size=model_dim)` under a comment
   saying it was example data, while the panel is titled and axis-labelled as
   the site count. It now counts the sites the run actually selected. Restore
   the old panel by passing placeholder counts to
   `figures.figure5_localization_necessity`.
5. **Figure 7 could not be reproduced from one run.** The original hard-coded
   `LocPara = 16` for the timing study but loaded caches for `c = 4, 8, 16`, so
   the other two files had to be produced by editing the script. The stage now
   produces one file per half width in a single call (`--localizations`). Its
   two hand-entered numbers are kept explicitly: `dctl = 1.684 s` as
   `config.NO_DA_TIME_REFERENCE` (the measured control time is printed for
   comparison) and the `ratio[0] = 1.56` correction for `c = 8` as
   `RATIO_FIXUPS` in `scripts/fig7_da_timing.py`.
6. **Figure 2's "totally cost" print measured the last loop iteration** because
   the end time was taken inside the loop. The scripts now print the total
   elapsed time of the run.
7. **The no-assimilation control loop re-integrated the initial ensemble 1000
   times** instead of rolling sequentially. It now rolls (same number of model
   steps, so the timing is unaffected).
8. **`Xpre_sprd` was written to a global inside the timing functions** and never
   read, and the "no localization" run left its prior-spread record at zero
   between analysis times. Those writes are gone; the record that no experiment
   consumed is now simply complete.
9. **The most-frequent-sites scatter in figure 4's narrow panels was labelled
   "Equidistant sites"** (no legend is drawn on those axes). Corrected.
10. **The `case_dir` in git HEAD pointed at another machine's directory** and in
    the working copy at `./` (the current directory). It now defaults to the
    repository root and can be set with `--case-dir`.
11. **Figure files.** The original created `figure/` but saved into the current
    directory (`figure5.pdf`, `figure7.pdf`) and left the other `savefig` calls
    commented out. Figures are now written only when `--save` is passed, into
    `figure/`, and never during a plain run.
12. **`RK45` was the classical RK4 scheme**, not an adaptive Runge-Kutta-Fehlberg
    solver. Renamed `rk4_step`; the arithmetic is unchanged.
13. **The prior-spread recording differs between experiments** — figure 1
    records it after inflation, the targeted runs before it, and the
    localization-comparison study once per analysis cycle. This is preserved
    deliberately and made explicit through `spread_scope`/`spread_stage` in
    `run_targeted_da`, because those arrays are part of published figures.

Two things are unchanged but worth knowing: figure 6's x tick labels are the
union of the selected sites and crowd together when neighbouring sites are
chosen (`xticks = np.unique(sites)` in the original), and `tight_layout` warns
for figures 5 and 6 because of their twin axes — both inherited from the
original.

### Reproducibility

`DATA/` and `INITENS/` are frozen inputs: they are read whenever they exist and
only rebuilt when a file is missing — exactly the behaviour of the original
script, and unlike `--refresh`, which touches `output/` alone. Regenerating them
takes an explicit `--refresh-data`, because

the original seeded Python's `random` module, which this code never uses: all
random draws go through `numpy.random`, whose global state was left to the OS
and only the cached `.npz` files made runs repeatable. `Config.numpy_seed`
(and `--numpy-seed`) now selects a seeded generator; leaving it unset keeps the
previous behaviour, so regenerating the data would give a different random
initial state, initial ensemble and observations than the files on disk — and
with them different random networks in figures 1 and 4.
