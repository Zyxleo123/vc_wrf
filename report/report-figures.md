# Report figures, tables and numerical provenance (final report)

The report entry point is `main.tex`. Source paths are relative to the `vc_wrf` repository. Every figure and
table of the final report is generated; nothing is transcribed by hand except where noted below.

```bash
slurm/report/submit.sh                      # figs (figures + tables + numbers.json), then pdf (build/main.pdf)
slurm/report/submit.sh REPORT_STAGES=figs REPORT_ONLY=fig1_teaser
slurm/report/submit.sh REPORT_STAGES=pdf    # tectonic build + page previews in build/pages/
```

| Report item | File | Written by | Reads |
|---|---|---|---|
| Fig. 1 (pilot + method) | `fig/fig1_teaser.pdf` | `sciplex_report/figures.py` | `results/doloris/scores/test.jsonl`, `results/poster/data/method.npz` |
| Fig. 2 (embedding) | `fig/fig2_embedding.pdf` | same | `results/poster/data/{method,mean_check}.npz` |
| Fig. 3 (dose response) | `fig/fig3_dose.pdf` | same | `results/interp/figures/dose/{gain_by_drug,gain_median,curves}.csv`, `gain_cases.json` |
| Fig. 4 (case studies) | `fig/fig4_cases.pdf` | same | `results/poster/data/case_{dose,drug}.npz` |
| Table 2 (held-out dose, sci-Plex 3) | `tab/tab_dose_sciplex.tex` | `sciplex_report/tables.py` | `results/doloris/scores/test.jsonl` |
| Tables 3, 5 (Tahoe-100M) | `tab/tab_{dose,drug}_tahoe.tex` | same | `results/tahoe/bench/scores/{test,ood}.jsonl` |
| Tables 4, 7 (sci-Plex 3 standard) | `tab/tab_{drug,combo}_sciplex.tex` | same | `results/standard/scores/{ood,test}.jsonl`, `configs/doloris_paper_tables.json` |
| Numbers quoted in the text | `tab/numbers.json` | same | all of the above |

**Conventions.** Table cells are the mean over conditions of the seed-averaged score, in raw values (no ratio to
a reference). Bold marks the lowest generator trained here. Paired intervals quoted in the text are in
`tab/numbers.json` (`vs.<row>.paired`): 95% bootstrap over conditions for sci-Plex 3 and over drug-dose wells for
Tahoe-100M.

**Method rows.** Held-out dose panel: `ours` = arm `z70_lr3e4_mv10_t`, `doloris_v1_bestval`, retrained `cellflow`,
`chemcpa` (`gauss_v1`), `adjacent`. sci-Plex 3 standard: Ours = `ours_v2_cal_cv` (pathway annotation), structure
only = `ours_v2s_cal_cv`, uncalibrated = `ours_v2`, DOLORIS = `doloris_bestval`. Tahoe-100M: Ours =
`ours_v2s_cal_cv`, uncalibrated = `ours_v2s`, DOLORIS = `doloris_bestval_cal_cv`, `trainmean`, `vehicle`.
These names are environment variables in `slurm/report/defaults.sh`.

**Transcribed, not generated.** Table 1 (condition counts; from `results/{standard,tahoe/bench}/diagnose/shifts.npz`
and the HDAC panel split), Table 6 (ablation; `docs/interp/cellflow_ablation.md` and the midterm report), the
embedding mean-check numbers in Section 3.1 (0.045 vs 0.055 all-gene RMSE, 16 of 17; `docs/interp/teacher_mean_check.md`),
the replicate-well values (0.089 top-20 RMSE on unseen drugs, 0.0058 MMD² on unseen combinations;
`results/standard/report.md`), and the introduction's chemCPA diagnostics (midterm report).

**Midterm figures.** The PNG files in `fig/` other than `fig1`-`fig4` belong to the midterm report and are no
longer referenced.

**Build note.** `preprint.cls` requests microtype tracking, which tectonic's XeTeX engine does not support; the
build job passes `-Z continue-on-errors` so that this recoverable error does not stop the run. pdfLaTeX (Overleaf)
is unaffected.
