# Analysis and ablation experiments for the final report

The findings are written up in the report itself (`vc_11781/`): the case study of predicted mean shifts in
Section 4.4 (`sec/040experiment.tex`, Table `tab/abl_case.tex`, Figure `fig/case_unseen_shifts.pdf`) and the
ablations in Sections 5.3–5.7 (`sec/050analysis.tex`). The full method in every ablation is the one of the method
section: flow matching + condition response embedding + grouped velocity matching (λ = 10, n = 128, k = 20).

| Report table | File | Source tables under `results/report/ablation/tables/` | Producing stage |
|---|---|---|---|
| Component ablation on test conditions | `tab/abl_components.tex` | `panel_test_components.csv`, `std_{ood,val}_components.csv` | fit, cal, score, collect |
| Sensitivity to λ, n, k | `tab/abl_hparams.tex` | `panel_{val,test}_{weight,size}.csv`, `std_{val,ood}_{weight,group}.csv`, `dose_gain_median.csv` | fit, cal, score, dose, collect |
| Descriptor and temperature | `tab/abl_similarity.tex` | `similarity.csv` | sim |
| Construction of the unseen-drug embedding | `tab/abl_embedding.tex` | `similarity.csv`, `similarity_meta.json`, `std_ood_{embedding,protocol}.csv` | sim, oracle, score, collect |
| Convergence of grouped velocity matching | `tab/abl_convergence.tex` | `../converge*/<arm>/seed_*/eval_loss.csv` | converge, converge_panel |
| Reproducibility, checkpoint, calibration | `tab/abl_checks.tex` | `std_{ood,val}_{embedding,protocol}.csv` | fit, cal, score, collect |
| Case study: mean shifts from the embedding | `tab/abl_case.tex` | `case_dose.json`, `case_unseen.json` | case |

All numbers, with paired differences and bootstrap intervals, are also in `docs/ablation/tables.md` (generated).
Figures that read only saved files: `results/report/ablation/fig/` (`abl_convergence_{std,panel}`,
`abl_similarity`, `abl_sensitivity`, `abl_case_unseen`).

## Rebuilding

    slurm/ablation/submit.sh STAGES=collect     # tables.md, CSVs, figures, then the LaTeX tables
    slurm/ablation/submit.sh STAGES=latex       # LaTeX tables only, from the saved CSV/JSON
    slurm/ablation/submit.sh STAGES=case        # case study of predicted mean shifts (no model)
    slurm/report/submit.sh REPORT_STAGES=pdf    # the report PDF

Code: `sciplex_ablation/` (collect, latex, similarity, oracle, case_unseen, converge, converge_panel);
configurations: `configs/ablation/std_*.json` and `configs/interp/cellflow_z70_lr3e4_mv{1,100}_t.json`.

## Notes for the write-up

* `n` is swept with 8 conditions per update, so it changes the batch size as well (256 / 1,024 / 4,096 cells).
  n = 32 is slightly better on the unseen drugs (the test set), so Ours keeps the untuned n = 128.
* `k = 20` is not the validation optimum on the HDAC panel (k = 10 is); it is justified by the retained variance.
* The oracle-embedding row reads held-out cells and is a reference, not a method.
* The convergence experiment evaluates the velocity-field term, which does not track the generation metrics on
  held-out conditions.
