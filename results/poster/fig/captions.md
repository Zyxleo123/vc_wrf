# Poster figure captions (suggested text and caveats)

## 00_motivation
Motivation, held-out doses on sci-Plex 3 (17 test conditions). Each cell: mean error in raw values, as in the report's held-out dose table; shading: a generator's error divided by that of the adjacent-dose mixture (measured cells of the two neighbouring doses pooled, no learning), darker = higher. Worse on [12, 12, 12] of 12 metrics.

## 01_dose_gain
Dose gain on the drug's top-50 DEG direction; one dot per validation drug (9), bar = median (Ours 0.85, CellFlow 0.50, chemCPA 0.34, replicate wells 1.02). Ours is above both baselines on 9/9 drugs. Caveat: these are the validation drugs that Ours' configuration was selected on, and the gain is measured along the response direction the condition embedding already encodes.

## 02_dose_case
Givinostat, the median validation drug by baseline dose gain (picked by a rule on the baselines, not on Ours). Mean response on its top-50 DEGs; band = range over 3 seeds; open circle = held-out dose.

## 03_heldout_dose_metrics
Held-out doses, sci-Plex 3 (17 test conditions, A549). Mean error over conditions in raw values, one axis per metric, with a 95% bootstrap CI over conditions; dashed line: the adjacent-dose mixture (real cells pooled from the two neighbouring measured doses, learning-free). Ours is the lowest generator on 6/10 metrics and below the mixture on 3; on the DE20/DE40 metrics the mixture stays lower and DOLORIS beats Ours on several. The report's table adds the top-50 and proliferation-gene RMSEs (12 metrics).

## 04_effect_ridges
Whole distributions at held-out doses: per-cell response along each condition's top-50 DEG direction, measured (grey) vs generated (lines, 3 seeds pooled). The 6 test conditions with the strongest measured response, where methods separate; weak responders overlap for every method.

## 05_embedding_path
Condition response embedding (held-out-dose panel), first two coordinates. Dots = conditions, coloured by dose; grey lines = each drug's embedding across doses; dashed = one fitted curve that holds 92% of the embedding's variance. The embedding matches measured means at training doses (r ≥ 0.97), so this geometry is mostly the data's.

## 06_sciplex_unseen_combos
sci-Plex 3 standard benchmark, 650 unseen drug-cell-dose combinations. Error divided by that of 100 vehicle cells (predicting no drug effect; below 1× = better than no effect). Ours (with target annotation) and DOLORIS retrained here: 95% bootstrap CI over conditions. Ours is lower than published DOLORIS on 9/9 metrics. CellFlow and chemCPA are retrained here on the same conditions with their own recipes, without the centring calibration that Ours and DOLORIS use; Ours is lowest of all retrained models on 9/9. Published rows are copied from DOLORIS (ICLR 2026) Table 1, scored on their own random 30% draw, which is not released: they are on different conditions and only roughly comparable.

## 07_sciplex_unseen_drugs
sci-Plex 3 standard benchmark, 108 conditions of the 9 unseen drugs. Mean error over conditions in raw values, one axis per metric; dashed line: 100 vehicle cells (predicting no drug effect). Ours (with target annotation) and DOLORIS retrained here: 95% bootstrap CI over conditions. Ours is lower than published DOLORIS on 7/9 metrics. CellFlow and chemCPA are retrained here on the same conditions with their own recipes, without the centring calibration that Ours and DOLORIS use; Ours is lowest of all retrained models on 10/10. Published rows are copied from DOLORIS (ICLR 2026) Table 2, on the same 9 held-out drugs (chemCPA's split) but with their own control draws.

## 08_tahoe_heldout_dose
Tahoe-100M (5 cell lines), 509 held-out-dose conditions (0.5 µM of drugs seen at 0.05 and 5 µM). Mean error over conditions in raw values, one axis per metric; dashed line: vehicle cells from the same plate (predicting no effect); 95% bootstrap CI over conditions; both models trained here with the same centring calibration. CIs of Ours and DOLORIS separate on 10/10 metrics. Ours is not below the vehicle on: EMD. trainMean (grey, scPerturBench's reference) samples around the same drug's mean at its training doses with control spread; it is below Ours on 4/10 metrics (DE20 RMSE, DE20 E-dist., DE40 RMSE, DE40 E-dist.).

## 09_tahoe_unseen_drugs
Tahoe-100M (5 cell lines), 570 conditions of 38 unseen drugs. Mean error over conditions in raw values, one axis per metric; dashed line: vehicle cells from the same plate (predicting no effect); 95% bootstrap CI over conditions; both models trained here with the same centring calibration. CIs of Ours and DOLORIS separate on 4/10 metrics. Ours is not below the vehicle on: EMD. trainMean (grey, scPerturBench's reference) samples around the cell line's mean over all training drugs with control spread; it is below Ours on 4/10 metrics (DE20 RMSE, DE20 E-dist., DE40 RMSE, DE40 E-dist.).

## 10_noise_share
Share of each condition's measured mean shift that is sampling noise, Σ var(mean) / ‖shift‖² (box: quartiles, whiskers 5-95%, number = median). On sci-Plex 3 the training responses are 81% noise but the unseen drugs only 18%, so response size learned from training drugs under-predicts them. Tahoe's training responses are mostly signal (median 0.28), so this explanation is specific to sci-Plex 3.

## 11_unseen_drug_direction
sci-Plex 3 unseen drugs: cosine between the predicted and measured mean shift from vehicle, averaged over each drug's 12 conditions (3 cell lines × 4 doses). Ours mean 0.32 (DOLORIS 0.08); above 0.5 for 3/9 drugs. Open markers copy a training drug's measured response: its Uni-Mol nearest neighbour (what structure retrieval gives) and the best training drug picked with hindsight (an upper reference). A good analogue exists for most drugs; finding it from structure is the bottleneck.

## 12_case_dose
Example: CUDC-907, 100 nM (held-out dose). Per-cell PC1 of measured (grey) and generated cells; legend = Wasserstein-1 distance to the measured cells on PC1. Picked by a fixed rule (largest advantage over the best baseline among the stronger half of responses), so it is a best case; Ours is closest on 9 of 17 conditions.

## 12_case_drug
Example: Tanespimycin, K562, 10 µM (unseen drug). Per-cell PC1 of measured (grey) and generated cells; legend = Wasserstein-1 distance to the measured cells on PC1. Picked by a fixed rule (largest advantage over the best baseline among the stronger half of responses), so it is a best case; Ours is closest on 35 of 108 conditions.
