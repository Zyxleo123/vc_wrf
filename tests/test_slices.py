"""sciplex_standard.slices: mean-level metrics and the held-out-dose grouping."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sciplex_standard.slices import dose_status, mean_metrics, pearson, r2


def test_r2_matches_sklearn_convention():
    t = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2(t, t) == 1.0
    assert r2(t, np.full(4, t.mean())) == pytest.approx(0.0)
    p = np.array([1.5, 2.0, 2.5, 4.0])
    assert r2(t, p) == pytest.approx(1 - 0.5 / 5.0)


def test_no_effect_prediction_scores_high_r2_but_no_delta_correlation():
    rng = np.random.default_rng(0)
    c = rng.uniform(0, 3, 2000)                    # baseline levels
    t = c + rng.normal(0, 0.1, 2000)               # a small drug effect
    m = mean_metrics(t, c + rng.normal(0, 1e-3, 2000), c, list(range(50)))
    assert m["r2_all"] > 0.9 and abs(m["pdelta_all"]) < 0.1
    assert mean_metrics(t, t, c, list(range(50)))["pdelta_de50"] == pytest.approx(1.0)
    assert np.isnan(pearson(np.zeros(3), np.arange(3.0)))


def test_dose_status():
    rows = []
    def add(drug, splits, cell="A"):
        for d, s in zip([0.001, 0.01, 0.1, 1.0], splits):
            rows.append({"key": f"{cell}_{drug}_{d}", "cell_type": cell, "drug": drug, "dose_val": d, "split": s})
    add("interp", ["train", "test", "train", "train"])
    add("end", ["train", "train", "train", "test"])
    add("one", ["val", "test", "train", "train"])
    add("nonadj", ["test", "val", "train", "test"])
    add("unseen", ["test", "test", "val", "test"])
    add("unseen", ["train"] * 4, cell="B")         # seen in another line only
    cond = pd.DataFrame(rows).set_index("key")
    got = dose_status(SimpleNamespace(cond=cond), list(cond.index[cond.split == "test"]))
    assert got == {"A_interp_0.01": "interpolation", "A_end_1.0": "end_dose", "A_one_0.01": "one_sided",
                   "A_nonadj_0.001": "non_adjacent", "A_nonadj_1.0": "end_dose",
                   "A_unseen_0.001": "unseen_in_line", "A_unseen_0.01": "unseen_in_line", "A_unseen_1.0": "unseen_in_line"}


def test_report_lines_on_synthetic_scores(tmp_path):
    import json
    from sciplex_doloris.metrics import COLUMNS
    from sciplex_standard.slices import MEAN_COLUMNS, STATUS, report_lines
    rng = np.random.default_rng(0)
    statuses = [s for s, _ in STATUS]
    conds = [f"c{i}" for i in range(60)]
    (tmp_path / "scores").mkdir()
    pd.DataFrame({"condition": conds, "dose_status": [statuses[i % 5] if i < 50 else "interpolation" for i in range(60)],
                  "signal_rms": rng.uniform(0, 1, 60)}).to_csv(tmp_path / "scores" / "test_conditions.csv", index=False)
    for split in ("test", "ood"):
        main, mean = [], []
        for m, seeds in (("ours_v2_cal_cv", 3), ("doloris_bestval", 3), ("vehicle", 1), ("replicate", 1)):
            for s in range(seeds):
                for c in conds:
                    main.append({"method": m, "seed": s, "condition": c, **{k: rng.uniform() for k in COLUMNS + ["mmd2"]}})
                    mean.append({"method": m, "seed": s, "condition": c, **{k: rng.uniform() for k in MEAN_COLUMNS}})
        (tmp_path / "scores" / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in main))
        (tmp_path / "scores" / f"{split}_mean.jsonl").write_text("".join(json.dumps(r) + "\n" for r in mean))
    if not (tmp_path / "scores" / "ood_conditions.csv").exists():
        (tmp_path / "scores" / "ood_conditions.csv").write_text((tmp_path / "scores" / "test_conditions.csv").read_text())
    md = "\n".join(report_lines(tmp_path, "ours_v2_cal_cv", ["doloris_bestval", "ours_v2_cal_cv", "absent_arm"]))
    assert "Held-out dose" in md and "Strong third of interpolation" in md and "absent_arm" not in md
    assert "| interpolation | 20 |" in md
