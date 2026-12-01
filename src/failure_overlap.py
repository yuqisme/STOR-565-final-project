"""
failure_overlap.py  --  (owner: Yuqi)

Overlap of the frauds caught / missed by Isolation Forest and kNN distance on the
VALIDATION set (never test). A fraud counts as caught if it is among the 200
highest-scored validation transactions (same rule as compare_baselines.analyze_failures).
Configs come from results/baselines_selected.json (seed 0); only counts are saved.

Output: results/failure_overlap_val.csv  (one row per IF model vs kNN)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_utils import load_config  # noqa: E402
from compare_baselines import build_model, feature_view, model_scores  # noqa: E402
from data_loader import load_train_val  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOP_K = 200
SEED = 0


def caught_frauds(name, config, X_train, X_val, y_val, k=TOP_K, seed=SEED):
    """Boolean mask over validation rows: fraud AND in the top-k scores."""
    model = build_model(name, config, seed).fit(feature_view(X_train, config), None)
    s = model_scores(name, model, feature_view(X_val, config))
    top = np.zeros(len(y_val), dtype=bool)
    top[np.argsort(-s, kind="stable")[:k]] = True
    return top & (y_val == 1)


def overlap_row(if_name, a, knn_name, b, y_val, drop_time):
    """Counts of the 2x2 caught/missed table between two masks (a = IF, b = kNN)."""
    fraud = y_val == 1
    return dict(if_model=if_name, knn_model=knn_name, knn_drop_time=drop_time, top_k=TOP_K,
                n_frauds=int(fraud.sum()), if_caught=int(a.sum()), knn_caught=int(b.sum()),
                both_caught=int((a & b).sum()), only_if=int((a & ~b).sum()),
                only_knn=int((~a & b).sum()), both_missed=int((fraud & ~a & ~b).sum()),
                union_caught=int((a | b).sum()),
                jaccard_caught=round(float((a & b).sum() / (a | b).sum()), 4))


def main():
    specs = load_config("baselines")["models"]
    X_train, _, X_val, y_val = load_train_val()
    knn = caught_frauds("kNN distance", specs["kNN distance"], X_train, X_val, y_val)
    rows = [overlap_row(n, caught_frauds(n, specs[n], X_train, X_val, y_val), "kNN distance",
                        knn, y_val, specs["kNN distance"].get("drop_time", False))
            for n in ("IF default", "IF tuned")]
    out = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / "results" / "failure_overlap_val.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
