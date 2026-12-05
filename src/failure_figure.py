"""failure_figure.py  --  (owner: Zihan, D)

Report Section 5 and Figure 3: which validation frauds do tuned IF and kNN both miss?

VALIDATION set only (never test). Configs come from results/baselines_selected.json
(IF tuned: 200 trees, psi=4096; kNN: k=50, standardized, Time kept, 20,000 references),
seed 0, so the counts match results/failure_overlap_val.csv. A fraud is "caught" if it is
among the 200 highest-scored validation transactions of IF tuned or of kNN.

Outputs
  results/failure_fig3_val.csv      every number quoted in report Section 5
  figures/fig3_v14_v12.pdf / .png   Figure 3 (V14 vs V12, frauds colored by tuned IF score)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_utils import load_config  # noqa: E402
from compare_baselines import build_model, feature_view, model_scores  # noqa: E402
from data_loader import load_train_val  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
TOP_K = 200
SEED = 0
FEATURES = ("V14", "V12")
NORMAL_RANGE = (1, 99)      # central 98% of normal transactions on each feature
SCORE_RANGE = (0.33, 0.80)  # fixed color scale for the IF score


def top_k_mask(scores, k=TOP_K):
    """Boolean mask of the k highest scores (stable order breaks ties by row)."""
    mask = np.zeros(len(scores), dtype=bool)
    mask[np.argsort(-np.asarray(scores), kind="stable")[:k]] = True
    return mask


def inside_normal(X, normal_mask, rows, features=FEATURES, pct=NORMAL_RANGE):
    """Rows inside the central range of normal transactions on every listed feature."""
    inside = np.ones(int(np.sum(rows)), dtype=bool)
    for f in features:
        lo, hi = np.percentile(X.loc[normal_mask, f], pct)
        inside &= X.loc[rows, f].between(lo, hi).to_numpy()
    return inside


def path_length_from_score(s, psi):
    """Invert s = 2^(-E[h]/c(psi)) with the c(n) approximation used by scikit-learn."""
    c = 2 * (np.log(psi - 1) + 0.5772156649) - 2 * (psi - 1) / psi
    return -np.log2(s) * c


def main():
    specs = load_config("baselines")["models"]
    X_train, _, X_val, y_val = load_train_val()
    y = np.asarray(y_val)
    fraud, normal = y == 1, y == 0

    scores, caught = {}, {}
    for name in ("IF tuned", "kNN distance"):
        cfg = specs[name]
        model = build_model(name, cfg, SEED).fit(feature_view(X_train, cfg), None)
        scores[name] = model_scores(name, model, feature_view(X_val, cfg))
        caught[name] = top_k_mask(scores[name]) & fraud
    s = scores["IF tuned"]
    any_caught = caught["IF tuned"] | caught["kNN distance"]
    missed = fraud & ~any_caught

    univariate = {c: max(average_precision_score(y, X_val[c]), average_precision_score(y, -X_val[c]))
                  for c in X_val.columns}
    in_missed = inside_normal(X_val, normal, missed)
    in_caught = inside_normal(X_val, normal, any_caught)
    groups = {"missed": missed, "caught": any_caught, "normal": normal}
    psi = specs["IF tuned"]["max_samples"]
    row = dict(
        split="validation", seed=SEED, top_k=TOP_K, n_frauds=int(fraud.sum()),
        missed_by_both=int(missed.sum()), caught_by_either=int(any_caught.sum()),
        caught_both=int((caught["IF tuned"] & caught["kNN distance"]).sum()),
        caught_only_if=int((caught["IF tuned"] & ~caught["kNN distance"]).sum()),
        caught_only_knn=int((caught["kNN distance"] & ~caught["IF tuned"]).sum()),
        missed_inside_normal_range=int(in_missed.sum()),
        missed_outside_normal_range=int((~in_missed).sum()),
        caught_inside_normal_range=int(in_caught.sum()),
        top3_univariate_features=";".join(sorted(univariate, key=univariate.get, reverse=True)[:3]),
        if_score_cutoff_top200=float(np.sort(s)[::-1][TOP_K - 1]),
        c_psi=float(path_length_from_score(0.5, psi)),
        knn_drop_time=bool(specs["kNN distance"].get("drop_time", False)),
    )
    for g, m in groups.items():
        row[f"median_if_score_{g}"] = float(np.median(s[m]))
        row[f"median_path_length_{g}"] = float(path_length_from_score(np.median(s[m]), psi))
        for f in FEATURES:
            row[f"median_{f}_{g}"] = float(X_val.loc[m, f].median())
    RESULTS_DIR.mkdir(exist_ok=True)
    out = pd.Series(row)
    out.to_frame("value").to_csv(RESULTS_DIR / "failure_fig3_val.csv", index_label="quantity")
    print(out.to_string())

    # Figure 3: the normal transaction nearest the normal medians marks a typical point.
    norm_xy = X_val.loc[normal, list(FEATURES)]
    typical = ((norm_xy - norm_xy.median()) ** 2).sum(axis=1).idxmin()
    fx, fy = FEATURES
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.scatter(X_val.loc[normal, fx], X_val.loc[normal, fy], s=2, c="#c9ced6", lw=0,
               rasterized=True, label="Normal transactions")
    sc = ax.scatter(X_val.loc[any_caught, fx], X_val.loc[any_caught, fy], c=s[any_caught],
                    cmap="viridis", vmin=SCORE_RANGE[0], vmax=SCORE_RANGE[1], s=26, marker="o",
                    edgecolor="black", lw=0.4, label=f"Fraud in a top {TOP_K} (n={any_caught.sum()})")
    ax.scatter(X_val.loc[missed, fx], X_val.loc[missed, fy], c=s[missed], cmap="viridis",
               vmin=SCORE_RANGE[0], vmax=SCORE_RANGE[1], s=30, marker="^", edgecolor="#b2182b",
               lw=0.9, label=f"Fraud missed by both (n={missed.sum()})")
    ax.scatter([X_val.loc[typical, fx]], [X_val.loc[typical, fy]], marker="*", s=160, c="white",
               edgecolor="black", lw=0.9, label="Typical normal point", zorder=5)
    fig.colorbar(sc, ax=ax, pad=0.02).set_label("IF score $s(x)$ (tuned)")
    ax.set_xlabel(fx)
    ax.set_ylabel(fy)
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.9)
    fig.tight_layout()
    FIGURES_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIGURES_DIR / f"fig3_v14_v12.{ext}", dpi=300 if ext == "pdf" else 200,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


if __name__ == "__main__":
    main()
