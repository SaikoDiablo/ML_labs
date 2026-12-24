import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = LAB_DIR / "results"
DATA_HOME = LAB_DIR / "data" / "sklearn_cache"
SENSITIVE = ["sex", "race"]
SEED = 42


def load_adult():
    bunch = fetch_openml(name="adult", version=2, as_frame=True, data_home=str(DATA_HOME))
    df = bunch.frame.copy()
    y = (df["class"].astype(str).str.strip() == ">50K").astype(int).to_numpy()
    sensitive = df[SENSITIVE].copy()
    X = df.drop(columns=["class"] + SENSITIVE)
    numeric = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return X, y, sensitive, numeric, categorical


def build_model(numeric, categorical):
    preprocess = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("clf", LogisticRegression(max_iter=2000, C=1.0)),
    ])


def attribute_metrics(y_true, y_pred, groups):
    rows = []
    for group in sorted(np.unique(groups)):
        mask = groups == group
        yt = y_true[mask]
        yp = y_pred[mask]
        rows.append({
            "group": str(group),
            "n": int(mask.sum()),
            "positives": int(yt.sum()),
            "accuracy": float((yp == yt).mean()),
            "positive_rate": float(yp.mean()),
            "tpr": float(yp[yt == 1].mean()) if (yt == 1).any() else float("nan"),
            "fpr": float(yp[yt == 0].mean()) if (yt == 0).any() else float("nan"),
        })
    pos = [r["positive_rate"] for r in rows]
    tpr = [r["tpr"] for r in rows if not np.isnan(r["tpr"])]
    fpr = [r["fpr"] for r in rows if not np.isnan(r["fpr"])]
    tpr_diff = max(tpr) - min(tpr)
    fpr_diff = max(fpr) - min(fpr)
    return {
        "groups": rows,
        "demographic_parity_difference": float(max(pos) - min(pos)),
        "tpr_difference": float(tpr_diff),
        "fpr_difference": float(fpr_diff),
        "equalized_odds_difference": float(max(tpr_diff, fpr_diff)),
    }


def evaluate_baseline(y_true, probabilities, sensitive_values):
    pred = (probabilities >= 0.5).astype(int)
    summary = {"overall_accuracy": float(accuracy_score(y_true, pred))}
    for attr in SENSITIVE:
        summary[attr] = attribute_metrics(y_true, pred, sensitive_values[attr])
    return summary


def main():
    np.random.seed(SEED)
    RESULTS_DIR.mkdir(exist_ok=True)
    X, y, sensitive, numeric, categorical = load_adult()
    df_sensitive = sensitive.reset_index(drop=True)

    indices = np.arange(len(y))
    train_idx, temp_idx = train_test_split(indices, test_size=0.4, random_state=SEED, stratify=y)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=SEED, stratify=y[temp_idx])

    model = build_model(numeric, categorical)
    model.fit(X.iloc[train_idx], y[train_idx])
    val_prob = model.predict_proba(X.iloc[val_idx])[:, 1]
    test_prob = model.predict_proba(X.iloc[test_idx])[:, 1]
    test_y = y[test_idx]
    test_sensitive = {attr: df_sensitive[attr].to_numpy()[test_idx] for attr in SENSITIVE}
    val_sensitive = {attr: df_sensitive[attr].to_numpy()[val_idx] for attr in SENSITIVE}

    baseline = evaluate_baseline(test_y, test_prob, test_sensitive)

    # Mitigation: race-specific thresholds tuned on the validation split so that each
    # race group's selection rate matches the overall validation positive rate.
    val_positive_rate = float((val_prob >= 0.5).mean())
    grid = np.linspace(0.05, 0.95, 181)
    race_thresholds = {}
    val_race = val_sensitive["race"]
    for group in sorted(np.unique(val_race)):
        mask = val_race == group
        best = min(grid, key=lambda t: abs((val_prob[mask] >= t).mean() - val_positive_rate))
        race_thresholds[str(group)] = float(best)

    # Keep the default 0.5 threshold for sex; apply race thresholds to every row.
    mitigated_pred = np.zeros(len(test_y), dtype=int)
    for group in np.unique(test_sensitive["race"]):
        mask = test_sensitive["race"] == group
        mitigated_pred[mask] = (test_prob[mask] >= race_thresholds[str(group)]).astype(int)
    mitigated = {"overall_accuracy": float(accuracy_score(test_y, mitigated_pred))}
    for attr in SENSITIVE:
        mitigated[attr] = attribute_metrics(test_y, mitigated_pred, test_sensitive[attr])

    summary = {
        "dataset": "Adult (OpenML name=adult, version=2, 48842 rows)",
        "seed": SEED,
        "split": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
        "model": "LogisticRegression(C=1.0, max_iter=2000) with one-hot categorical and standardized numeric features",
        "features": {"numeric": numeric, "categorical": categorical, "sensitive_evaluation_only": SENSITIVE},
        "positive_label": "income > 50K",
        "baseline": baseline,
        "mitigation": {
            "name": "per-group thresholds (race)",
            "target": "match overall validation positive rate",
            "validation_positive_rate": val_positive_rate,
            "thresholds": {"race": race_thresholds},
            "test": mitigated,
            "tradeoff": {
                "accuracy_change_pp": 100 * (mitigated["overall_accuracy"] - baseline["overall_accuracy"]),
                "race_demographic_parity_change": (
                    mitigated["race"]["demographic_parity_difference"]
                    - baseline["race"]["demographic_parity_difference"]
                ),
                "race_equalized_odds_change": (
                    mitigated["race"]["equalized_odds_difference"]
                    - baseline["race"]["equalized_odds_difference"]
                ),
            },
        },
        "definitions": {
            "positive_rate": "P(predicted > 50K | group)",
            "tpr": "P(predicted > 50K | actual > 50K, group)",
            "fpr": "P(predicted > 50K | actual <= 50K, group)",
            "demographic_parity_difference": "max positive_rate - min positive_rate over groups",
            "equalized_odds_difference": "max(max TPR - min TPR, max FPR - min FPR) over groups",
        },
    }

    with open(RESULTS_DIR / "fairness.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    table_rows = []
    for scenario_name, scenario in [("baseline", baseline), ("race_thresholds", mitigated)]:
        for attr in SENSITIVE:
            for group in scenario[attr]["groups"]:
                table_rows.append({
                    "scenario": scenario_name,
                    "attribute": attr,
                    "group": group["group"],
                    "n": group["n"],
                    "positives": group["positives"],
                    "accuracy": round(group["accuracy"], 4),
                    "positive_rate": round(group["positive_rate"], 4),
                    "tpr": round(group["tpr"], 4),
                    "fpr": round(group["fpr"], 4),
                })
    with open(RESULTS_DIR / "fairness_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)

    summary_rows = []
    for scenario_name, scenario in [("baseline", baseline), ("race_thresholds", mitigated)]:
        for attr in SENSITIVE:
            summary_rows.append({
                "scenario": scenario_name,
                "attribute": attr,
                "overall_accuracy": round(scenario["overall_accuracy"], 4),
                "demographic_parity_difference": round(scenario[attr]["demographic_parity_difference"], 4),
                "tpr_difference": round(scenario[attr]["tpr_difference"], 4),
                "fpr_difference": round(scenario[attr]["fpr_difference"], 4),
                "equalized_odds_difference": round(scenario[attr]["equalized_odds_difference"], 4),
            })
    with open(RESULTS_DIR / "fairness_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print("overall accuracy baseline:", round(baseline["overall_accuracy"], 4),
          "mitigated:", round(mitigated["overall_accuracy"], 4))
    for scenario_name, scenario in [("baseline", baseline), ("race_thresholds", mitigated)]:
        for attr in SENSITIVE:
            s = scenario[attr]
            print(scenario_name, attr, "DP", round(s["demographic_parity_difference"], 4),
                  "TPRdiff", round(s["tpr_difference"], 4), "FPRdiff", round(s["fpr_difference"], 4),
                  "EO", round(s["equalized_odds_difference"], 4))
    print("thresholds:", race_thresholds)
    print("saved results/fairness.json, fairness_table.csv, fairness_summary.csv")


if __name__ == "__main__":
    main()
