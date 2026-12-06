"""Cure-propensity model: which 30-days-past-due accounts will pay and return to current next month?

Uses the modelling base from pipeline_spark.py. Time-based split (train on earlier months,
test on the latest months) to mimic how the model would be used in production.
Outputs output/model_metrics.csv, output/feature_importance.csv and output/treatment_list.csv
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("output/model_base.csv").sort_values("month")
num = ["credit_score", "tenure_months", "credit_limit", "balance", "min_due",
       "amount_paid", "paid_ratio", "months_delinquent_l6"]
cat = ["product", "region"]
months = sorted(df["month"].unique())
cut = months[-4]
train, test = df[df.month < cut], df[df.month >= cut]
Xtr, ytr, Xte, yte = train[num + cat], train["cured"], test[num + cat], test["cured"]

pre = ColumnTransformer([("num", StandardScaler(), num),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
models = {
    "logistic_regression": Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=1000))]),
    "gradient_boosting": Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(max_depth=4, random_state=0))]),
}
rows = []
for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict_proba(Xte)[:, 1]
    rows.append({"model": name, "roc_auc": round(roc_auc_score(yte, p), 3),
                 "pr_auc": round(average_precision_score(yte, p), 3),
                 "brier": round(brier_score_loss(yte, p), 3),
                 "train_rows": len(train), "test_rows": len(test), "base_cure_rate": round(yte.mean(), 3)})
metrics = pd.DataFrame(rows)
metrics.to_csv("output/model_metrics.csv", index=False)
print(metrics.to_string(index=False))

best = models["gradient_boosting"]
imp = permutation_importance(best, Xte, yte, n_repeats=5, random_state=0, scoring="roc_auc")
fi = pd.DataFrame({"feature": num + cat, "auc_drop": imp.importances_mean.round(4)}).sort_values("auc_drop", ascending=False)
fi.to_csv("output/feature_importance.csv", index=False)
print(fi.to_string(index=False))

# Business use: rank latest-month 30 DPD accounts so agents call the least likely to self-cure first.
latest = test[test.month == test.month.max()].copy()
latest["p_cure"] = best.predict_proba(latest[num + cat])[:, 1]
latest["decile"] = pd.qcut(latest["p_cure"].rank(method="first"), 10, labels=list(range(1, 11)))
lift = latest.groupby("decile", observed=True).agg(accounts=("cured", "size"), actual_cure_rate=("cured", "mean"),
                                                   avg_balance=("balance", "mean")).round(3)
lift.to_csv("output/cure_deciles.csv")
latest.sort_values("p_cure")[["account_id", "product", "balance", "p_cure"]].round(3).to_csv("output/treatment_list.csv", index=False)
print(lift.to_string())
