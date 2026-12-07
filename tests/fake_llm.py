"""A scripted stand-in for the LLM, used to test the agent pipeline WITHOUT a model.

It returns hand-written (correct) Python scripts for the cleaning and modeling stages.
Optionally the first cleaning script is deliberately broken to exercise the debug loop.
"""

import prompts

CLEAN_OK = r'''
import os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = READ_HINT
df.columns = [str(c).strip() for c in df.columns]
rows_before, cols_before = len(df), df.shape[1]
missing_before = {c: int(v) for c, v in df.isna().sum().items()}
os.makedirs("output/figures", exist_ok=True)
for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].astype(str).str.strip()
df = df.replace(["?", "N/A", "NA", "na", "null", "none", "unknown", "-", "", "nan"], np.nan)
for c in df.columns:
    if df[c].dtype == object:
        num = pd.to_numeric(df[c].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
        if df[c].notna().sum() > 0 and num.notna().sum() >= 0.8 * df[c].notna().sum():
            df[c] = num
dups = int(df.duplicated().sum()); df = df.drop_duplicates()
df = df.dropna(subset=["Churn"])
df["Churn"] = df["Churn"].str.lower().map({"yes": "Yes", "no": "No"})
df = df.dropna(subset=["Churn"])
df["Gender"] = df["Gender"].str.lower().str[0].map({"m": "Male", "f": "Female"})
dropped = [c for c in df.columns if df[c].nunique() == len(df) and c != "Churn"]
df = df.drop(columns=dropped)
for c in df.columns:
    if pd.api.types.is_numeric_dtype(df[c]):
        df[c] = df[c].fillna(df[c].median())
        lo, hi = df[c].quantile([0.01, 0.99]); df[c] = df[c].clip(lo, hi)
    else:
        df[c] = df[c].fillna(df[c].mode().iloc[0])
df.to_csv("output/clean.csv", index=False)
df["Churn"].value_counts().plot(kind="bar"); plt.savefig("output/figures/eda_target_distribution.png", dpi=100); plt.close()
json.dump({"rows_before": rows_before, "rows_after": len(df), "cols_before": cols_before, "cols_after": df.shape[1],
  "duplicates_removed": dups, "missing_before": missing_before, "missing_after_total": int(df.isna().sum().sum()),
  "dropped_columns": dropped, "cleaning_steps": ["strip whitespace", "placeholders to NaN", "numeric conversion", "deduplicate", "impute", "clip outliers"],
  "target": "Churn", "target_distribution": {str(k): int(v) for k, v in df["Churn"].value_counts().items()}},
  open("output/eda.json", "w"))
print("clean done")
'''

MODEL_OK = r'''
import os, json, joblib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

df = pd.read_csv("output/clean.csv")
X = df.drop(columns=["Churn"]); y = LabelEncoder().fit_transform(df["Churn"])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
numc = X.select_dtypes("number").columns.tolist(); catc = [c for c in X.columns if c not in numc]
def prep():
    return ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), numc),
        ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), catc)])
models = {"LogisticRegression": LogisticRegression(max_iter=1000),
          "RandomForest": RandomForestClassifier(n_estimators=50, random_state=42)}
res, fitted = [], {}
for name, m in models.items():
    pipe = Pipeline([("prep", prep()), ("model", m)])
    cv = cross_val_score(pipe, Xtr, ytr, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="f1_macro")
    pipe.fit(Xtr, ytr); p = pipe.predict(Xte)
    res.append({"name": name, "cv_mean": float(cv.mean()), "cv_std": float(cv.std()),
                "test": {"accuracy": float(accuracy_score(yte, p)), "f1_macro": float(f1_score(yte, p, average="macro")),
                         "roc_auc": float(roc_auc_score(yte, pipe.predict_proba(Xte)[:, 1]))}, "error": None})
    fitted[name] = pipe
best = max(res, key=lambda r: r["cv_mean"])["name"]
os.makedirs("output/figures", exist_ok=True)
joblib.dump(fitted[best], "output/best_model.joblib")
plt.bar([r["name"] for r in res], [r["test"]["f1_macro"] for r in res]); plt.savefig("output/figures/model_comparison.png", dpi=100); plt.close()
json.dump({"task_type": "classification", "target": "Churn", "primary_metric": "f1_macro", "n_train": len(Xtr), "n_test": len(Xte),
           "models": res, "best_model": best, "feature_importance": []}, open("output/metrics.json", "w"))
print("model done", best)
'''

BROKEN = "import pandas as pd\ndf = undefined_variable\n"


def _read_hint(user: str) -> str:
    for line in user.splitlines():
        if line.startswith("1. Loads the data with exactly: df = "):
            return line.split("df = ", 1)[1]
    raise AssertionError("read hint not found in prompt")


def make_fake_ask(break_first_clean: bool = False, always_broken: bool = False):
    state = {"broke": False}

    def fake_ask(system: str, user: str) -> str:
        if system == prompts.PLANNER_SYSTEM:
            return ('```json\n{"target": "churn", "task_type": "classification", '
                    '"plan": ["EDA", "Clean", "Train", "Evaluate", "Report"]}\n```')
        if system == prompts.REPORT_SYSTEM:
            return ("Executive summary:\nThe best model reaches a solid F1 score.\nKey findings:\n"
                    "- Month-to-month contracts churn more.\nRecommendations:\n- Offer retention deals.\n"
                    "Limitations:\n- Synthetic data.")
        if always_broken:
            return "```python\nraise ValueError('always broken')\n```"

        is_debug = user.startswith("Your previous script")
        if "STAGE: data understanding" in user:
            if break_first_clean and not is_debug and not state["broke"]:
                state["broke"] = True
                return f"```python\n{BROKEN}```"
            return "```python\n" + CLEAN_OK.replace("READ_HINT", _read_hint(user)) + "\n```"
        if "STAGE: modeling" in user:
            return "```python\n" + MODEL_OK + "\n```"
        raise AssertionError("unexpected prompt")

    return fake_ask
