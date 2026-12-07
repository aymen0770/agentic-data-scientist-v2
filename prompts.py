"""All prompt templates. Placeholders look like <<NAME>> and are filled with fill()."""


def fill(template: str, **kwargs) -> str:
    for key, value in kwargs.items():
        template = template.replace(f"<<{key}>>", str(value))
    return template


# --------------------------------------------------------------------------- planner
PLANNER_SYSTEM = (
    "You are a senior data scientist planning an analysis. "
    "Reply with a single JSON object and nothing else."
)

PLANNER_USER = """Objective: <<OBJECTIVE>>

Dataset profile:
<<PROFILE>>

Return a JSON object with exactly these keys:
"target": the exact column name to predict (must be one of the dataset columns),
"task_type": "classification" or "regression",
"plan": a list of 5 to 8 short strings describing the analysis steps (EDA, cleaning, modeling, evaluation).
"""

# --------------------------------------------------------------------------- coder
CODER_SYSTEM = """You are an expert Python data scientist who writes robust, runnable code.
Rules:
- Output exactly ONE complete, self-contained Python script inside a single ```python code block. No explanations.
- Allowed libraries only: pandas, numpy, scipy, scikit-learn, xgboost, matplotlib, seaborn, joblib, json, os.
- The script runs headless in a sandbox without internet: call matplotlib.use("Agg") before importing pyplot, never call plt.show(), never use input().
- Use only RELATIVE paths (the current working directory is the project folder).
- No placeholders, no TODOs. Handle edge cases defensively (missing columns, constant columns, rare classes).
- Everything written to JSON must be JSON-serializable: convert numpy types to Python int/float/str and replace NaN with None."""

CLEAN_USER = """STAGE: data understanding + cleaning.

Objective: <<OBJECTIVE>>
Task type: <<TASK>>
Target column: "<<TARGET>>" (after stripping whitespace from column names)

Analysis plan:
<<PLAN>>

Dataset profile (raw, messy):
<<PROFILE>>

Write ONE Python script that:
1. Loads the data with exactly: df = <<READ_HINT>>
2. Strips whitespace from column names. Runs EDA BEFORE cleaning: shape, missing values per column, duplicate rows, target distribution.
3. Cleans the data:
   - strip whitespace in string cells; unify obvious spelling/case variants of the same category (e.g. lower-case then map)
   - replace placeholders ('?', 'N/A', 'NA', 'na', 'null', 'none', 'unknown', '-', '') with NaN
   - convert numeric-looking text columns to numbers (remove currency symbols and thousands separators)
   - drop exact duplicate rows
   - drop rows where the target is missing
   - drop identifier-like columns (every value unique, e.g. IDs) and columns with more than 60% missing values (never drop the target)
   - impute remaining missing values: median for numeric, mode for categorical
   - clip numeric outliers (excluding the target) to the 1st and 99th percentiles
4. Saves outputs (create folders with os.makedirs("output/figures", exist_ok=True)):
   - output/clean.csv   (cleaned dataframe, index=False, must contain the target column)
   - output/eda.json    with keys: rows_before, rows_after, cols_before, cols_after, duplicates_removed,
                        missing_before (dict column->count), missing_after_total, dropped_columns (list),
                        cleaning_steps (list of short strings describing what you actually did),
                        target, target_distribution (dict label->count)
   - figures as PNG (dpi=100, plt.close() after saving) whose file names START WITH "eda_":
        eda_target_distribution.png, eda_missing_values.png (only if there were missing values),
        eda_correlation.png (numeric columns, only if there are at least 2), eda_histograms.png (up to 6 numeric columns)
5. Prints a short summary of what was done.
"""

MODEL_USER = """STAGE: modeling + evaluation.

Objective: <<OBJECTIVE>>
Task type: <<TASK>>
Target column: "<<TARGET>>"

Analysis plan:
<<PLAN>>

The cleaned data is in output/clean.csv (it contains the target column). Write ONE Python script that:
1. Loads df = pd.read_csv("output/clean.csv"); splits X (all columns except the target) and y. Drops from X any object column whose values are all unique.
2. If classification and y is not numeric (or not 0..k-1), encode it with LabelEncoder and keep the class names.
   Split 80/20 with train_test_split(random_state=42); use stratify=y for classification when every class has at least 2 samples.
3. Builds ONE preprocessing ColumnTransformer: numeric columns -> SimpleImputer(strategy="median") + StandardScaler;
   categorical columns -> SimpleImputer(strategy="most_frequent") + OneHotEncoder(handle_unknown="ignore", sparse_output=False).
4. Trains these models, each inside Pipeline([("prep", preprocessor), ("model", model)]), each wrapped in try/except so one failure does not stop the others:
   - classification: LogisticRegression(max_iter=1000), RandomForestClassifier(n_estimators=200, random_state=42),
     GradientBoostingClassifier(random_state=42), XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1)
   - regression: Ridge(), RandomForestRegressor(n_estimators=200, random_state=42),
     GradientBoostingRegressor(random_state=42), XGBRegressor(random_state=42, n_jobs=1)
5. For each model: 5-fold cross-validation on the TRAIN set (StratifiedKFold(shuffle=True, random_state=42) for classification, KFold otherwise)
   with primary metric f1_macro (classification) or r2 (regression); then fit on the train set and evaluate on the TEST set:
   - classification: accuracy, precision_macro, recall_macro, f1_macro, and roc_auc (use predict_proba; binary -> column 1; multiclass -> multi_class="ovr"; if it fails use None)
   - regression: r2, rmse, mae
6. The best model is the one with the highest cross-validation mean of the primary metric.
7. Saves outputs (os.makedirs("output/figures", exist_ok=True)):
   - output/best_model.joblib  (best fitted pipeline, via joblib.dump)
   - output/metrics.json with keys: task_type, target, primary_metric, n_train, n_test,
       models (list of objects: name, cv_mean, cv_std, test (dict metric->float or None), error (string or null)),
       best_model (name), feature_importance (list of up to 15 objects: feature, importance; use get_feature_names_out() on the fitted
       preprocessor and feature_importances_ or abs(coef_); if unavailable use an empty list)
   - figures as PNG (dpi=100, plt.close() after saving) whose file names START WITH "model_":
        model_comparison.png (bar chart of the test primary metric per model),
        model_confusion_matrix.png (classification, best model) OR model_predicted_vs_actual.png (regression, best model),
        model_feature_importance.png (if feature importance is available)
8. Prints a table of the results.
"""

DEBUG_USER = """Your previous script for the "<<STAGE>>" stage failed.

--- TASK REQUIREMENTS (unchanged) ---
<<REQUIREMENTS>>

--- PREVIOUS SCRIPT ---
```python
<<CODE>>
```

--- ERROR / PROBLEM ---
<<ERROR>>

Diagnose the root cause, then return the COMPLETE corrected script (not a diff) in a single ```python block.
Keep every required output; do not simplify the task to dodge the error."""

# --------------------------------------------------------------------------- report
REPORT_SYSTEM = (
    "You are a data science consultant writing a concise report section for a non-technical manager. "
    "Plain text only: no markdown symbols except '- ' for bullets."
)

REPORT_USER = """Objective: <<OBJECTIVE>>

Data cleaning / EDA summary (JSON):
<<EDA>>

Model results (JSON):
<<METRICS>>

Write these four sections. Put each section title on its own line ending with a colon:
Executive summary: (one paragraph, max 120 words)
Key findings: (3-5 bullets that cite the actual numbers)
Recommendations: (3 bullets)
Limitations: (2 bullets)
"""
