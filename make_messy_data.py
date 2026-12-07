"""Generate a deliberately messy customer-churn CSV for demos:

    python make_messy_data.py        ->  data/messy_churn.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd


def main(n: int = 1500, seed: int = 42):
    rng = np.random.default_rng(seed)

    tenure = rng.integers(1, 72, n)
    monthly = rng.normal(65, 25, n).clip(18, 120).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.35, 0.45, 0.20])
    calls = rng.poisson(1.5, n)
    age = rng.integers(18, 80, n).astype(object)
    total = (tenure * monthly).round(2).astype(object)

    logit = (
        -1.0
        - 0.04 * tenure
        + 0.02 * monthly
        + 0.35 * calls
        + np.where(contract == "Month-to-month", 1.0, -0.6)
        + np.where(internet == "Fiber optic", 0.4, 0.0)
    )
    churn = rng.random(n) < 1 / (1 + np.exp(-logit))

    df = pd.DataFrame(
        {
            "CustomerID": [f"C{i:05d}" for i in range(n)],
            "Gender": rng.choice(["Male", "male", "M", "Female", "FEMALE", "f", " Female "], n),
            "Age": age,
            "Tenure": tenure,
            "MonthlyCharges": monthly.astype(object),
            "TotalCharges": total,
            "Contract": contract,
            "InternetService": internet,
            "SupportCalls": calls,
            "Churn": np.where(churn, "Yes", "No"),
        }
    )

    # ---- make it messy
    idx = lambda frac: rng.choice(n, int(n * frac), replace=False)  # noqa: E731
    df.loc[idx(0.08), "Age"] = np.nan
    df.loc[idx(0.02), "Age"] = "unknown"
    cash = idx(0.30)
    df.loc[cash, "MonthlyCharges"] = df.loc[cash, "MonthlyCharges"].map(lambda v: f"${v}")
    df.loc[idx(0.01), "TotalCharges"] = " "
    df.loc[idx(0.03), "TotalCharges"] = np.nan
    df.loc[idx(0.01), "InternetService"] = "?"
    df.loc[idx(0.02), "Contract"] = df["Contract"] + " "
    df.loc[idx(0.05), "Churn"] = df["Churn"].str.lower()
    df.loc[idx(0.004), "MonthlyCharges"] = 9999
    df.loc[idx(0.02), "SupportCalls"] = np.nan
    df = pd.concat([df, df.sample(int(n * 0.05), random_state=seed)], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    out = Path("data")
    out.mkdir(exist_ok=True)
    df.to_csv(out / "messy_churn.csv", index=False)
    print(f"Wrote {out / 'messy_churn.csv'}  ({len(df)} rows)")


if __name__ == "__main__":
    main()
