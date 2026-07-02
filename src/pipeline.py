"""
Employee Sentiment Analysis - end-to-end pipeline
=================================================
This module implements every task of the assessment as importable, testable
functions. The Jupyter notebook (employee_sentiment_analysis.ipynb) narrates
these same steps with commentary and observations; this file exists so the
whole pipeline can be reproduced with a single command:

    python src/pipeline.py

Outputs:
    outputs/labeled_messages.csv   - original data + sentiment label & polarity
    outputs/monthly_scores.csv     - per employee, per month sentiment score
    outputs/rankings.csv           - top-3 positive / negative employees per month
    outputs/flight_risks.csv       - employees flagged as flight risks
    outputs/regression_metrics.txt - linear regression evaluation
    visualization/*.png            - all charts used in the report
"""
from __future__ import annotations

import os
import warnings

import matplotlib
matplotlib.use("Agg")  # headless backend so charts render without a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from textblob import TextBlob

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="deep")

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "test.csv")
VIZ_DIR = os.path.join(ROOT, "visualization")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(VIZ_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# Thresholds used for TextBlob polarity -> sentiment label.
# TextBlob polarity is a float in [-1, 1]. We treat a small band around 0 as
# Neutral so that mildly-worded operational emails are not force-classified.
POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05

# Flight-risk rule from the brief: 4+ negative emails within any rolling 30 days.
FLIGHT_RISK_NEG_COUNT = 4
FLIGHT_RISK_WINDOW_DAYS = 30


# --------------------------------------------------------------------------- #
# Task 0: Load & clean
# --------------------------------------------------------------------------- #
def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"from": "employee"})
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).reset_index(drop=True)
    df["body"] = df["body"].fillna("").astype(str)
    df["subject"] = df["subject"].fillna("").astype(str)
    # Combine subject + body: subjects carry sentiment too ("Great job!").
    df["text"] = (df["subject"] + ". " + df["body"]).str.strip()
    df["month"] = df["date"].dt.to_period("M")
    df["word_count"] = df["text"].str.split().apply(len)
    df["char_count"] = df["text"].str.len()
    return df


# --------------------------------------------------------------------------- #
# Task 1: Sentiment labeling (TextBlob)
# --------------------------------------------------------------------------- #
def label_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """Add polarity, subjectivity and a Positive/Negative/Neutral label."""
    polarity, subjectivity = [], []
    for text in df["text"]:
        blob = TextBlob(text)
        polarity.append(blob.sentiment.polarity)
        subjectivity.append(blob.sentiment.subjectivity)
    df["polarity"] = polarity
    df["subjectivity"] = subjectivity

    def to_label(p: float) -> str:
        if p > POS_THRESHOLD:
            return "Positive"
        if p < NEG_THRESHOLD:
            return "Negative"
        return "Neutral"

    df["sentiment"] = df["polarity"].apply(to_label)
    # Numeric score per message used for aggregation in Task 3.
    df["score"] = df["sentiment"].map({"Positive": 1, "Negative": -1, "Neutral": 0})
    return df


# --------------------------------------------------------------------------- #
# Task 2: EDA visualizations
# --------------------------------------------------------------------------- #
def run_eda(df: pd.DataFrame) -> dict:
    summary = {
        "records": len(df),
        "employees": df["employee"].nunique(),
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "sentiment_distribution": df["sentiment"].value_counts().to_dict(),
    }

    # 1. Sentiment distribution
    plt.figure(figsize=(7, 5))
    order = ["Positive", "Neutral", "Negative"]
    ax = sns.countplot(data=df, x="sentiment", order=order,
                       palette=["#2ca02c", "#7f7f7f", "#d62728"])
    ax.set_title("Overall Sentiment Distribution")
    ax.set_xlabel("Sentiment"); ax.set_ylabel("Number of messages")
    for c in ax.containers:
        ax.bar_label(c)
    plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "01_sentiment_distribution.png"), dpi=120); plt.close()

    # 2. Messages per employee
    plt.figure(figsize=(9, 5))
    counts = df["employee"].value_counts()
    ax = sns.barplot(x=counts.values, y=counts.index, palette="viridis")
    ax.set_title("Message Volume per Employee")
    ax.set_xlabel("Number of messages"); ax.set_ylabel("")
    plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "02_messages_per_employee.png"), dpi=120); plt.close()

    # 3. Messages over time (monthly volume)
    monthly_vol = df.groupby(df["date"].dt.to_period("M")).size()
    plt.figure(figsize=(11, 5))
    monthly_vol.index = monthly_vol.index.astype(str)
    ax = monthly_vol.plot(marker="o")
    ax.set_title("Message Volume Over Time")
    ax.set_xlabel("Month"); ax.set_ylabel("Number of messages")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "03_volume_over_time.png"), dpi=120); plt.close()

    # 4. Sentiment trend over time (share of each label per month)
    trend = (df.groupby([df["date"].dt.to_period("M"), "sentiment"]).size()
               .unstack(fill_value=0))
    trend.index = trend.index.astype(str)
    plt.figure(figsize=(11, 5))
    ax = trend[["Positive", "Neutral", "Negative"]].plot(
        ax=plt.gca(), color=["#2ca02c", "#7f7f7f", "#d62728"], marker="o")
    ax.set_title("Monthly Sentiment Trend")
    ax.set_xlabel("Month"); ax.set_ylabel("Number of messages")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "04_sentiment_trend.png"), dpi=120); plt.close()

    # 5. Message length distribution by sentiment
    plt.figure(figsize=(8, 5))
    ax = sns.boxplot(data=df[df["word_count"] < df["word_count"].quantile(0.95)],
                     x="sentiment", y="word_count", order=order,
                     palette=["#2ca02c", "#7f7f7f", "#d62728"])
    ax.set_title("Message Length by Sentiment (<95th pct)")
    ax.set_xlabel("Sentiment"); ax.set_ylabel("Word count")
    plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "05_length_by_sentiment.png"), dpi=120); plt.close()

    # 6. Polarity distribution
    plt.figure(figsize=(8, 5))
    ax = sns.histplot(df["polarity"], bins=40, kde=True, color="#1f77b4")
    ax.axvline(POS_THRESHOLD, color="green", ls="--", label="Positive threshold")
    ax.axvline(NEG_THRESHOLD, color="red", ls="--", label="Negative threshold")
    ax.set_title("Distribution of TextBlob Polarity Scores")
    ax.set_xlabel("Polarity"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "06_polarity_distribution.png"), dpi=120); plt.close()

    return summary


# --------------------------------------------------------------------------- #
# Task 3: Monthly employee score
# --------------------------------------------------------------------------- #
def monthly_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Sum message scores per employee per calendar month (resets each month)."""
    grp = (df.groupby(["employee", "month"])
             .agg(score=("score", "sum"),
                  messages=("score", "size"),
                  positive=("sentiment", lambda s: (s == "Positive").sum()),
                  negative=("sentiment", lambda s: (s == "Negative").sum()),
                  neutral=("sentiment", lambda s: (s == "Neutral").sum()))
             .reset_index())
    grp["month"] = grp["month"].astype(str)

    # Heatmap of monthly scores.
    pivot = grp.pivot(index="employee", columns="month", values="score").fillna(0)
    plt.figure(figsize=(14, 6))
    ax = sns.heatmap(pivot, cmap="RdYlGn", center=0, annot=True, fmt=".0f",
                     linewidths=0.5, cbar_kws={"label": "Monthly sentiment score"})
    ax.set_title("Monthly Sentiment Score by Employee")
    ax.set_xlabel("Month"); ax.set_ylabel("")
    plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "07_monthly_score_heatmap.png"), dpi=120); plt.close()
    return grp


# --------------------------------------------------------------------------- #
# Task 4: Employee ranking
# --------------------------------------------------------------------------- #
def rank_employees(scores: pd.DataFrame) -> pd.DataFrame:
    """Top-3 positive and top-3 negative employees per month.

    Sort by score (desc for positive, asc for negative) then employee name
    alphabetically to break ties, as required by the brief.
    """
    rows = []
    for month, g in scores.groupby("month"):
        top_pos = g.sort_values(["score", "employee"], ascending=[False, True]).head(3)
        for rank, (_, r) in enumerate(top_pos.iterrows(), 1):
            rows.append({"month": month, "list": "Top Positive", "rank": rank,
                         "employee": r["employee"], "score": r["score"]})
        top_neg = g.sort_values(["score", "employee"], ascending=[True, True]).head(3)
        for rank, (_, r) in enumerate(top_neg.iterrows(), 1):
            rows.append({"month": month, "list": "Top Negative", "rank": rank,
                         "employee": r["employee"], "score": r["score"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Task 5: Flight-risk identification (rolling 30-day window)
# --------------------------------------------------------------------------- #
def flight_risks(df: pd.DataFrame) -> pd.DataFrame:
    """Flag any employee with >=4 negative emails within any rolling 30-day window.

    The window is a true rolling count of days (independent of calendar months):
    for each negative email we count how many negative emails (including itself)
    fall in the [date-29d, date] window; if any window reaches 4 the employee is
    flagged.
    """
    neg = df[df["sentiment"] == "Negative"].copy()
    flagged = []
    for emp, g in neg.groupby("employee"):
        g = g.sort_values("date")
        dates = g["date"].reset_index(drop=True)
        max_in_window = 0
        first_date = None
        for i in range(len(dates)):
            window_start = dates[i] - pd.Timedelta(days=FLIGHT_RISK_WINDOW_DAYS - 1)
            in_window = ((dates >= window_start) & (dates <= dates[i])).sum()
            if in_window > max_in_window:
                max_in_window = in_window
            if in_window >= FLIGHT_RISK_NEG_COUNT and first_date is None:
                first_date = dates[max(0, i - FLIGHT_RISK_NEG_COUNT + 1)]
        if max_in_window >= FLIGHT_RISK_NEG_COUNT:
            flagged.append({"employee": emp,
                            "max_negatives_in_30d": int(max_in_window),
                            "total_negatives": len(g),
                            "first_flagged_date": first_date})
    result = pd.DataFrame(flagged).sort_values("max_negatives_in_30d", ascending=False)

    if not result.empty:
        plt.figure(figsize=(9, 5))
        ax = sns.barplot(data=result, x="max_negatives_in_30d", y="employee",
                         palette="Reds_r")
        ax.axvline(FLIGHT_RISK_NEG_COUNT - 0.5, color="black", ls="--",
                   label=f"Risk threshold ({FLIGHT_RISK_NEG_COUNT})")
        ax.set_title("Flight Risk: Max Negative Emails in any 30-day Window")
        ax.set_xlabel("Max negatives in 30 days"); ax.set_ylabel(""); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "08_flight_risk.png"), dpi=120); plt.close()
    return result


# --------------------------------------------------------------------------- #
# Task 6: Linear regression on monthly sentiment score
# --------------------------------------------------------------------------- #
def build_regression(df: pd.DataFrame, scores: pd.DataFrame) -> dict:
    """Predict an employee's monthly sentiment score from message-activity features."""
    feats = (df.groupby(["employee", "month"])
               .agg(msg_count=("text", "size"),
                    avg_word_count=("word_count", "mean"),
                    total_words=("word_count", "sum"),
                    avg_char_count=("char_count", "mean"),
                    avg_subjectivity=("subjectivity", "mean"))
               .reset_index())
    feats["month"] = feats["month"].astype(str)
    data = feats.merge(scores[["employee", "month", "score"]],
                       on=["employee", "month"])

    feature_cols = ["msg_count", "avg_word_count", "total_words",
                    "avg_char_count", "avg_subjectivity"]
    X = data[feature_cols]
    y = data["score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "coefficients": dict(zip(feature_cols, model.coef_.round(4))),
        "intercept": float(model.intercept_),
        "n_train": len(X_train), "n_test": len(X_test),
    }

    # Predicted vs actual
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, edgecolor="k")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.title(f"Linear Regression: Predicted vs Actual (R2={metrics['r2']:.3f})")
    plt.xlabel("Actual monthly score"); plt.ylabel("Predicted monthly score")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(VIZ_DIR, "09_regression_pred_vs_actual.png"), dpi=120); plt.close()

    # Coefficient importance
    plt.figure(figsize=(8, 5))
    coef = pd.Series(model.coef_, index=feature_cols).sort_values()
    ax = coef.plot(kind="barh", color=["#d62728" if v < 0 else "#2ca02c" for v in coef])
    ax.set_title("Linear Regression Coefficients")
    ax.set_xlabel("Coefficient value")
    plt.tight_layout(); plt.savefig(os.path.join(VIZ_DIR, "10_regression_coefficients.png"), dpi=120); plt.close()
    return metrics


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def main() -> None:
    print("Loading data ...")
    df = load_data()
    print(f"  {len(df)} messages, {df['employee'].nunique()} employees")

    print("Labeling sentiment (TextBlob) ...")
    df = label_sentiment(df)
    df.to_csv(os.path.join(OUT_DIR, "labeled_messages.csv"), index=False)
    print("  ", df["sentiment"].value_counts().to_dict())

    print("Running EDA ...")
    run_eda(df)

    print("Computing monthly scores ...")
    scores = monthly_scores(df)
    scores.to_csv(os.path.join(OUT_DIR, "monthly_scores.csv"), index=False)

    print("Ranking employees ...")
    ranks = rank_employees(scores)
    ranks.to_csv(os.path.join(OUT_DIR, "rankings.csv"), index=False)

    print("Identifying flight risks ...")
    risks = flight_risks(df)
    risks.to_csv(os.path.join(OUT_DIR, "flight_risks.csv"), index=False)
    print("  flight risks:", risks["employee"].tolist() if not risks.empty else "none")

    print("Building regression model ...")
    metrics = build_regression(df, scores)
    with open(os.path.join(OUT_DIR, "regression_metrics.txt"), "w") as f:
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
    print(f"  R2={metrics['r2']:.3f}  MAE={metrics['mae']:.3f}  RMSE={metrics['rmse']:.3f}")

    # Convenience summary for the README.
    latest_month = scores["month"].max()
    overall = (scores.groupby("employee")["score"].sum()
                     .sort_values(ascending=False))
    print("\n=== SUMMARY (overall score across all months) ===")
    print("Top 3 positive:", list(overall.head(3).index))
    print("Top 3 negative:", list(overall.tail(3).index))
    print("Done. See outputs/ and visualization/.")


if __name__ == "__main__":
    main()
