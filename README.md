# Employee Sentiment Analysis

Analysis of an unlabeled dataset of employee emails to assess **sentiment** and
**engagement**. The project labels every message's sentiment, explores the data,
computes monthly sentiment scores per employee, ranks employees, flags flight
risks, and builds a linear-regression model of sentiment trends.

> **Dataset:** `data/test.csv` — Enron employee emails with columns
> `Subject`, `body`, `date`, `from` (2,191 messages, 10 employees, Jan 2010 – Dec 2011).

---

## Results Summary

### Top 3 Positive Employees (overall score across all months)
1. `lydia.delgado@enron.com`
2. `john.arnold@enron.com`
3. `sally.beck@enron.com`

### Top 3 Negative Employees (overall score across all months)
1. `patti.thompson@enron.com`
2. `kayne.coulter@enron.com`
3. `rhonda.denton@enron.com`

> Per-month top-3 positive/negative lists are in `outputs/rankings.csv`.

### Flight Risks (4+ negative emails in any rolling 30-day window)
| Employee | Max negatives in 30 days |
|---|---|
| bobette.riner@ipgdirect.com | 6 |
| lydia.delgado@enron.com | 6 |
| eric.bass@enron.com | 5 |
| rhonda.denton@enron.com | 5 |
| johnny.palmer@enron.com | 5 |
| sally.beck@enron.com | 5 |
| don.baughman@enron.com | 4 |
| john.arnold@enron.com | 4 |
| patti.thompson@enron.com | 4 |

> Full detail in `outputs/flight_risks.csv`. The rule is applied literally and is
> intentionally **sensitive**; in practice HR should prioritise the highest-intensity
> and most-recent cases (see notebook §6 observations).

### Key Insights & Recommendations
- Corporate email skews **positive (~57%)**; the ~12% **Negative** messages are the
  actionable signal for retention.
- Negative sentiment **clusters in specific employee-months** (visible in the monthly
  score heatmap), giving HR concrete periods to review.
- The linear model (R² ≈ 0.47) shows monthly score is driven largely by **message
  volume**, so a per-message *average* score is recommended alongside the sum to
  separate engagement volume from positivity.
- **Recommendation:** review the high-intensity flight risks first, track the monthly
  heatmap as a rolling engagement dashboard, and add a normalised sentiment score.

---

## Project Structure

```
.
├── employee_sentiment_analysis.ipynb   # MAIN deliverable — full narrated analysis
├── src/
│   └── pipeline.py                      # Same pipeline as a runnable script
├── data/
│   └── test.csv                         # Input dataset
├── outputs/                             # Generated CSVs / metrics
│   ├── labeled_messages.csv             #   original data + sentiment label
│   ├── monthly_scores.csv               #   per employee, per month score
│   ├── rankings.csv                     #   top-3 positive/negative per month
│   ├── flight_risks.csv                 #   flagged employees
│   └── regression_metrics.txt           #   model evaluation
├── visualization/                       # All charts (PNG)
│   ├── 01_sentiment_distribution.png
│   ├── 02_messages_per_employee.png
│   ├── 03_volume_over_time.png
│   ├── 04_sentiment_trend.png
│   ├── 05_length_by_sentiment.png
│   ├── 06_polarity_distribution.png
│   ├── 07_monthly_score_heatmap.png
│   ├── 08_flight_risk.png
│   ├── 09_regression_pred_vs_actual.png
│   └── 10_regression_coefficients.png
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup

Requires **Python 3.9+**.

```bash
# 1. (optional) create a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. download the corpora TextBlob needs (one-time)
python -m textblob.download_corpora
```

---

## Usage

### Option A — Run the notebook (main deliverable)
Open `employee_sentiment_analysis.ipynb` in Jupyter and run all cells:

```bash
jupyter notebook employee_sentiment_analysis.ipynb
```

The notebook is fully narrated: each section has a title, explanatory commentary and
observations, and produces the charts inline while also saving them to `visualization/`.

### Option B — Run the pipeline script (reproduces everything headlessly)
```bash
python src/pipeline.py
```
This regenerates all files in `outputs/` and `visualization/` from the raw data.

---

## Methodology

| Task | Approach |
|---|---|
| **1. Sentiment labeling** | **TextBlob** polarity in `[-1, 1]`; label = Positive (`>0.05`), Negative (`<-0.05`), Neutral otherwise. Rule-based → reproducible, no API key. |
| **2. EDA** | Structure/missing-value checks, sentiment distribution, per-employee volume, time trends, length-by-sentiment, polarity distribution. |
| **3. Monthly score** | Per message: Positive `+1`, Negative `-1`, Neutral `0`. Summed per `(employee, calendar month)`, so the score resets each month. |
| **4. Ranking** | Per month: top-3 highest (positive) and top-3 lowest (negative) scores; ties broken alphabetically by employee. |
| **5. Flight risk** | Employee flagged if **≥4 Negative emails fall within any rolling 30-day window** (true day-based window, independent of calendar months). |
| **6. Regression** | `LinearRegression` predicting monthly score from activity features (message count, avg/total word count, avg char count, avg subjectivity); 80/20 train/test split; evaluated with R², MAE, RMSE. |

### Assumptions
- The email `Subject` is combined with the `body` for sentiment (subjects carry tone).
- The neutral band (`±0.05`) prevents force-classifying near-zero, operational emails.
- The flight-risk rule is implemented exactly as stated; its sensitivity is discussed
  in the notebook rather than tuned away.

---

## Reproducibility
Every result above is produced deterministically from `data/test.csv` by either the
notebook or `src/pipeline.py` (fixed `random_state=42` for the train/test split).
No external services or credentials are required.
