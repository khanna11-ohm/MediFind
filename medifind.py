"""
medifind.py
-----------
Core logic of the MediFind project (no user interface here).

Modules:
  1. SmartSearch      -> AI-based medicine search that tolerates spelling mistakes
                         (TF-IDF on character n-grams + cosine similarity)
  2. find_alternatives -> medicines with the same salt (generic) that are in stock
  3. stock_alerts      -> out-of-stock, low-stock and near-expiry medicines
  4. DemandPredictor   -> Machine Learning model that predicts next week's sales
                         and suggests how much to reorder
"""

import math
from datetime import date

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity

TODAY = date(2026, 12, 4)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(folder="data"):
    meds = pd.read_csv(f"{folder}/medicines.csv", parse_dates=["expiry_date"])
    sales = pd.read_csv(f"{folder}/sales.csv", parse_dates=["week_start"])
    return meds, sales


def stock_status(row):
    if row["stock"] == 0:
        return "Out of Stock"
    if row["stock"] <= row["reorder_level"]:
        return "Low Stock"
    return "Available"


# ---------------------------------------------------------------------------
# 1. Smart (fuzzy) search
# ---------------------------------------------------------------------------
class SmartSearch:
    """
    Converts every medicine's "name + salt" into a vector of character
    n-grams (pieces of 2-4 letters) using TF-IDF. The user's query is
    converted the same way and compared with cosine similarity.
    Because it works on small pieces of words, "paracitamol" still
    matches "Paracetamol" and "dolo" matches "Dolo 650".
    """

    def __init__(self, meds):
        self.meds = meds.reset_index(drop=True)
        text = (self.meds["name"] + " " + self.meds["salt"]).str.lower()
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self.matrix = self.vectorizer.fit_transform(text)

    def search(self, query, top_k=5, min_score=0.15):
        query = query.strip().lower()
        if not query:
            return self.meds.iloc[0:0].assign(match_score=[])
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel()

        # small bonus when the query appears exactly inside the name
        exact = self.meds["name"].str.lower().str.contains(query, regex=False)
        scores = scores + 0.3 * exact.values

        order = np.argsort(scores)[::-1][:top_k]
        result = self.meds.iloc[order].copy()
        result["match_score"] = np.clip(scores[order], 0, 1).round(2)
        return result[result["match_score"] >= min_score]


# ---------------------------------------------------------------------------
# 2. Alternatives with the same salt
# ---------------------------------------------------------------------------
def find_alternatives(meds, medicine_id):
    """Medicines with exactly the same salt that are currently in stock."""
    salt = meds.loc[meds["medicine_id"] == medicine_id, "salt"].iloc[0]
    alt = meds[(meds["salt"] == salt)
               & (meds["medicine_id"] != medicine_id)
               & (meds["stock"] > 0)]
    return alt.sort_values("price")


# ---------------------------------------------------------------------------
# 3. Stock and expiry alerts
# ---------------------------------------------------------------------------
def stock_alerts(meds, expiry_days=30):
    days_left = (meds["expiry_date"] - pd.Timestamp(TODAY)).dt.days
    return {
        "out_of_stock": meds[meds["stock"] == 0],
        "low_stock": meds[(meds["stock"] > 0) & (meds["stock"] <= meds["reorder_level"])],
        "near_expiry": meds[days_left <= expiry_days].assign(days_left=days_left),
    }


# ---------------------------------------------------------------------------
# 4. Machine Learning: demand prediction
# ---------------------------------------------------------------------------
FEATURES = ["lag_1", "lag_2", "lag_3", "rolling_mean_4", "week_sin", "week_cos"]


def make_features(sales):
    """
    Turns the weekly sales table into a supervised-learning table.
    For each week the model sees:
      lag_1, lag_2, lag_3  -> sales of the previous 1, 2, 3 weeks
      rolling_mean_4       -> average of the previous 4 weeks
      week_sin, week_cos   -> week of the year as a circle (captures season)
    Target: quantity_sold in the current week.
    """
    df = sales.sort_values(["medicine_id", "week_start"]).copy()
    g = df.groupby("medicine_id")["quantity_sold"]
    df["lag_1"] = g.shift(1)
    df["lag_2"] = g.shift(2)
    df["lag_3"] = g.shift(3)
    df["rolling_mean_4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)
    return df.dropna()


class DemandPredictor:
    def __init__(self):
        self.models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8,
                                                   random_state=42),
        }
        self.best_name = None
        self.best_model = None
        self.results = None

    def train(self, sales, test_weeks=8):
        """
        Time-based split: the last `test_weeks` weeks are kept for testing
        (we never let the model see the future while training).
        """
        data = make_features(sales)
        cutoff = data["week_start"].sort_values().unique()[-test_weeks]
        train, test = data[data["week_start"] < cutoff], data[data["week_start"] >= cutoff]

        rows = []
        # Baseline: "next week = last week" (no ML) for comparison
        rows.append({"Model": "Baseline (last week's sales)",
                     "MAE": mean_absolute_error(test["quantity_sold"], test["lag_1"]),
                     "R2": r2_score(test["quantity_sold"], test["lag_1"])})

        best_mae = math.inf
        for name, model in self.models.items():
            model.fit(train[FEATURES], train["quantity_sold"])
            pred = model.predict(test[FEATURES])
            mae = mean_absolute_error(test["quantity_sold"], pred)
            rows.append({"Model": name, "MAE": mae,
                         "R2": r2_score(test["quantity_sold"], pred)})
            if mae < best_mae:
                best_mae, self.best_name, self.best_model = mae, name, model

        self.results = pd.DataFrame(rows).round(3)
        self.train_size, self.test_size = len(train), len(test)
        return self.results

    def predict_next_week(self, sales, meds, cover_weeks=2):
        """
        Predicts next week's demand for every medicine and suggests a
        reorder quantity so the store has enough stock for `cover_weeks` weeks.
        """
        df = sales.sort_values(["medicine_id", "week_start"])
        rows = []
        for med_id, s in df.groupby("medicine_id"):
            q = s["quantity_sold"].values
            next_week = (s["week_start"].iloc[-1] + pd.Timedelta(weeks=1)).isocalendar()[1]
            x = pd.DataFrame([{
                "lag_1": q[-1], "lag_2": q[-2], "lag_3": q[-3],
                "rolling_mean_4": q[-4:].mean(),
                "week_sin": np.sin(2 * np.pi * next_week / 52),
                "week_cos": np.cos(2 * np.pi * next_week / 52),
            }])
            rows.append({"medicine_id": med_id,
                         "predicted_demand": max(0, round(float(self.best_model.predict(x)[0])))})

        out = meds.merge(pd.DataFrame(rows), on="medicine_id")
        out["reorder_qty"] = (out["predicted_demand"] * cover_weeks - out["stock"]).clip(lower=0)
        return out.sort_values("reorder_qty", ascending=False)


# Quick test when run directly: python medifind.py
if __name__ == "__main__":
    meds, sales = load_data()
    s = SmartSearch(meds)
    print(s.search("paracitamol")[["name", "salt", "stock", "match_score"]], "\n")
    p = DemandPredictor()
    print(p.train(sales), "\nBest model:", p.best_name, "\n")
    print(p.predict_next_week(sales, meds)[["name", "stock", "predicted_demand",
                                              "reorder_qty"]].head(10))
