"""
NVDA Next-Day Direction Predictor

Trains a RandomForestClassifier to estimate whether NVIDIA (NVDA)
will close higher on the next trading day.

Educational use only. This is not financial advice.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


DEFAULT_TICKER = "NVDA"
DEFAULT_START_DATE = "2018-01-01"
OUTPUT_DIR = Path("results")

FEATURES = [
    "Return_1d",
    "Return_2d",
    "Return_5d",
    "Return_10d",
    "Close_vs_SMA_5",
    "Close_vs_SMA_10",
    "Close_vs_SMA_20",
    "Volatility_5",
    "Volatility_10",
    "Volatility_20",
    "Volume_Change",
    "Volume_vs_Avg",
    "Day_Of_Week",
]


def download_data(
    ticker: str,
    start_date: str,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Download adjusted OHLCV data and normalize yfinance columns."""
    print(f"Downloading data for {ticker}...")

    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=True,
    )

    if data.empty:
        raise RuntimeError(
            f"No data was returned for {ticker}. "
            "Check the ticker symbol, dates, and internet connection."
        )

    # Recent yfinance versions can return MultiIndex columns even for one ticker.
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = ["Open", "High", "Low", "Close", "Volume"]
    missing = [column for column in required_columns if column not in data.columns]

    if missing:
        raise RuntimeError(f"Downloaded data is missing columns: {missing}")

    return data[required_columns].copy()


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create lagged market features using only information known that day."""
    frame = data.copy()

    frame["Return_1d"] = frame["Close"].pct_change()
    frame["Return_2d"] = frame["Close"].pct_change(2)
    frame["Return_5d"] = frame["Close"].pct_change(5)
    frame["Return_10d"] = frame["Close"].pct_change(10)

    for window in (5, 10, 20):
        frame[f"SMA_{window}"] = frame["Close"].rolling(window).mean()
        frame[f"Close_vs_SMA_{window}"] = (
            frame["Close"] / frame[f"SMA_{window}"] - 1
        )
        frame[f"Volatility_{window}"] = (
            frame["Return_1d"].rolling(window).std()
        )

    frame["Volume_Change"] = frame["Volume"].pct_change()
    frame["Volume_SMA_5"] = frame["Volume"].rolling(5).mean()
    frame["Volume_vs_Avg"] = frame["Volume"] / frame["Volume_SMA_5"] - 1
    frame["Day_Of_Week"] = frame.index.dayofweek

    # The target belongs to tomorrow, so it must not be used as a feature.
    frame["Tomorrow_Close"] = frame["Close"].shift(-1)
    frame["Target"] = np.where(
        frame["Tomorrow_Close"].notna(),
        (frame["Tomorrow_Close"] > frame["Close"]).astype(int),
        np.nan,
    )

    return frame


def split_time_ordered(
    model_data: pd.DataFrame,
    train_fraction: float = 0.80,
):
    """Split chronologically: train on older observations, test on newer ones."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    split_index = int(len(model_data) * train_fraction)

    if split_index == 0 or split_index == len(model_data):
        raise ValueError("Not enough rows for the requested train/test split.")

    train = model_data.iloc[:split_index]
    test = model_data.iloc[split_index:]

    return train, test


def build_model() -> RandomForestClassifier:
    """Create the classifier."""
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_split=50,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )


def save_feature_importance(
    model: RandomForestClassifier,
    output_dir: Path,
) -> pd.DataFrame:
    """Save feature-importance values and chart."""
    importance = (
        pd.DataFrame(
            {
                "Feature": FEATURES,
                "Importance": model.feature_importances_,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    plt.figure(figsize=(10, 6))
    plt.barh(importance["Feature"], importance["Importance"])
    plt.gca().invert_yaxis()
    plt.title("NVDA Direction Model — Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=200)
    plt.close()

    return importance


def save_probability_chart(results: pd.DataFrame, output_dir: Path) -> None:
    """Save the model's predicted next-day up probability over the test period."""
    plt.figure(figsize=(12, 5))
    plt.plot(results["Date"], results["Probability_Up"])
    plt.axhline(0.5, linestyle="--")
    plt.title("NVDA Predicted Probability of Closing Higher Next Day")
    plt.xlabel("Date")
    plt.ylabel("Probability of Up")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(output_dir / "predicted_probability.png", dpi=200)
    plt.close()


def run(
    ticker: str = DEFAULT_TICKER,
    start_date: str = DEFAULT_START_DATE,
    end_date: str | None = None,
) -> None:
    """Run the complete pipeline."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    raw_data = download_data(ticker, start_date, end_date)
    featured_data = add_features(raw_data)

    # Preserve the newest row for a true next-session prediction.
    prediction_data = featured_data.dropna(subset=FEATURES).copy()

    # Training rows also need a known next-day result.
    model_data = prediction_data.dropna(
        subset=["Tomorrow_Close", "Target"]
    ).copy()
    model_data["Target"] = model_data["Target"].astype(int)

    if len(model_data) < 200:
        raise RuntimeError(
            "Too few usable observations. Choose an earlier start date."
        )

    train, test = split_time_ordered(model_data)

    X_train = train[FEATURES]
    y_train = train["Target"]
    X_test = test[FEATURES]
    y_test = test["Target"]

    print(f"\nTraining rows: {len(train)}")
    print(f"Testing rows: {len(test)}")

    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    model_accuracy = accuracy_score(y_test, predictions)
    baseline_predictions = np.ones(len(y_test), dtype=int)
    baseline_accuracy = accuracy_score(y_test, baseline_predictions)

    print(f"\nModel accuracy: {model_accuracy:.2%}")
    print(f"Always-up baseline: {baseline_accuracy:.2%}")
    print(
        f"Improvement over baseline: "
        f"{(model_accuracy - baseline_accuracy) * 100:.2f} percentage points"
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Down", "Up"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    results = pd.DataFrame(
        {
            "Date": test.index,
            "Actual": y_test.to_numpy(),
            "Prediction": predictions,
            "Probability_Up": probabilities,
        }
    )
    results["Actual_Label"] = results["Actual"].map({0: "Down", 1: "Up"})
    results["Prediction_Label"] = results["Prediction"].map(
        {0: "Down", 1: "Up"}
    )
    results.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

    importance = save_feature_importance(model, OUTPUT_DIR)
    save_probability_chart(results, OUTPUT_DIR)

    latest_row = prediction_data.iloc[[-1]]
    next_prediction = int(model.predict(latest_row[FEATURES])[0])
    next_probability_up = float(
        model.predict_proba(latest_row[FEATURES])[0, 1]
    )
    predicted_label = "UP" if next_prediction == 1 else "DOWN"

    print("\nMost important features:")
    print(importance.head(10).to_string(index=False))

    print(f"\nMost recent market date: {latest_row.index[-1].date()}")
    print(f"Prediction for next trading day: {ticker} will go {predicted_label}")
    print(f"Probability of closing higher: {next_probability_up:.2%}")

    summary = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "start_date": start_date,
                "end_date": end_date or "latest available",
                "training_rows": len(train),
                "testing_rows": len(test),
                "model_accuracy": model_accuracy,
                "always_up_baseline": baseline_accuracy,
                "improvement_percentage_points": (
                    model_accuracy - baseline_accuracy
                )
                * 100,
                "latest_market_date": str(latest_row.index[-1].date()),
                "next_day_prediction": predicted_label,
                "probability_up": next_probability_up,
            }
        ]
    )
    summary.to_csv(OUTPUT_DIR / "run_summary.csv", index=False)

    print(f"\nSaved charts and CSV files to: {OUTPUT_DIR.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict whether a stock will close higher next session."
    )
    parser.add_argument("--ticker", default=DEFAULT_TICKER)
    parser.add_argument("--start", default=DEFAULT_START_DATE)
    parser.add_argument(
        "--end",
        default=None,
        help="Optional exclusive end date in YYYY-MM-DD format.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(ticker=args.ticker.upper(), start_date=args.start, end_date=args.end)
