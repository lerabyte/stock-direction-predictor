# NVDA Direction Predictor

A beginner-friendly machine learning project that uses historical NVIDIA stock data and technical indicators to predict whether **NVDA will close higher or lower on the next trading day**.

This project was created for Episode 2 of my **6 Machine Learning Projects in 6 Days** series.

> **Disclaimer:** This project is for educational purposes only. It is not financial advice and should not be used as the sole basis for investment decisions.

---

## Project Overview

Predicting the exact future price of a stock is extremely difficult, so this project focuses on a simpler classification problem:

> Based on recent market data, will NVIDIA close higher or lower on the next trading day?

The model returns one of two predictions:

- `1` — NVDA closes higher the next trading day
- `0` — NVDA closes lower or remains unchanged

It also returns the estimated probability that the stock will close higher.

---

## How It Works

The program:

1. Downloads historical NVIDIA stock data using `yfinance`
2. Creates features from price, volume, momentum, and volatility
3. Labels each day based on whether the following trading day closed higher
4. Trains a Random Forest classifier
5. Tests the model on newer, unseen stock data
6. Compares its accuracy to an always-predict-up baseline
7. Generates a prediction for the next trading day
8. Saves charts and prediction results

---

## Features Used

The model uses the following information:

### Recent Returns

- One-day return
- Two-day return
- Five-day return
- Ten-day return

### Moving Averages

- Price compared with the five-day moving average
- Price compared with the ten-day moving average
- Price compared with the twenty-day moving average

### Volatility

- Five-day volatility
- Ten-day volatility
- Twenty-day volatility

### Volume

- Daily volume change
- Volume compared with the five-day average

### Calendar Information

- Day of the week

---

## Model

The project uses a `RandomForestClassifier`.

A Random Forest combines predictions from many individual decision trees. Each tree looks at the features slightly differently, and the final prediction is based on the combined vote of all the trees.

```python
RandomForestClassifier(
    n_estimators=300,
    min_samples_split=50,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)
