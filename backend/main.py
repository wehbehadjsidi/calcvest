# backend/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import requests
import os

app = FastAPI(title="Calcvest API")

# Allow the frontend (running from a different port/file) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALPHA_VANTAGE_KEY = os.environ.get("ALPHA_VANTAGE_KEY", "")


def poly_regression(xs, ys, degree):
    coeffs = np.polyfit(xs, ys, degree)
    return coeffs[::-1]  # numpy gives highest power first; we want [a0, a1, ...]


def eval_poly(coef, x):
    return sum(c * (x ** i) for i, c in enumerate(coef))


def derivative_coeffs(coef):
    return [c * i for i, c in enumerate(coef) if i > 0]


def r_squared(xs, ys, coef):
    ys = np.array(ys)
    preds = np.array([eval_poly(coef, x) for x in xs])
    ss_res = np.sum((ys - preds) ** 2)
    ss_tot = np.sum((ys - ys.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


def integral_def(coef, a, b):
    anti = [0] + [c / (i + 1) for i, c in enumerate(coef)]
    return eval_poly(anti, b) - eval_poly(anti, a)


def inflection_points(coef, degree, x_max):
    d2 = derivative_coeffs(derivative_coeffs(coef))
    roots = []
    if degree <= 2:
        return roots
    if len(d2) == 2:  # cubic -> linear f''
        c0, c1 = d2
        if abs(c1) > 1e-9:
            roots.append(-c0 / c1)
    elif len(d2) == 3:  # quartic -> quadratic f''
        c0, c1, c2 = d2
        disc = c1 ** 2 - 4 * c2 * c0
        if abs(c2) > 1e-9 and disc >= 0:
            sq = disc ** 0.5
            roots += [(-c1 + sq) / (2 * c2), (-c1 - sq) / (2 * c2)]
    return sorted(r for r in roots if 0 <= r <= x_max)


@app.get("/api/analyze")
def analyze(prices: str, degree: int = 3, window_start: int = 0, window_end: int = 30):
    """
    prices: comma-separated closing prices, e.g. "100,101.2,99.8,..."
    """
    ys = [float(p) for p in prices.split(",")]
    xs = list(range(len(ys)))

    coef = poly_regression(xs, ys, degree)
    fitted = [eval_poly(coef, x) for x in xs]
    d_coef = derivative_coeffs(coef)
    momentum = [eval_poly(d_coef, x) for x in xs]
    r2 = r_squared(xs, ys, coef)
    inflections = inflection_points(coef, degree, len(xs) - 1)
    integral = integral_def(coef, window_start, window_end)

    return {
        "fitted": fitted,
        "momentum": momentum,
        "r_squared": r2,
        "inflection_points": inflections,
        "integral": integral,
        "window": [window_start, window_end],
    }


@app.get("/api/stock/{ticker}")
def get_stock(ticker: str):
    if not ALPHA_VANTAGE_KEY:
        raise HTTPException(400, "Set ALPHA_VANTAGE_KEY as an environment variable first.")
    url = (
        f"https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_DAILY&outputsize=compact"
        f"&symbol={ticker}&apikey={ALPHA_VANTAGE_KEY}"
    )
    res = requests.get(url, timeout=10).json()
    series = res.get("Time Series (Daily)")
    if not series:
        raise HTTPException(502, "No data returned — check ticker or API rate limit.")
    closes = [float(series[d]["4. close"]) for d in sorted(series.keys())]
    return {"ticker": ticker, "closes": closes}