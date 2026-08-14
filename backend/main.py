# backend/main.py
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from urllib.parse import quote
from pathlib import Path
import numpy as np
import requests
import os
import re

# Load ALPHA_VANTAGE_KEY (and anything else) from backend/.env.
# Pointing at the file explicitly means it works no matter which directory
# uvicorn is launched from — no shell `export` needed.
load_dotenv(Path(__file__).parent / ".env")

app = FastAPI(title="Calcvest API")

# Allow the frontend (running from a different port/file) to call this API.
# The bundled frontend is same-origin, but this keeps the standalone prototype working.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALPHA_VANTAGE_KEY = os.environ.get("ALPHA_VANTAGE_KEY", "")

# Static frontend lives next to this file in ./static
STATIC_DIR = Path(__file__).parent / "static"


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
    """Real roots of f'' that fall inside the data window [0, x_max].

    Works for any degree: we take the real roots of the second-derivative
    polynomial numerically rather than special-casing cubics/quartics.
    """
    d2 = derivative_coeffs(derivative_coeffs(coef))
    # f'' is constant (or empty) for degree <= 2 -> no inflection points.
    if len(d2) < 2:
        return []

    # np.roots expects highest power first; trim any near-zero leading terms
    # so the effective degree is correct.
    highest_first = list(d2)[::-1]
    while len(highest_first) > 1 and abs(highest_first[0]) < 1e-12:
        highest_first.pop(0)
    if len(highest_first) < 2:
        return []

    roots = np.roots(highest_first)
    real_roots = [float(r.real) for r in roots if abs(r.imag) < 1e-6]
    return sorted(r for r in real_roots if 0 <= r <= x_max)


def parse_prices(prices: str):
    """Parse a comma-separated price string into a list of floats, or 400."""
    raw = [p.strip() for p in prices.split(",") if p.strip() != ""]
    if len(raw) < 2:
        raise HTTPException(400, "Provide at least 2 comma-separated prices.")
    try:
        return [float(p) for p in raw]
    except ValueError:
        raise HTTPException(400, "All prices must be numbers, e.g. '100,101.2,99.8'.")


@app.get("/api/analyze")
def analyze(
    prices: str,
    degree: int = 3,
    window_start: int | None = None,
    window_end: int | None = None,
):
    """
    prices: comma-separated closing prices, e.g. "100,101.2,99.8,..."
    degree: polynomial degree (1..len-1)
    window_start / window_end: integral bounds as data indices; default to the
        full data range [0, len-1] so the integral describes the actual data
        rather than an extrapolation.
    """
    ys = parse_prices(prices)
    xs = list(range(len(ys)))
    n = len(ys)

    if degree < 1:
        raise HTTPException(400, "degree must be at least 1.")
    if degree > n - 1:
        raise HTTPException(
            400, f"degree ({degree}) must be <= number of points - 1 ({n - 1})."
        )

    # Default the integral window to the real data range; validate if provided.
    if window_start is None:
        window_start = 0
    if window_end is None:
        window_end = n - 1
    if window_start < 0 or window_end > n - 1:
        raise HTTPException(400, f"integral window must lie within [0, {n - 1}].")
    if window_end < window_start:
        raise HTTPException(400, "window_end must be >= window_start.")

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


COMPARE_DEGREES = [(1, "Linear"), (2, "Quadratic"), (3, "Cubic")]


@app.get("/api/compare")
def compare(prices: str):
    """Fit degree 1/2/3 regressions to the same data and return each fit + R².

    Reuses poly_regression / eval_poly / r_squared so there's a single source of
    truth for the math. This is descriptive analysis of historical data, not a
    prediction.
    """
    ys = parse_prices(prices)
    xs = list(range(len(ys)))
    n = len(ys)

    # Need at least 4 points so a cubic (degree 3) is well-posed (degree <= n-1).
    if n < 4:
        raise HTTPException(
            400, f"Provide at least 4 prices to compare degree 1-3 (got {n})."
        )

    models = []
    for degree, name in COMPARE_DEGREES:
        coef = poly_regression(xs, ys, degree)
        models.append(
            {
                "degree": degree,
                "name": name,
                "fitted": [eval_poly(coef, x) for x in xs],
                "r_squared": r_squared(xs, ys, coef),
            }
        )

    return {"models": models}


@app.get("/api/stock/{ticker}")
def get_stock(ticker: str):
    if not ALPHA_VANTAGE_KEY:
        raise HTTPException(
            400, "No Alpha Vantage key configured. Set ALPHA_VANTAGE_KEY in backend/.env."
        )

    ticker = ticker.strip().upper()
    # Tickers are short alphanumeric symbols (allow . and - for classes/exchanges).
    if not re.fullmatch(r"[A-Z0-9.\-]{1,10}", ticker):
        raise HTTPException(400, "Invalid ticker symbol.")

    url = (
        f"https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_DAILY&outputsize=compact"
        f"&symbol={quote(ticker)}&apikey={quote(ALPHA_VANTAGE_KEY)}"
    )

    try:
        res = requests.get(url, timeout=10)
        res.raise_for_status()
        data = res.json()
    except requests.exceptions.RequestException as e:
        raise HTTPException(502, f"Could not reach Alpha Vantage: {e}")
    except ValueError:
        raise HTTPException(502, "Alpha Vantage returned an unreadable (non-JSON) response.")

    # Alpha Vantage reports rate limits / errors as data fields, not HTTP errors.
    if "Error Message" in data:
        raise HTTPException(400, "Alpha Vantage rejected the ticker symbol.")
    if "Note" in data or "Information" in data:
        raise HTTPException(429, data.get("Note") or data.get("Information"))

    series = data.get("Time Series (Daily)")
    if not series:
        raise HTTPException(502, "No data returned — check the ticker or API rate limit.")

    try:
        closes = [float(series[d]["4. close"]) for d in sorted(series.keys())]
    except (KeyError, ValueError):
        raise HTTPException(502, "Alpha Vantage data was in an unexpected format.")

    return {"ticker": ticker, "closes": closes}


# --- Static frontend (mounted last so it doesn't shadow /api routes) ---
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/", StaticFiles(directory=STATIC_DIR), name="static")