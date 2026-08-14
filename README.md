# Calcvest

**Calcvest is an educational tool that uses calculus to *describe* historical stock
price data — it is NOT a price-prediction tool.**

It fits a polynomial regression curve to a series of closing prices and then uses
calculus to explain what the data *did*:

- **Fitted curve** — a smooth polynomial regression of the prices, with R² measuring
  how closely it tracks them.
- **Momentum** — the first derivative of the fitted curve (where it's rising vs.
  falling, and how fast).
- **Inflection points** — the roots of the second derivative, where the curve's
  concavity flips (momentum stops accelerating and starts decelerating, or vice-versa).
- **Accumulated value** — the definite integral of the fitted curve over the data
  window, summarized as a single number.

Every result is framed as descriptive analysis of past data. Nothing in Calcvest
forecasts future prices, and the UI says so plainly next to the results.

## The UI

Calcvest is a single page served by the backend at `http://localhost:8000`:

- A header with the Calcvest logo and a one-line description of what the tool does.
- A control card with two tabs — **Demo dataset** and **Live ticker** — plus a
  polynomial-degree selector and a **Compare models** checkbox.
- A results area showing summary tiles (R², integral, inflection count, end
  momentum, data points), a **fitted-curve chart** (with the integral area shaded
  and inflection points marked), a **momentum chart**, and an **Explain It to Me**
  panel that narrates the numbers in plain English.
- An **"Educational analysis, not a prediction"** disclaimer directly above the
  results and repeated in the footer.

Charts are hand-rolled inline SVG (no charting library) and use a colorblind-safe
palette. The page adapts to the browser's light/dark theme.

The **Compare models** view overlays the degree 1/2/3 fits on one chart, with an
R² table ranking how closely each describes the data:

![Compare models — three regression fits overlaid on the cyclical demo dataset](docs/compare-models-chart.jpg)

![Compare models — R² table sorted best-to-worst](docs/compare-models-r2.jpg)

## Features

- **Demo datasets** — built-in synthetic series (steady growth, volatile, cyclical)
  so you can explore the math with no API key.
- **Live ticker lookup** — enter a stock symbol and Calcvest fetches recent daily
  closes from Alpha Vantage, then analyzes them.
- **Fitted curve + momentum charts** — the regression fit and its first derivative,
  visualized together with inflection markers and the shaded integral.
- **Explain It to Me** — a plain-English summary of trend, fit quality (R²),
  momentum, inflection points, and accumulated value.
- **Compare models** — overlay degree 1 (linear), 2 (quadratic), and 3 (cubic) fits
  on one chart with an R² table sorted best-to-worst, to see how model choice
  changes the fit.

## Tech stack

- **Backend:** [FastAPI](https://fastapi.tiangolo.com/) (Python), served by
  [uvicorn](https://www.uvicorn.org/).
- **Math:** [NumPy](https://numpy.org/) for polynomial regression and root-finding.
- **Frontend:** vanilla HTML/CSS/JavaScript with inline SVG charts — no build step,
  no framework, no CDN. Served as static files by FastAPI itself.
- **Config:** [python-dotenv](https://pypi.org/project/python-dotenv/) for the
  Alpha Vantage API key.
- **Tests:** [pytest](https://pytest.org/).

## Setup

```bash
# 1. Clone
git clone <your-repo-url> calcvest
cd calcvest

# 2. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your Alpha Vantage API key (only needed for live ticker lookup)
cp backend/.env.example backend/.env
# then edit backend/.env and set ALPHA_VANTAGE_KEY=your_key_here
# Get a free key at https://www.alphavantage.co/support/#api-key

# 5. Run the app
uvicorn backend.main:app --reload

# 6. Open http://localhost:8000
```

The demo datasets work without an API key; only the **Live ticker** tab needs one.

## Running the tests

```bash
source venv/bin/activate
pytest backend
```

The tests cover the math core (regression, R², integral, inflection points) and the
`/api/compare` endpoint.

## Known limitations / not built yet

Calcvest is a focused educational demo. Out of scope for now:

- **Not a prediction tool** — by design, it only describes historical data. It does
  not forecast, recommend, or give financial advice.
- **No accounts or auth** — there are no user logins, saved analyses, or profiles.
- **Local-only** — intended to run on your machine; there's no hosted deployment,
  database, or persistence between runs.
- **No mobile app** — the page is responsive in a browser but there's no native
  iOS/Android app.
- **Alpha Vantage free-tier limits** — the free API key is rate-limited (roughly 25
  requests/day), so live lookups can hit a limit; the app surfaces a clear message
  when that happens.
- **Inflection points are found numerically within the data window only** — points
  outside the observed range aren't reported.
- **Demo datasets are synthetic** — they illustrate the math and are not real market
  data.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Wehbee El Hadj Sidi.
