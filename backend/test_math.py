"""Basic regression tests for Calcvest's math core.

Run from the backend/ folder:   ../venv/bin/pytest
or from the project root:        venv/bin/pytest backend
"""
import pytest
from fastapi import HTTPException

from main import (
    poly_regression,
    eval_poly,
    r_squared,
    integral_def,
    inflection_points,
    compare,
)


def test_poly_regression_recovers_a_line():
    # ys = 2x + 1  ->  coeffs (low power first) should be ~[1, 2]
    xs = list(range(10))
    ys = [2 * x + 1 for x in xs]
    coef = poly_regression(xs, ys, 1)
    assert coef[0] == pytest.approx(1.0, abs=1e-6)
    assert coef[1] == pytest.approx(2.0, abs=1e-6)


def test_r_squared_is_one_for_perfect_fit():
    xs = list(range(10))
    ys = [3 * x - 4 for x in xs]
    coef = poly_regression(xs, ys, 1)
    assert r_squared(xs, ys, coef) == pytest.approx(1.0, abs=1e-9)


def test_r_squared_returns_zero_when_data_is_flat():
    # ss_tot == 0 (all ys equal) must not divide by zero.
    xs = list(range(5))
    ys = [42.0] * 5
    coef = poly_regression(xs, ys, 1)
    assert r_squared(xs, ys, coef) == 0.0


def test_integral_of_a_line_matches_closed_form():
    # Fit y = 2x + 1, integrate 0..4  ->  [x^2 + x] from 0 to 4 = 20
    xs = list(range(10))
    ys = [2 * x + 1 for x in xs]
    coef = poly_regression(xs, ys, 1)
    assert integral_def(coef, 0, 4) == pytest.approx(20.0, abs=1e-6)


def test_cubic_has_one_inflection_point():
    # y = (x - 5)^3 has f'' = 0 exactly at x = 5.
    xs = list(range(11))
    ys = [(x - 5) ** 3 for x in xs]
    coef = poly_regression(xs, ys, 3)
    pts = inflection_points(coef, 3, x_max=10)
    assert len(pts) == 1
    assert pts[0] == pytest.approx(5.0, abs=1e-3)


def test_quadratic_has_no_inflection_points():
    # A parabola has constant concavity -> no inflection points.
    xs = list(range(10))
    ys = [(x - 4) ** 2 for x in xs]
    coef = poly_regression(xs, ys, 2)
    assert inflection_points(coef, 2, x_max=9) == []


def test_eval_poly_matches_manual():
    # coef low->high: 1 + 2x + 3x^2 at x=2 -> 1 + 4 + 12 = 17
    assert eval_poly([1, 2, 3], 2) == pytest.approx(17.0)


def test_compare_returns_three_models_with_expected_r2_ordering():
    # A parabola y = (x-5)^2 cannot be captured by a line, but is captured
    # exactly by a quadratic (and by a cubic). So R2(deg1) < R2(deg2) ~= 1,
    # and the cubic is no worse than the quadratic.
    prices = ",".join(str((x - 5) ** 2) for x in range(10))
    result = compare(prices)
    models = result["models"]

    assert [m["degree"] for m in models] == [1, 2, 3]
    assert [m["name"] for m in models] == ["Linear", "Quadratic", "Cubic"]
    for m in models:
        assert len(m["fitted"]) == 10

    r2 = {m["degree"]: m["r_squared"] for m in models}
    assert r2[1] < r2[2]                       # line fits a parabola poorly
    assert r2[2] == pytest.approx(1.0, abs=1e-6)   # quadratic fits exactly
    assert r2[3] == pytest.approx(1.0, abs=1e-6)   # cubic no worse than quadratic
    assert r2[3] >= r2[2] - 1e-6


def test_compare_rejects_too_few_points():
    # Fewer than 4 points can't support a well-posed cubic.
    with pytest.raises(HTTPException) as exc:
        compare("100,101,102")
    assert exc.value.status_code == 400
