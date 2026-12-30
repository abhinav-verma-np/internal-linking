"""
Integration tests for the beam analysis API.

Uses FastAPI's TestClient to send real requests through the ASGI app
and checks both HTTP status AND the actual numerical results in the
JSON body. Expected numbers reuse the same benchmark cases already
independently verified in Phase 1 (reactions) and Phase 2 (shear/
moment) -- these tests exist to confirm the API correctly wires the
engine to HTTP/JSON, not to re-derive the underlying engineering math
a third time.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_rate_limiter():
    app.state.rate_limiter.reset()
    yield
    app.state.rate_limiter.reset()

TOLERANCE = 1e-6


def _simply_supported(length: float) -> list[dict]:
    return [
        {"support_type": "pin", "position": 0.0},
        {"support_type": "roller", "position": length},
    ]


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_rate_limit_exceeded_returns_429():
    app.state.rate_limiter.reset()

    final_response = None
    for _ in range(61):
        final_response = client.get("/health")
        if final_response.status_code == 429:
            break

    assert final_response is not None
    assert final_response.status_code == 429
    assert final_response.json()["detail"] == "Rate limit exceeded. Try again later."


def test_central_point_load_beam():
    """L=6, P=20 at x=3. RA=RB=10, max moment=30 at x=3, shear jump +-10."""
    payload = {
        "beam": {"length": 6.0},
        "supports": _simply_supported(6.0),
        "point_loads": [{"magnitude": 20.0, "position": 3.0}],
        "udls": [],
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()

    reactions = {r["position"]: r["magnitude"] for r in data["reactions"]}
    assert abs(reactions[0.0] - 10.0) < TOLERANCE
    assert abs(reactions[6.0] - 10.0) < TOLERANCE

    assert abs(data["max_moment"]["moment"] - 30.0) < TOLERANCE
    assert abs(data["max_moment"]["x"] - 3.0) < TOLERANCE

    shear_at_3 = sorted(p["shear"] for p in data["shear_diagram"] if abs(p["x"] - 3.0) < TOLERANCE)
    assert len(shear_at_3) == 2
    assert abs(shear_at_3[0] - (-10.0)) < TOLERANCE
    assert abs(shear_at_3[1] - 10.0) < TOLERANCE


def test_full_span_udl_beam():
    """L=6, UDL=10 kN/m full span. RA=RB=30, max moment=45 at x=3."""
    payload = {
        "beam": {"length": 6.0},
        "supports": _simply_supported(6.0),
        "point_loads": [],
        "udls": [{"magnitude": 10.0, "start": 0.0, "end": 6.0}],
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()

    reactions = {r["position"]: r["magnitude"] for r in data["reactions"]}
    assert abs(reactions[0.0] - 30.0) < TOLERANCE
    assert abs(reactions[6.0] - 30.0) < TOLERANCE
    # max_moment comes from the default 100-point evenly-spaced sampling,
    # which does not land exactly on x=3.0 -- the analytical peak (45.0,
    # already confirmed exactly via moment_at() in Phase 2's own tests)
    # is only approximated here. Worst-case sampling error for this
    # quadratic curve is ~5*(spacing/2)^2 ~= 0.0046 for num_points=100
    # over length=6, so 0.01 comfortably covers legitimate discretization.
    assert abs(data["max_moment"]["moment"] - 45.0) < 0.01
    assert abs(data["max_moment"]["x"] - 3.0) < 6.0 / 99


def test_combined_loading_beam():
    """L=6, UDL=10 full span + P=12 at x=4.5. RA=33, RB=39 (Phase 1 audit value)."""
    payload = {
        "beam": {"length": 6.0},
        "supports": _simply_supported(6.0),
        "point_loads": [{"magnitude": 12.0, "position": 4.5}],
        "udls": [{"magnitude": 10.0, "start": 0.0, "end": 6.0}],
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()

    reactions = {r["position"]: r["magnitude"] for r in data["reactions"]}
    assert abs(reactions[0.0] - 33.0) < TOLERANCE
    assert abs(reactions[6.0] - 39.0) < TOLERANCE


def test_figure_12_applied_clockwise_moment_and_partial_udls():
    """Figure 12: supports at both ends, two partial UDLs, and a clockwise couple."""
    response = client.post(
        "/analyze",
        json={
            "beam": {"length": 6.0},
            "supports": _simply_supported(6.0),
            "udls": [
                {"magnitude": 20.0, "start": 0.0, "end": 2.0},
                {"magnitude": 20.0, "start": 4.0, "end": 6.0},
            ],
            "point_moments": [{"magnitude": -24.0, "position": 3.0}],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert [r["magnitude"] for r in data["reactions"]] == pytest.approx([36.0, 44.0])
    moment_at_couple = [p["moment"] for p in data["moment_diagram"] if p["x"] == 3.0]
    assert moment_at_couple == pytest.approx([28.0, 52.0])
    shear_at_couple = [p["shear"] for p in data["shear_diagram"] if p["x"] == 3.0]
    assert shear_at_couple == pytest.approx([-4.0])
    assert data["max_moment"]["moment"] == pytest.approx(52.0)
    assert data["max_shear"]["shear"] == pytest.approx(-44.0)


def test_figure_14_overhang_and_combined_loads():
    """Figure 14: overhang, a resolved vertical point force, UDL, point load, and UVL."""
    response = client.post(
        "/analyze",
        json={
            "beam": {"length": 9.0},
            "supports": [
                {"support_type": "pin", "position": 1.0},
                {"support_type": "roller", "position": 9.0},
            ],
            "point_loads": [
                {"magnitude": 5.0, "position": 0.0},
                {"magnitude": 12.0, "position": 5.0},
            ],
            "udls": [{"magnitude": 2.0, "start": 0.0, "end": 3.0}],
            "uvls": [
                {
                    "start_intensity": 0.0,
                    "end_intensity": 5.0,
                    "start": 7.0,
                    "end": 9.0,
                }
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert [r["magnitude"] for r in data["reactions"]] == pytest.approx(
        [17.6666666667, 10.3333333333]
    )
    assert data["max_moment"]["x"] == pytest.approx(5.0)
    assert data["max_moment"]["moment"] == pytest.approx(74.0 / 3.0)
    assert abs(data["max_shear"]["shear"]) == pytest.approx(32.0 / 3.0)


def test_figure_15_symmetric_triangular_uvl():
    """Figure 15: symmetric tent-shaped load formed from two triangular UVLs."""
    response = client.post(
        "/analyze",
        json={
            "beam": {"length": 4.0},
            "supports": _simply_supported(4.0),
            "uvls": [
                {"start_intensity": 0.0, "end_intensity": 2.0, "start": 0.0, "end": 2.0},
                {"start_intensity": 2.0, "end_intensity": 0.0, "start": 2.0, "end": 4.0},
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert [r["magnitude"] for r in data["reactions"]] == pytest.approx([2.0, 2.0])
    assert data["max_moment"]["x"] == pytest.approx(2.0)
    assert data["max_moment"]["moment"] == pytest.approx(8.0 / 3.0)


def test_figure_16_symmetric_triangular_uvls_and_center_load():
    """Figure 16: two mirrored triangular loads and a central point load."""
    response = client.post(
        "/analyze",
        json={
            "beam": {"length": 10.0},
            "supports": _simply_supported(10.0),
            "point_loads": [{"magnitude": 10.0, "position": 5.0}],
            "uvls": [
                {"start_intensity": 3.0, "end_intensity": 0.0, "start": 0.0, "end": 5.0},
                {"start_intensity": 0.0, "end_intensity": 3.0, "start": 5.0, "end": 10.0},
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert [r["magnitude"] for r in data["reactions"]] == pytest.approx([12.5, 12.5])
    assert data["max_moment"]["x"] == pytest.approx(5.0)
    assert data["max_moment"]["moment"] == pytest.approx(37.5)


def test_invalid_beam_length_returns_422():
    payload = {
        "beam": {"length": -1.0},
        "supports": _simply_supported(6.0),
        "point_loads": [],
        "udls": [],
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 422


def test_invalid_support_configuration_returns_422():
    """Two PIN supports (no roller): valid JSON shape, invalid engineering config."""
    payload = {
        "beam": {"length": 6.0},
        "supports": [
            {"support_type": "pin", "position": 0.0},
            {"support_type": "pin", "position": 6.0},
        ],
        "point_loads": [],
        "udls": [],
    }
    response = client.post("/analyze", json=payload)
    assert response.status_code == 422
    assert "pin" in response.json()["detail"].lower()


def test_point_moment_outside_beam_returns_422():
    response = client.post(
        "/analyze",
        json={
            "beam": {"length": 6.0},
            "supports": _simply_supported(6.0),
            "point_moments": [{"magnitude": 24.0, "position": 7.0}],
        },
    )

    assert response.status_code == 422
    assert "point moment position" in response.json()["detail"].lower()


def test_response_structure():
    payload = {
        "beam": {"length": 6.0},
        "supports": _simply_supported(6.0),
        "point_loads": [{"magnitude": 20.0, "position": 3.0}],
        "udls": [],
    }
    response = client.post("/analyze", json=payload)
    data = response.json()

    assert set(data.keys()) == {
        "reactions",
        "shear_diagram",
        "moment_diagram",
        "max_shear",
        "max_moment",
    }
    assert isinstance(data["reactions"], list) and len(data["reactions"]) == 2
    assert isinstance(data["shear_diagram"], list) and len(data["shear_diagram"]) > 0
    assert isinstance(data["moment_diagram"], list) and len(data["moment_diagram"]) > 0
    assert {"x", "shear"} == set(data["max_shear"].keys())
    assert {"x", "moment"} == set(data["max_moment"].keys())
