"""Independent benchmarks for linearly varying distributed loads."""

import math

import pytest
from pydantic import ValidationError

from app.calculations.moment import moment_at, moment_diagram
from app.calculations.reactions import Reaction, calculate_reactions
from app.calculations.shear import shear_at, shear_diagram
from app.models.beam import Beam
from app.models.loads import UVL
from app.models.supports import Support, SupportType

TOLERANCE = 1e-8


def _supports(length: float) -> list[Support]:
    return [
        Support(support_type=SupportType.PIN, position=0),
        Support(support_type=SupportType.ROLLER, position=length),
    ]


def test_uvl_resultant_and_centroid_for_triangular_and_trapezoidal_loads():
    triangular = UVL(start_intensity=0, end_intensity=12, start=2, end=6)
    assert triangular.resultant_magnitude == 24
    assert math.isclose(triangular.centroid_position, 14 / 3, abs_tol=TOLERANCE)

    trapezoidal = UVL(start_intensity=4, end_intensity=10, start=1, end=5)
    assert trapezoidal.resultant_magnitude == 28
    assert math.isclose(trapezoidal.centroid_position, 23 / 7, abs_tol=TOLERANCE)


@pytest.mark.parametrize(
    "values",
    [
        {"start_intensity": 0, "end_intensity": 0, "start": 1, "end": 2},
        {"start_intensity": -1, "end_intensity": 2, "start": 1, "end": 2},
        {"start_intensity": 1, "end_intensity": 2, "start": 2, "end": 2},
        {"start_intensity": 1, "end_intensity": 2, "start": 3, "end": 2},
        {"start_intensity": float("inf"), "end_intensity": 2, "start": 1, "end": 2},
    ],
)
def test_invalid_uvl_inputs_are_rejected(values):
    with pytest.raises(ValidationError):
        UVL(**values)


def test_triangular_uvl_reactions_are_independently_derived():
    beam = Beam(length=8)
    load = UVL(start_intensity=0, end_intensity=12, start=2, end=6)

    left, right = calculate_reactions(beam, _supports(8), uvls=[load])

    # Triangle area = 24 kN; its centroid is 2 + 2(4)/3 = 14/3 m.
    # Taking moments about the right support gives RA = 10 kN.
    assert math.isclose(left.magnitude, 10, abs_tol=TOLERANCE)
    assert math.isclose(right.magnitude, 14, abs_tol=TOLERANCE)
    assert math.isclose(left.magnitude + right.magnitude, 24, abs_tol=TOLERANCE)
    assert math.isclose(left.magnitude * 8, 24 * (8 - 14 / 3), abs_tol=TOLERANCE)


def test_three_support_uvl_stiffness_result_satisfies_independent_equilibrium():
    beam = Beam(length=6)
    supports = [
        Support(support_type=SupportType.FIXED, position=0),
        Support(support_type=SupportType.PIN, position=3),
        Support(support_type=SupportType.ROLLER, position=6),
    ]
    load = UVL(start_intensity=0, end_intensity=12, start=0, end=6)

    reactions = calculate_reactions(beam, supports, uvls=[load])

    # Triangle area = 36 kN, with its centroid 4 m from the fixed end.
    # Check force and moment balance independently of the stiffness solution.
    assert math.isclose(sum(r.magnitude for r in reactions), 36, abs_tol=TOLERANCE)
    moment_from_reactions = sum(
        r.magnitude * r.position + r.moment for r in reactions
    )
    assert math.isclose(moment_from_reactions, 144, abs_tol=TOLERANCE)
    assert abs(reactions[0].moment) > TOLERANCE


def test_triangular_uvl_shear_and_moment_match_closed_forms_and_derivative():
    beam = Beam(length=8)
    load = UVL(start_intensity=0, end_intensity=12, start=2, end=6)
    reactions = [
        Reaction(position=0, support_type=SupportType.PIN, magnitude=10),
        Reaction(position=8, support_type=SupportType.ROLLER, magnitude=14),
    ]

    # For 2 <= x <= 6, q=3(x-2), V=10-3(x-2)^2/2,
    # and M=10x-(x-2)^3/2. Past x=6, the full 24 kN resultant acts.
    expected = {
        0: (10, 0),
        2: (10, 20),
        3: (8.5, 29.5),
        4: (4, 36),
        6: (-14, 28),
        8: (0, 0),
    }
    for x, (expected_shear, expected_moment) in expected.items():
        assert math.isclose(
            shear_at(x, beam, reactions, uvls=[load]),
            expected_shear,
            abs_tol=TOLERANCE,
        )
        assert math.isclose(
            moment_at(x, beam, reactions, uvls=[load]),
            expected_moment,
            abs_tol=TOLERANCE,
        )

    h = 1e-4
    for x in (2.5, 3.5, 4.5, 5.5, 6.5):
        derivative = (
            moment_at(x + h, beam, reactions, uvls=[load])
            - moment_at(x - h, beam, reactions, uvls=[load])
        ) / (2 * h)
        assert math.isclose(
            derivative, shear_at(x, beam, reactions, uvls=[load]), abs_tol=1e-7
        )


def test_uvl_diagrams_retain_load_boundaries_and_correct_continuity():
    beam = Beam(length=8)
    load = UVL(start_intensity=0, end_intensity=12, start=2, end=6)
    reactions = calculate_reactions(beam, _supports(8), uvls=[load])

    shear = shear_diagram(beam, reactions, uvls=[load], num_points=17)
    moment = moment_diagram(beam, reactions, uvls=[load], num_points=17)
    assert any(point.x == 2 for point in shear)
    assert any(point.x == 6 for point in shear)
    assert any(point.x == 2 for point in moment)
    assert any(point.x == 6 for point in moment)
    assert len([point for point in shear if point.x == 2]) == 1
    assert len([point for point in shear if point.x == 6]) == 1
    assert math.isclose(next(p.moment for p in moment if p.x == 8), 0, abs_tol=TOLERANCE)


def test_uvl_outside_beam_is_rejected_by_calculations():
    beam = Beam(length=8)
    supports = _supports(8)
    load = UVL(start_intensity=2, end_intensity=4, start=7, end=9)

    with pytest.raises(ValueError, match="UVL must lie within the beam"):
        calculate_reactions(beam, supports, uvls=[load])


def test_uvl_api_analysis_returns_correct_reactions_and_sections():
    from fastapi.testclient import TestClient

    from app.main import app

    response = TestClient(app).post(
        "/analyze",
        json={
            "beam": {"length": 8},
            "supports": [
                {"support_type": "pin", "position": 0},
                {"support_type": "roller", "position": 8},
            ],
            "uvls": [
                {
                    "start_intensity": 0,
                    "end_intensity": 12,
                    "start": 2,
                    "end": 6,
                }
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert [reaction["magnitude"] for reaction in data["reactions"]] == pytest.approx(
        [10, 14], abs=TOLERANCE
    )
    at_start = [p for p in data["shear_diagram"] if p["x"] == 2]
    assert len(at_start) == 1
    assert at_start[0]["shear"] == pytest.approx(10, abs=TOLERANCE)
    moment_at_start = [p for p in data["moment_diagram"] if p["x"] == 2]
    assert len(moment_at_start) == 1
    assert moment_at_start[0]["moment"] == pytest.approx(20, abs=TOLERANCE)
