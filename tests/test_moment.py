"""
Unit tests for bending moment calculations.

Every expected value below is hand-derived from statics (M(x) = sum
of moments of forces to the left of x, taken about x) and written as
a plain numeric literal or closed-form expression -- moment_at()/
moment_diagram() are never called to produce their own "expected"
values, only to produce the actual values being checked.

calculate_reactions() (Phase 1, independently verified) is used to
obtain the actual Reaction objects fed into moment_at() -- reuse of an
already-trusted dependency, not the production function under test.

Comparisons use a small numeric TOLERANCE because floating point
arithmetic is not perfectly exact.
"""

import pytest

from app.calculations.moment import MomentPoint, max_moment, moment_at, moment_diagram
from app.calculations.reactions import calculate_reactions
from app.calculations.shear import shear_at
from app.models.beam import Beam
from app.models.loads import PointLoad, UDL
from app.models.supports import Support, SupportType

TOLERANCE = 1e-6


def _pin_roller_supports(length: float) -> list[Support]:
    return [
        Support(support_type=SupportType.PIN, position=0),
        Support(support_type=SupportType.ROLLER, position=length),
    ]


# ---------------------------------------------------------------------
# CASE 1 -- central point load
# ---------------------------------------------------------------------


def test_case1_moment_at_supports_and_max():
    """
    L = 6 m, P = 20 kN at x = 3 m. RA = RB = 10 kN (given).
    M(0) = 0, M(6) = 0 (simple supports carry no moment).
    Max M = RA * 3 = 30 kNm at x = 3 (where the load sits).
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=3.0)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    assert abs(moment_at(0.0, beam, reactions, point_loads=point_loads) - 0.0) < TOLERANCE
    assert abs(moment_at(6.0, beam, reactions, point_loads=point_loads) - 0.0) < TOLERANCE
    assert abs(moment_at(3.0, beam, reactions, point_loads=point_loads) - 30.0) < TOLERANCE


def test_case1_moment_linear_either_side():
    """M(x) = 10x for x<=3; M(x) = 60-10x for x>=3 (hand-derived, piecewise linear)."""
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=3.0)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    for x in (0.0, 1.0, 2.0, 3.0):
        assert abs(moment_at(x, beam, reactions, point_loads=point_loads) - 10.0 * x) < TOLERANCE
    for x in (3.0, 4.0, 5.0, 6.0):
        expected = 60.0 - 10.0 * x
        assert abs(moment_at(x, beam, reactions, point_loads=point_loads) - expected) < TOLERANCE


# ---------------------------------------------------------------------
# CASE 2 -- full-span UDL
# ---------------------------------------------------------------------


def test_case2_moment_at_supports_and_max():
    """
    L = 6 m, UDL = 10 kN/m, full span. RA = RB = 30 kN (given).
    Closed form: M(x) = RA*x - w*x^2/2 = 30x - 5x^2.
    M(0)=0, M(6)=0, max M(3)=45 kNm.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)

    assert abs(moment_at(0.0, beam, reactions, udls=udls) - 0.0) < TOLERANCE
    assert abs(moment_at(6.0, beam, reactions, udls=udls) - 0.0) < TOLERANCE
    assert abs(moment_at(3.0, beam, reactions, udls=udls) - 45.0) < TOLERANCE

    for x in (1.0, 2.0, 4.0, 5.0):
        expected = 30.0 * x - 5.0 * x * x
        assert abs(moment_at(x, beam, reactions, udls=udls) - expected) < TOLERANCE


def test_case2_dM_dx_equals_shear():
    """
    Cross-check between the two engines: dM/dx must equal V(x)
    (fundamental beam-theory relationship). M(x)=30x-5x^2 is exactly
    quadratic, so a central difference is exact (no truncation error)
    -- this isn't a formula shared with either shear.py or moment.py,
    it's the calculus identity that must hold between them.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)

    h = 1e-3
    for x in (1.0, 2.0, 3.0, 4.0, 5.0):
        central_diff = (
            moment_at(x + h, beam, reactions, udls=udls)
            - moment_at(x - h, beam, reactions, udls=udls)
        ) / (2 * h)
        v = shear_at(x, beam, reactions, udls=udls)
        assert abs(central_diff - v) < 1e-4


# ---------------------------------------------------------------------
# CASE 3 -- off-centre point load
# ---------------------------------------------------------------------


def test_case3_off_centre_point_load_moment():
    """
    L = 6 m, P = 20 kN at x = 2 m. RA = 20*4/6 = 13.3333 kN (independent).
    Max M occurs at the load (where shear changes sign): M(2) = RA*2 = 80/3 kNm.
    M(0)=0, M(6)=0.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=2.0)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    expected_ra = 20.0 * (6.0 - 2.0) / 6.0
    expected_max = expected_ra * 2.0  # 80/3 ~= 26.667

    assert abs(moment_at(0.0, beam, reactions, point_loads=point_loads) - 0.0) < TOLERANCE
    assert abs(moment_at(6.0, beam, reactions, point_loads=point_loads) - 0.0) < TOLERANCE
    assert abs(moment_at(2.0, beam, reactions, point_loads=point_loads) - expected_max) < TOLERANCE


# ---------------------------------------------------------------------
# CASE 4 -- combined loading
# ---------------------------------------------------------------------


def test_case4_combined_loading_moment():
    """
    L = 6 m, UDL = 10 kN/m full span + P = 12 kN at x = 4.5 m.
    RA = 33 kN (independently derived in Phase 1's audit).
    For x <= 4.5 (before the point load): M(x) = RA*x - 5x^2 = 33x - 5x^2.
    M(0)=0, M(6)=0.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    point_loads = [PointLoad(magnitude=12.0, position=4.5)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads, udls=udls)

    assert abs(moment_at(0.0, beam, reactions, point_loads, udls) - 0.0) < TOLERANCE
    assert abs(moment_at(6.0, beam, reactions, point_loads, udls) - 0.0) < TOLERANCE

    for x in (1.0, 2.0, 3.0, 4.0):
        expected = 33.0 * x - 5.0 * x * x
        assert abs(moment_at(x, beam, reactions, point_loads, udls) - expected) < TOLERANCE

    # Known maximum: shear crosses zero at x = 3.3 (33 - 10x = 0), before
    # the point load, so max moment = 33*3.3 - 5*3.3^2 = 54.45 kNm.
    assert abs(moment_at(3.3, beam, reactions, point_loads, udls) - 54.45) < 1e-3


# ---------------------------------------------------------------------
# Multiple point loads
# ---------------------------------------------------------------------


def test_multiple_point_loads_moment():
    """
    L = 8 m, P1 = 10 kN at x = 2 m, P2 = 15 kN at x = 6 m.
    RA = 11.25 kN, RB = 13.75 kN (independently derived, moments about B).

    M(2) = 11.25*2 = 22.5
    M(6) = 22.5 + 1.25*(6-2) = 27.5   (slope on [2,6] is RA-P1 = 1.25)
    M(8) = 0
    Max moment is at x=6 (where shear changes sign from + to -).
    """
    beam = Beam(length=8.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [
        PointLoad(magnitude=10.0, position=2.0),
        PointLoad(magnitude=15.0, position=6.0),
    ]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    assert abs(moment_at(0.0, beam, reactions, point_loads=point_loads) - 0.0) < TOLERANCE
    assert abs(moment_at(2.0, beam, reactions, point_loads=point_loads) - 22.5) < TOLERANCE
    assert abs(moment_at(6.0, beam, reactions, point_loads=point_loads) - 27.5) < TOLERANCE
    assert abs(moment_at(8.0, beam, reactions, point_loads=point_loads) - 0.0) < TOLERANCE


# ---------------------------------------------------------------------
# Multiple UDLs
# ---------------------------------------------------------------------


def test_multiple_udls_moment():
    """
    L = 10 m, UDL1 = 4 kN/m over [0,4], UDL2 = 6 kN/m over [6,10].
    RA = 17.6 kN, RB = 22.4 kN (independently derived, moments about B).

    M(4) = 17.6*4 - 2*4^2 = 70.4 - 32 = 38.4
    M(6) = 1.6*6 + 32 = 41.6   (UDL1 fully counted, gap segment)
    M(0) = 0, M(10) = 0
    """
    beam = Beam(length=10.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=4.0, start=0.0, end=4.0), UDL(magnitude=6.0, start=6.0, end=10.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)

    assert abs(moment_at(0.0, beam, reactions, udls=udls) - 0.0) < TOLERANCE
    assert abs(moment_at(4.0, beam, reactions, udls=udls) - 38.4) < TOLERANCE
    assert abs(moment_at(6.0, beam, reactions, udls=udls) - 41.6) < TOLERANCE
    assert abs(moment_at(10.0, beam, reactions, udls=udls) - 0.0) < TOLERANCE


# ---------------------------------------------------------------------
# Diagram-level tests
# ---------------------------------------------------------------------


def test_moment_diagram_matches_moment_at_key_points():
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)

    diagram = moment_diagram(beam, reactions, udls=udls, num_points=25)
    at_3 = [p.moment for p in diagram if abs(p.x - 3.0) < TOLERANCE]

    assert len(at_3) == 1  # moment is single-valued, unlike shear
    assert abs(at_3[0] - 45.0) < TOLERANCE


def test_max_moment_utility_selects_largest_point():
    """
    max_moment() just needs to pick the largest-magnitude point out of
    whatever list it's given -- tested here against a small, exact,
    hand-built list so the answer is unambiguous (no sampling involved).
    """
    points = [
        MomentPoint(x=0.0, moment=0.0),
        MomentPoint(x=1.0, moment=-5.0),
        MomentPoint(x=3.0, moment=45.0),
        MomentPoint(x=6.0, moment=0.0),
    ]

    peak = max_moment(points)

    assert peak.x == 3.0
    assert abs(peak.moment - 45.0) < TOLERANCE


def test_max_moment_from_diagram_is_close_to_analytical_peak():
    """
    moment_diagram() samples at evenly-spaced x, which will not land
    exactly on x=3.0 in general, so its reported peak is an
    approximation of the true analytical maximum (45.0 kNm, confirmed
    exactly by moment_at(3.0,...) elsewhere). For M(x)=30x-5x^2, the
    worst-case sampling error is ~5*(spacing/2)^2 -- with num_points=50
    (spacing = 6/49 m) that bounds the error at ~0.019 kNm, so a 0.05
    tolerance comfortably covers legitimate discretization, not a bug.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)

    diagram = moment_diagram(beam, reactions, udls=udls, num_points=50)
    peak = max_moment(diagram)

    assert abs(peak.moment - 45.0) < 0.05
    assert abs(peak.x - 3.0) < (6.0 / 49)
    assert abs(peak.x - 3.0) < 6.0 / 49  # within one sample spacing of x=3


def test_max_moment_of_empty_diagram_raises():
    with pytest.raises(ValueError):
        max_moment([])


# ---------------------------------------------------------------------
# Invalid input cases
# ---------------------------------------------------------------------


def test_moment_at_rejects_x_outside_beam():
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    reactions = calculate_reactions(beam, supports)

    with pytest.raises(ValueError):
        moment_at(-0.1, beam, reactions)

    with pytest.raises(ValueError):
        moment_at(6.1, beam, reactions)


def test_moment_at_rejects_udl_outside_beam():
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    reactions = calculate_reactions(beam, supports)
    bad_udls = [UDL(magnitude=5.0, start=4.0, end=7.0)]

    with pytest.raises(ValueError):
        moment_at(3.0, beam, reactions, udls=bad_udls)
