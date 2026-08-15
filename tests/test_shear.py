"""
Unit tests for shear force calculations.

Every expected value below is hand-derived from statics (V(x) = sum
of forces to the left of x) and written as a plain numeric literal or
closed-form expression -- shear_at()/shear_diagram() are never called
to produce their own "expected" values, only to produce the actual
values being checked.

calculate_reactions() (Phase 1, independently verified via its own
mutation-tested suite) IS used to obtain the actual Reaction objects
fed into shear_at() -- that's reuse of an already-trusted dependency,
not the production function under test in this file.

Comparisons use a small numeric TOLERANCE because floating point
arithmetic is not perfectly exact.
"""

import pytest

from app.calculations.reactions import calculate_reactions
from app.calculations.shear import ShearPoint, max_shear, shear_at, shear_diagram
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


def test_case1_shear_before_and_after_point_load():
    """
    L = 6 m, P = 20 kN at x = 3 m. RA = RB = 10 kN (given).
    V(3-) = RA = 10 kN. V(3+) = RA - P = 10 - 20 = -10 kN.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=3.0)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    before = shear_at(3.0, beam, reactions, point_loads=point_loads, side="before")
    after = shear_at(3.0, beam, reactions, point_loads=point_loads, side="after")

    assert abs(before - 10.0) < TOLERANCE
    assert abs(after - (-10.0)) < TOLERANCE


def test_case1_shear_constant_either_side_of_load():
    """
    Away from the load, V is constant: +10 kN left of it, -10 kN right
    of it. x=6.0 (the right support itself) is deliberately excluded
    from the "-10" list: with the default side="after", x=6.0 also
    counts RB, so V correctly returns to 0 there by equilibrium --
    that boundary case is checked explicitly below instead.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=3.0)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    for x in (0.0, 1.0, 2.9):
        assert abs(shear_at(x, beam, reactions, point_loads=point_loads) - 10.0) < TOLERANCE
    for x in (3.1, 5.0, 5.9):
        assert abs(shear_at(x, beam, reactions, point_loads=point_loads) - (-10.0)) < TOLERANCE

    # At the right support itself: V(6-) = -10 (still just RA - P), but
    # V(6+) = 0 once RB is also counted -- both reactions now included,
    # equal to the total load, so shear closes back to zero (equilibrium).
    assert abs(
        shear_at(6.0, beam, reactions, point_loads=point_loads, side="before") - (-10.0)
    ) < TOLERANCE
    assert abs(
        shear_at(6.0, beam, reactions, point_loads=point_loads, side="after") - 0.0
    ) < TOLERANCE


# ---------------------------------------------------------------------
# CASE 2 -- full-span UDL
# ---------------------------------------------------------------------


def test_case2_shear_varies_linearly_no_jump():
    """
    L = 6 m, UDL = 10 kN/m, full span. RA = RB = 30 kN (given).
    Closed form (hand-derived, not from shear_at): V(x) = RA - w*x = 30 - 10x.
    Checked at several points to confirm continuous linear variation
    (no discontinuity anywhere, since there's no point load).
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)

    for x in (1.0, 2.0, 3.0, 4.0, 5.0):
        expected = 30.0 - 10.0 * x
        before = shear_at(x, beam, reactions, udls=udls, side="before")
        after = shear_at(x, beam, reactions, udls=udls, side="after")
        assert abs(before - expected) < TOLERANCE
        assert abs(after - expected) < TOLERANCE  # no point load anywhere -> no jump

    # x=0.0 and x=6.0 are the support positions themselves, so they're
    # excluded from the shared before==after loop above: "before" at
    # x=0 excludes RA (nothing exists before the beam starts, V=0),
    # and "after" at x=6.0 includes RB (equilibrium closure, V=0) --
    # both correct, checked explicitly instead of via the linear formula.
    assert abs(shear_at(0.0, beam, reactions, udls=udls, side="before") - 0.0) < TOLERANCE
    assert abs(shear_at(0.0, beam, reactions, udls=udls, side="after") - 30.0) < TOLERANCE
    assert abs(shear_at(6.0, beam, reactions, udls=udls, side="before") - (-30.0)) < TOLERANCE
    assert abs(shear_at(6.0, beam, reactions, udls=udls, side="after") - 0.0) < TOLERANCE


def test_case2_shear_boundary_matches_reactions():
    """V(0+) must equal RA; V(6-) must equal -RB (equilibrium at the boundaries)."""
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)
    ra, rb = reactions[0].magnitude, reactions[1].magnitude

    assert abs(shear_at(0.0, beam, reactions, udls=udls, side="after") - ra) < TOLERANCE
    assert abs(shear_at(6.0, beam, reactions, udls=udls, side="before") - (-rb)) < TOLERANCE


# ---------------------------------------------------------------------
# CASE 3 -- off-centre point load
# ---------------------------------------------------------------------


def test_case3_off_centre_point_load_shear():
    """
    L = 6 m, P = 20 kN at x = 2 m.
    RA = 20*(6-2)/6 = 13.3333 kN, RB = 20 - RA = 6.6667 kN (independent,
    moments about B -- matches Phase 1's own independent derivation).
    V(2-) = RA. V(2+) = RA - P = RA - 20 = -RB (consistency check).
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=2.0)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    expected_ra = 20.0 * (6.0 - 2.0) / 6.0
    expected_rb = 20.0 - expected_ra

    before = shear_at(2.0, beam, reactions, point_loads=point_loads, side="before")
    after = shear_at(2.0, beam, reactions, point_loads=point_loads, side="after")

    assert abs(before - expected_ra) < TOLERANCE
    assert abs(after - (-expected_rb)) < TOLERANCE


# ---------------------------------------------------------------------
# CASE 4 -- combined loading
# ---------------------------------------------------------------------


def test_case4_combined_loading_shear():
    """
    L = 6 m, UDL = 10 kN/m full span + P = 12 kN at x = 4.5 m.
    RA = 33 kN, RB = 39 kN (independently derived in Phase 1's audit).
    V(x) = RA - 10x for x < 4.5; V(x) = RA - 10x - 12 for x > 4.5.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    point_loads = [PointLoad(magnitude=12.0, position=4.5)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads, udls=udls)

    before_jump = shear_at(4.5, beam, reactions, point_loads, udls, side="before")
    after_jump = shear_at(4.5, beam, reactions, point_loads, udls, side="after")
    assert abs(before_jump - (33.0 - 10.0 * 4.5)) < TOLERANCE  # -12.0
    assert abs(after_jump - (33.0 - 10.0 * 4.5 - 12.0)) < TOLERANCE  # -24.0

    assert abs(shear_at(0.0, beam, reactions, point_loads, udls, side="after") - 33.0) < TOLERANCE
    assert abs(shear_at(6.0, beam, reactions, point_loads, udls, side="before") - (-39.0)) < TOLERANCE


# ---------------------------------------------------------------------
# Multiple point loads
# ---------------------------------------------------------------------


def test_multiple_point_loads_shear():
    """
    L = 8 m, P1 = 10 kN at x = 2 m, P2 = 15 kN at x = 6 m.

    Sum(M)_B = 0: RA * 8 = 10*(8-2) + 15*(8-6) = 60 + 30 = 90 => RA = 11.25 kN
    Sum(Fy) = 0: RB = 25 - 11.25 = 13.75 kN

    V: [0,2) = RA = 11.25; (2,6) = RA-10 = 1.25; (6,8] = RA-10-15 = -13.75 (= -RB).
    """
    beam = Beam(length=8.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [
        PointLoad(magnitude=10.0, position=2.0),
        PointLoad(magnitude=15.0, position=6.0),
    ]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    assert abs(shear_at(1.0, beam, reactions, point_loads=point_loads) - 11.25) < TOLERANCE
    assert abs(shear_at(4.0, beam, reactions, point_loads=point_loads) - 1.25) < TOLERANCE
    assert abs(shear_at(7.0, beam, reactions, point_loads=point_loads) - (-13.75)) < TOLERANCE

    at_2_before = shear_at(2.0, beam, reactions, point_loads=point_loads, side="before")
    at_2_after = shear_at(2.0, beam, reactions, point_loads=point_loads, side="after")
    at_6_before = shear_at(6.0, beam, reactions, point_loads=point_loads, side="before")
    at_6_after = shear_at(6.0, beam, reactions, point_loads=point_loads, side="after")
    assert abs(at_2_before - 11.25) < TOLERANCE
    assert abs(at_2_after - 1.25) < TOLERANCE
    assert abs(at_6_before - 1.25) < TOLERANCE
    assert abs(at_6_after - (-13.75)) < TOLERANCE


# ---------------------------------------------------------------------
# Multiple UDLs
# ---------------------------------------------------------------------


def test_multiple_udls_shear():
    """
    L = 10 m, UDL1 = 4 kN/m over [0,4], UDL2 = 6 kN/m over [6,10] (gap
    between them).

    Sum(M)_B = 0: RA*10 = (4*4)*(10-2) + (6*4)*(10-8) = 128 + 48 = 176 => RA = 17.6 kN
    Sum(Fy) = 0: RB = 40 - 17.6 = 22.4 kN

    V: [0,4]: 17.6-4x; [4,6] (gap): 1.6 constant; [6,10]: 1.6-6(x-6).
    No point loads => no jumps anywhere, only slope changes.
    """
    beam = Beam(length=10.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=4.0, start=0.0, end=4.0), UDL(magnitude=6.0, start=6.0, end=10.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)

    assert abs(shear_at(0.0, beam, reactions, udls=udls, side="after") - 17.6) < TOLERANCE
    assert abs(shear_at(4.0, beam, reactions, udls=udls) - 1.6) < TOLERANCE
    assert abs(shear_at(5.0, beam, reactions, udls=udls) - 1.6) < TOLERANCE  # gap, constant
    assert abs(shear_at(6.0, beam, reactions, udls=udls) - 1.6) < TOLERANCE
    assert abs(shear_at(10.0, beam, reactions, udls=udls, side="before") - (-22.4)) < TOLERANCE

    # No jump anywhere: before == after at every UDL boundary.
    for x in (4.0, 6.0):
        b = shear_at(x, beam, reactions, udls=udls, side="before")
        a = shear_at(x, beam, reactions, udls=udls, side="after")
        assert abs(b - a) < TOLERANCE


# ---------------------------------------------------------------------
# Diagram-level tests
# ---------------------------------------------------------------------


def test_shear_diagram_includes_jump_at_point_load():
    """shear_diagram() must contain both the before/after values at x=3 for case 1."""
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=3.0)]
    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    diagram = shear_diagram(beam, reactions, point_loads=point_loads, num_points=20)
    values_at_3 = sorted(p.shear for p in diagram if abs(p.x - 3.0) < TOLERANCE)

    assert len(values_at_3) == 2
    assert abs(values_at_3[0] - (-10.0)) < TOLERANCE
    assert abs(values_at_3[1] - 10.0) < TOLERANCE


def test_max_shear_utility():
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    reactions = calculate_reactions(beam, supports, udls=udls)

    diagram = shear_diagram(beam, reactions, udls=udls, num_points=50)
    peak = max_shear(diagram)

    assert abs(peak.shear - 30.0) < TOLERANCE  # |V| peaks at the supports, 30 kN


def test_max_shear_of_empty_diagram_raises():
    with pytest.raises(ValueError):
        max_shear([])


# ---------------------------------------------------------------------
# Invalid input cases
# ---------------------------------------------------------------------


def test_shear_at_rejects_x_outside_beam():
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    reactions = calculate_reactions(beam, supports)

    with pytest.raises(ValueError):
        shear_at(-0.1, beam, reactions)

    with pytest.raises(ValueError):
        shear_at(6.1, beam, reactions)


def test_shear_at_rejects_point_load_outside_beam():
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    reactions = calculate_reactions(beam, supports)
    bad_loads = [PointLoad(magnitude=10.0, position=8.0)]

    with pytest.raises(ValueError):
        shear_at(3.0, beam, reactions, point_loads=bad_loads)
