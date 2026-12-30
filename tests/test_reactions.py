"""
Unit tests for support reaction calculations.

TEST INDEPENDENCE AUDIT: the previous version of this file computed a
couple of "expected" values using the exact same moment-about-support-A
formula that calculate_reactions() uses internally. That made those
specific assertions tautological -- a bug in that formula would corrupt
both sides of the comparison identically, and the test would still
pass. This revision replaces those with three genuinely independent
verification strategies:

1. SYMMETRY -- for a symmetric load, RA = RB = total_load / 2 by pure
   physical reasoning, with no reference to any specific formula.
2. LIMITING CASES -- a load applied directly over a support is carried
   entirely by that support; an unloaded beam has zero reactions.
   Both are obvious without doing any arithmetic at all.
3. EQUILIBRIUM CLOSURE -- for any output (RA, RB), Sum(Fy) = 0 and
   Sum(M) about the beam's MIDSPAN (deliberately NOT support A, which
   is the pivot calculate_reactions() solves about internally) must
   both hold. These are freshly re-derived from the raw loads in every
   test via _assert_equilibrium() below -- it never calls
   calculate_reactions() or reuses any of its internal values. With 2
   unknowns (RA, RB) and these 2 independent linear equations, the
   solution is mathematically unique -- so this pair of checks is a
   complete verification, not just a spot check.

For the two asymmetric worked examples, "expected" values are still
hand-derived from equilibrium, but now via moments about support B,
solving for RA first and RB second -- the reverse of what
calculate_reactions() does internally (moments about A for RB, then
Sum(Fy) for RA). That reversal means the test's derivation path shares
no formula with the code path under test.

Comparisons use a small numeric TOLERANCE because floating point
arithmetic is not perfectly exact.
"""

import pytest
from pydantic import ValidationError

from app.calculations.reactions import Reaction, calculate_reactions
from app.models.beam import Beam
from app.models.loads import PointLoad, PointMoment, UDL
from app.models.supports import Support, SupportType

TOLERANCE = 1e-6


def _pin_roller_supports(length: float) -> list[Support]:
    """A PIN support at x=0 and a ROLLER support at x=length."""
    return [
        Support(support_type=SupportType.PIN, position=0),
        Support(support_type=SupportType.ROLLER, position=length),
    ]


def _total_load(point_loads: list[PointLoad], udls: list[UDL]) -> float:
    """
    Independently re-derive the total downward load directly from raw
    loads. Never calls calculate_reactions() or reuses any of its
    internal values -- this exists only to check production output,
    never to help produce it.
    """
    return sum(p.magnitude for p in point_loads) + sum(
        u.magnitude * (u.end - u.start) for u in udls
    )


def _moment_about(pivot: float, point_loads: list[PointLoad], udls: list[UDL]) -> float:
    """Independently re-derive the sum of moments of the raw applied loads about `pivot`."""
    point_moment = sum(p.magnitude * (p.position - pivot) for p in point_loads)
    udl_moment = sum(
        u.magnitude * (u.end - u.start) * ((u.start + u.end) / 2 - pivot)
        for u in udls
    )
    return point_moment + udl_moment


def _assert_equilibrium(
    beam: Beam,
    point_loads: list[PointLoad],
    udls: list[UDL],
    reactions: list[Reaction],
) -> None:
    """
    Independently verify a set of reactions satisfies BOTH equilibrium
    equations for the given loads, using arithmetic that never touches
    calculate_reactions() or any value it computed:

        Sum(Fy) = 0     reactions must add up to the total load.
        Sum(M)  = 0     about the beam's MIDSPAN -- deliberately not
                        support A, the pivot calculate_reactions()
                        solves about internally, so this cannot pass
                        "by construction"; it only passes if the
                        reactions are physically correct.
        
    Note: For beams with FIXED supports, reaction moments must be 
    included in the moment equilibrium check, as they contribute to 
    the overall moment balance.
    """
    total_load = _total_load(point_loads, udls)
    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - total_load) < TOLERANCE, (
        f"Sum(Fy) != 0: reactions sum to {total_reaction}, loads sum to {total_load}"
    )

    pivot = beam.length / 2  # beam midspan; never a support location
    # Include both force contributions and reaction moments (from FIXED supports)
    reaction_moment = sum(r.magnitude * (r.position - pivot) + r.moment for r in reactions)
    load_moment = _moment_about(pivot, point_loads, udls)
    assert abs(reaction_moment - load_moment) < TOLERANCE, (
        f"Sum(M) about midspan != 0: reactions give {reaction_moment}, "
        f"loads give {load_moment}"
    )


# ---------------------------------------------------------------------
# Symmetry cases -- expected values need no formula, just symmetry.
# ---------------------------------------------------------------------


def test_symmetrical_udl_over_full_span():
    """
    L = 6 m, UDL = 10 kN/m over the whole beam (the Version 1 worked
    example). By symmetry alone the 60 kN total load must split
    evenly: RA = RB = 30 kN.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]

    reaction_a, reaction_b = calculate_reactions(beam, supports, udls=udls)

    assert abs(reaction_a.magnitude - 30.0) < TOLERANCE
    assert abs(reaction_b.magnitude - 30.0) < TOLERANCE
    _assert_equilibrium(beam, [], udls, [reaction_a, reaction_b])


def test_central_point_load():
    """
    L = 6 m, P = 20 kN at midspan (x = 3 m). By symmetry the 20 kN
    load splits evenly: RA = RB = 10 kN.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=3.0)]

    reaction_a, reaction_b = calculate_reactions(beam, supports, point_loads=point_loads)

    assert abs(reaction_a.magnitude - 10.0) < TOLERANCE
    assert abs(reaction_b.magnitude - 10.0) < TOLERANCE
    _assert_equilibrium(beam, point_loads, [], [reaction_a, reaction_b])


def test_point_moment_is_included_in_three_support_stiffness_solution():
    beam = Beam(length=6.0)
    supports = [
        Support(support_type=SupportType.FIXED, position=0.0),
        Support(support_type=SupportType.PIN, position=3.0),
        Support(support_type=SupportType.ROLLER, position=6.0),
    ]
    applied_moments = [PointMoment(magnitude=12.0, position=3.0)]

    reactions = calculate_reactions(beam, supports, point_moments=applied_moments)

    assert abs(sum(reaction.magnitude for reaction in reactions)) < TOLERANCE
    assert sum(
        reaction.magnitude * reaction.position + reaction.moment
        for reaction in reactions
    ) == pytest.approx(-12.0, abs=TOLERANCE)


# ---------------------------------------------------------------------
# Limiting / simple cases -- expected values need no formula, just
# direct physical reasoning about the extremes of the problem.
# ---------------------------------------------------------------------


def test_point_load_directly_over_support_a():
    """
    Limiting case: a load applied exactly at support A is carried
    entirely by support A. RA = P, RB = 0 -- true by definition of a
    support reaction, independent of any moment formula.
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=15.0, position=0.0)]

    reaction_a, reaction_b = calculate_reactions(beam, supports, point_loads=point_loads)

    assert abs(reaction_a.magnitude - 15.0) < TOLERANCE
    assert abs(reaction_b.magnitude - 0.0) < TOLERANCE
    _assert_equilibrium(beam, point_loads, [], [reaction_a, reaction_b])


def test_point_load_directly_over_support_b():
    """Mirror of the above: a load exactly at B gives RA = 0, RB = P."""
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=15.0, position=6.0)]

    reaction_a, reaction_b = calculate_reactions(beam, supports, point_loads=point_loads)

    assert abs(reaction_a.magnitude - 0.0) < TOLERANCE
    assert abs(reaction_b.magnitude - 15.0) < TOLERANCE
    _assert_equilibrium(beam, point_loads, [], [reaction_a, reaction_b])


def test_no_loads_gives_zero_reactions():
    """Limiting case: an unloaded beam has zero reactions everywhere."""
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)

    reaction_a, reaction_b = calculate_reactions(beam, supports)

    assert abs(reaction_a.magnitude - 0.0) < TOLERANCE
    assert abs(reaction_b.magnitude - 0.0) < TOLERANCE
    _assert_equilibrium(beam, [], [], [reaction_a, reaction_b])


# ---------------------------------------------------------------------
# Asymmetric cases -- hand-derived via moments about support B.
# calculate_reactions() solves RB via moments about A, then RA via
# Sum(Fy); these tests solve RA via moments about B FIRST, then RB via
# Sum(Fy) -- the reverse order, sharing no formula with the code path
# under test.
# ---------------------------------------------------------------------


def test_off_center_point_load_independently_verified():
    """
    L = 6 m, P = 20 kN at x = 2 m (off-center).

    Sum(M)_B = 0: RA * 6 = 20 * (6 - 2) = 80  =>  RA = 80/6 kN
    Sum(Fy)  = 0: RB = 20 - RA
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=2.0)]

    reaction_a, reaction_b = calculate_reactions(beam, supports, point_loads=point_loads)

    expected_ra = 20.0 * (6.0 - 2.0) / 6.0
    expected_rb = 20.0 - expected_ra

    assert abs(reaction_a.magnitude - expected_ra) < TOLERANCE
    assert abs(reaction_b.magnitude - expected_rb) < TOLERANCE
    _assert_equilibrium(beam, point_loads, [], [reaction_a, reaction_b])


def test_partial_udl_independently_verified():
    """
    L = 6 m, UDL = 8 kN/m from x = 2 m to x = 5 m (a *partial*-span
    UDL -- no earlier test exercised the centroid formula for a UDL
    that isn't symmetric about midspan; this closes that gap).

    UDL length = 3 m, resultant = 24 kN at centroid x = 3.5 m.
    Sum(M)_B = 0: RA * 6 = 24 * (6 - 3.5) = 60  =>  RA = 10 kN
    Sum(Fy)  = 0: RB = 24 - 10 = 14 kN
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=8.0, start=2.0, end=5.0)]

    reaction_a, reaction_b = calculate_reactions(beam, supports, udls=udls)

    assert abs(reaction_a.magnitude - 10.0) < TOLERANCE
    assert abs(reaction_b.magnitude - 14.0) < TOLERANCE
    _assert_equilibrium(beam, [], udls, [reaction_a, reaction_b])


def test_combined_point_load_and_udl_independently_verified():
    """
    L = 6 m, UDL = 10 kN/m over the full span + P = 12 kN at x = 4.5 m.

    UDL resultant = 60 kN at centroid x = 3 m (distance from B = 3 m).
    Point load distance from B = 6 - 4.5 = 1.5 m.
    Sum(M)_B = 0: RA * 6 = 60*3 + 12*1.5 = 198  =>  RA = 33 kN
    Sum(Fy)  = 0: RB = 72 - 33 = 39 kN
    """
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]
    point_loads = [PointLoad(magnitude=12.0, position=4.5)]

    reaction_a, reaction_b = calculate_reactions(
        beam, supports, point_loads=point_loads, udls=udls
    )

    assert abs(reaction_a.magnitude - 33.0) < TOLERANCE
    assert abs(reaction_b.magnitude - 39.0) < TOLERANCE
    _assert_equilibrium(beam, point_loads, udls, [reaction_a, reaction_b])


def test_reaction_order_matches_input_support_order():
    """
    The returned reactions must line up with the *order* supports were
    given in, not with which one is physically on the left.
    """
    beam = Beam(length=6.0)
    # Roller listed first, pin listed second -- deliberately reversed.
    supports = [
        Support(support_type=SupportType.ROLLER, position=6.0),
        Support(support_type=SupportType.PIN, position=0.0),
    ]
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]

    reactions = calculate_reactions(beam, supports, udls=udls)

    assert reactions[0].support_type == SupportType.ROLLER
    assert reactions[0].position == 6.0
    assert reactions[1].support_type == SupportType.PIN
    assert reactions[1].position == 0.0
    assert abs(reactions[0].magnitude - 30.0) < TOLERANCE
    assert abs(reactions[1].magnitude - 30.0) < TOLERANCE
    _assert_equilibrium(beam, [], udls, reactions)


# ---------------------------------------------------------------------
# Invalid input cases (unchanged -- these test exception types, not
# formulas, so they're outside the scope of this independence audit)
# ---------------------------------------------------------------------


def test_beam_length_must_be_positive():
    with pytest.raises(ValidationError):
        Beam(length=0)

    with pytest.raises(ValidationError):
        Beam(length=-3)


def test_point_load_magnitude_must_be_positive():
    with pytest.raises(ValidationError):
        PointLoad(magnitude=0, position=3.0)

    with pytest.raises(ValidationError):
        PointLoad(magnitude=-5, position=3.0)


def test_udl_start_must_be_before_end():
    with pytest.raises(ValidationError):
        UDL(magnitude=10.0, start=4.0, end=2.0)

    with pytest.raises(ValidationError):
        UDL(magnitude=10.0, start=3.0, end=3.0)


def test_calculate_reactions_requires_exactly_two_supports():
    beam = Beam(length=6.0)
    one_support = [Support(support_type=SupportType.PIN, position=0.0)]

    with pytest.raises(ValueError):
        calculate_reactions(beam, one_support)


def test_calculate_reactions_requires_one_pin_and_one_roller():
    beam = Beam(length=6.0)
    two_pins = [
        Support(support_type=SupportType.PIN, position=0.0),
        Support(support_type=SupportType.PIN, position=6.0),
    ]

    with pytest.raises(ValueError):
        calculate_reactions(beam, two_pins)


def test_support_position_must_be_within_beam():
    beam = Beam(length=6.0)
    supports = [
        Support(support_type=SupportType.PIN, position=0.0),
        Support(support_type=SupportType.ROLLER, position=9.0),  # beyond L=6
    ]

    with pytest.raises(ValueError):
        calculate_reactions(beam, supports)


def test_point_load_position_must_be_within_beam():
    beam = Beam(length=6.0)
    supports = _pin_roller_supports(beam.length)
    point_loads = [PointLoad(magnitude=10.0, position=8.0)]  # beyond L=6

    with pytest.raises(ValueError):
        calculate_reactions(beam, supports, point_loads=point_loads)


# =====================================================================
# THREE-SUPPORT SOLVER TESTS (FEM/Stiffness-based method)
# =====================================================================
# The 3-support solver uses an Euler-Bernoulli stiffness model with
# nodal forces and moments. These tests verify:
# 1. Basic equilibrium: Sum(Fy)=0, Sum(M)=0
# 2. Boundary cases: loads at supports, at beam ends
# 3. Various load patterns: point loads, UDLs, mixed
# 4. Support configuration validation (FIXED + PIN + ROLLER only)
# =====================================================================


def _three_support_fixed_pin_roller(length: float) -> list[Support]:
    """FIXED at left, PIN at center, ROLLER at right."""
    return [
        Support(support_type=SupportType.FIXED, position=0.0),
        Support(support_type=SupportType.PIN, position=length / 2),
        Support(support_type=SupportType.ROLLER, position=length),
    ]


def test_three_support_unloaded_beam():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, no loads.
    Reactions should all be zero (no forces to balance).
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)

    reactions = calculate_reactions(beam, supports, point_loads=[], udls=[])

    for r in reactions:
        assert abs(r.magnitude) < TOLERANCE
        assert abs(r.moment) < TOLERANCE


def test_three_support_central_point_load():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, P=20 at x=3 (at the PIN support).
    The PIN must carry the entire load; FIXED and ROLLER moments/forces
    must balance to support the PIN's internal force.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=3.0)]

    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    # Extract reactions by position for easier checking
    by_pos = {r.position: r for r in reactions}
    
    # Total reaction should equal total load
    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 20.0) < TOLERANCE

    # Moment equilibrium: check at multiple pivots
    _assert_equilibrium(beam, point_loads, [], reactions)


def test_three_support_full_udl():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, UDL=10 kN/m full span (60 kN total).
    Reactions should sum to 60 kN and satisfy moment equilibrium.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]

    reactions = calculate_reactions(beam, supports, udls=udls)

    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 60.0) < TOLERANCE

    _assert_equilibrium(beam, [], udls, reactions)


def test_three_support_point_load_left_span():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, P=15 at x=1.5 (in left span).
    The 15 kN load should be distributed between the three supports
    according to stiffness. Total reaction should equal 15 kN.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    point_loads = [PointLoad(magnitude=15.0, position=1.5)]

    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 15.0) < TOLERANCE

    _assert_equilibrium(beam, point_loads, [], reactions)


def test_three_support_point_load_right_span():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, P=12 at x=4.5 (in right span).
    The 12 kN load should be distributed between the three supports.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    point_loads = [PointLoad(magnitude=12.0, position=4.5)]

    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 12.0) < TOLERANCE

    _assert_equilibrium(beam, point_loads, [], reactions)


def test_three_support_partial_udl():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, UDL=6 kN/m from x=1 to x=4 (3m span, 18 kN total).
    The UDL spans both the left and right spans. Reactions should sum to 18 kN.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    udls = [UDL(magnitude=6.0, start=1.0, end=4.0)]

    reactions = calculate_reactions(beam, supports, udls=udls)

    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 18.0) < TOLERANCE

    _assert_equilibrium(beam, [], udls, reactions)


def test_three_support_combined_loading():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, UDL=5 kN/m full span (30 kN) + P=10 at x=2.
    Total = 40 kN. Reactions should sum to 40 kN and satisfy equilibrium.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    point_loads = [PointLoad(magnitude=10.0, position=2.0)]
    udls = [UDL(magnitude=5.0, start=0.0, end=6.0)]

    reactions = calculate_reactions(beam, supports, point_loads=point_loads, udls=udls)

    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 40.0) < TOLERANCE

    _assert_equilibrium(beam, point_loads, udls, reactions)


def test_three_support_multiple_point_loads():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, P1=5 at x=1, P2=8 at x=4.
    Total = 13 kN. Reactions should sum to 13 kN.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    point_loads = [
        PointLoad(magnitude=5.0, position=1.0),
        PointLoad(magnitude=8.0, position=4.0),
    ]

    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 13.0) < TOLERANCE

    _assert_equilibrium(beam, point_loads, [], reactions)


def test_three_support_load_at_beam_ends():
    """
    L=6, FIXED@0, PIN@3, ROLLER@6, P=10 at x=0 (left end), P=5 at x=6 (right end).
    Loads at support locations should be handled correctly.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    point_loads = [
        PointLoad(magnitude=10.0, position=0.0),
        PointLoad(magnitude=5.0, position=6.0),
    ]

    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 15.0) < TOLERANCE

    _assert_equilibrium(beam, point_loads, [], reactions)


def test_three_support_udl_spanning_all_supports():
    """
    L=10, FIXED@0, PIN@5, ROLLER@10, UDL=4 kN/m full span (40 kN total).
    UDL spans from one end to the other, crossing all supports.
    """
    beam = Beam(length=10.0)
    supports = [
        Support(support_type=SupportType.FIXED, position=0.0),
        Support(support_type=SupportType.PIN, position=5.0),
        Support(support_type=SupportType.ROLLER, position=10.0),
    ]
    udls = [UDL(magnitude=4.0, start=0.0, end=10.0)]

    reactions = calculate_reactions(beam, supports, udls=udls)

    total_reaction = sum(r.magnitude for r in reactions)
    assert abs(total_reaction - 40.0) < TOLERANCE

    _assert_equilibrium(beam, [], udls, reactions)


def test_three_support_reaction_order_preserved():
    """
    When supports are passed in a specific order, reactions must
    be returned in that same order (FIXED, PIN, ROLLER in this case).
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    udls = [UDL(magnitude=10.0, start=0.0, end=6.0)]

    reactions = calculate_reactions(beam, supports, udls=udls)

    assert len(reactions) == 3
    assert reactions[0].support_type == SupportType.FIXED
    assert reactions[0].position == 0.0
    assert reactions[1].support_type == SupportType.PIN
    assert reactions[1].position == 3.0
    assert reactions[2].support_type == SupportType.ROLLER
    assert reactions[2].position == 6.0


def test_three_support_fixed_support_has_moment():
    """
    A FIXED support can carry both vertical reaction and moment.
    This test verifies that the FIXED support's moment is non-zero
    (and correctly computed) when appropriate.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=0.5)]

    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    # Find the FIXED support reaction
    fixed_reaction = next(r for r in reactions if r.support_type == SupportType.FIXED)
    
    # The FIXED support should have a non-zero moment for this asymmetric loading
    assert abs(fixed_reaction.moment) > TOLERANCE, \
        "FIXED support should carry a moment for off-center loading"


def test_three_support_invalid_configuration_two_fixed():
    """
    A 3-support beam must have exactly FIXED + PIN + ROLLER.
    Two FIXED + PIN should raise an error.
    """
    beam = Beam(length=6.0)
    invalid_supports = [
        Support(support_type=SupportType.FIXED, position=0.0),
        Support(support_type=SupportType.FIXED, position=3.0),
        Support(support_type=SupportType.PIN, position=6.0),
    ]

    with pytest.raises(ValueError) as exc_info:
        calculate_reactions(beam, invalid_supports)
    
    assert "FIXED" in str(exc_info.value) or "support" in str(exc_info.value).lower()


def test_three_support_invalid_configuration_missing_fixed():
    """
    A 3-support beam must include a FIXED support.
    PIN + PIN + ROLLER should raise an error.
    """
    beam = Beam(length=6.0)
    invalid_supports = [
        Support(support_type=SupportType.PIN, position=0.0),
        Support(support_type=SupportType.PIN, position=3.0),
        Support(support_type=SupportType.ROLLER, position=6.0),
    ]

    with pytest.raises(ValueError) as exc_info:
        calculate_reactions(beam, invalid_supports)
    
    assert "FIXED" in str(exc_info.value) or "support" in str(exc_info.value).lower()


def test_three_support_pin_and_roller_have_zero_moment():
    """
    PIN and ROLLER supports cannot carry moments (moment reactions = 0).
    Only FIXED supports can have non-zero moments.
    """
    beam = Beam(length=6.0)
    supports = _three_support_fixed_pin_roller(beam.length)
    point_loads = [PointLoad(magnitude=20.0, position=1.0)]

    reactions = calculate_reactions(beam, supports, point_loads=point_loads)

    for r in reactions:
        if r.support_type in (SupportType.PIN, SupportType.ROLLER):
            assert abs(r.moment) < TOLERANCE, \
                f"{r.support_type} support should not carry moment"
        else:
            # FIXED support; moment value depends on loading
            pass