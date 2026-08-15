"""
Bending moment calculations.

Bending moment at a section of the beam is the sum of the moments of
every force to the LEFT of that section, taken about the section
itself: upward reactions contribute positively (sagging), downward
applied loads (point loads and UDLs) contribute negatively.

    M(x) = Sum(reaction * (x - reaction_position))
         - Sum(point_load * (x - load_position))
         - Sum(UDL contribution left of x)

Unlike shear, bending moment is continuous everywhere -- integrating
across a jump in shear smooths it out into a kink (a slope change),
never a jump in value. A UDL's contribution uses only the portion of
it lying to the left of x, acting at THAT portion's own centroid (not
the centroid of the whole UDL, unless x is past its end).
"""

from pydantic import BaseModel, ConfigDict

from app.calculations.common import (
    critical_positions,
    udl_left_extent,
    validate_loads_within_beam,
    validate_position_within_beam,
)
from app.calculations.reactions import Reaction
from app.models.beam import Beam
from app.models.loads import PointLoad, UDL


class MomentPoint(BaseModel):
    """A single (position, moment) sample on the bending moment diagram."""

    model_config = ConfigDict(extra="forbid")

    x: float
    moment: float


def moment_at(
    x: float,
    beam: Beam,
    reactions: list[Reaction],
    point_loads: list[PointLoad] | None = None,
    udls: list[UDL] | None = None,
) -> float:
    """
    Bending moment at position x.

    Args:
        x: Position along the beam, in meters (m). Must be within
            [0, beam.length].
        beam: The beam being analyzed.
        reactions: Support reactions, e.g. from calculate_reactions().
        point_loads: Point loads on the beam. Defaults to none.
        udls: Uniformly distributed loads on the beam. Defaults to none.

    Returns:
        Bending moment in kilonewton-meters (kNm). Positive = sagging,
        negative = hogging.

    Raises:
        ValueError: if x or any load lies outside the beam.
    """
    point_loads = point_loads or []
    udls = udls or []

    validate_position_within_beam(x, beam)
    validate_loads_within_beam(beam, point_loads, udls)

    reaction_moment = sum(
        r.magnitude * (x - r.position) - r.moment
        for r in reactions
        if r.position <= x
    )
    point_moment = sum(
        p.magnitude * (x - p.position) for p in point_loads if p.position <= x
    )
    udl_moment = 0.0
    for udl in udls:
        length, centroid = udl_left_extent(x, udl)
        if length > 0:
            udl_moment += udl.magnitude * length * (x - centroid)

    return reaction_moment - point_moment - udl_moment


def moment_diagram(
    beam: Beam,
    reactions: list[Reaction],
    point_loads: list[PointLoad] | None = None,
    udls: list[UDL] | None = None,
    num_points: int = 100,
) -> list[MomentPoint]:
    """
    Sample the bending moment diagram across the beam.

    Moment is continuous everywhere, so this returns exactly one value
    per x (no "before"/"after" split, unlike shear_diagram). Includes
    every critical position (beam ends, reaction positions, point load
    positions, UDL start/end positions) plus `num_points` evenly
    spaced samples in between, so both the exact kink locations and
    the overall curve shape (quadratic wherever a UDL acts) are
    represented.

    Raises:
        ValueError: if any load lies outside the beam.
    """
    point_loads = point_loads or []
    udls = udls or []

    validate_loads_within_beam(beam, point_loads, udls)

    even_samples = (
        [beam.length * i / (num_points - 1) for i in range(num_points)]
        if num_points > 1
        else [0.0, beam.length]
    )
    xs = sorted(
        set(critical_positions(beam, reactions, point_loads, udls)) | set(even_samples)
    )

    return [
        MomentPoint(x=x, moment=moment_at(x, beam, reactions, point_loads, udls))
        for x in xs
    ]


def max_moment(points: list[MomentPoint]) -> MomentPoint:
    """The diagram point with the largest bending moment magnitude."""
    if not points:
        raise ValueError("Cannot find the maximum moment of an empty diagram.")
    return max(points, key=lambda p: abs(p.moment))
