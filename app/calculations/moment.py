"""
Bending moment calculations.

Bending moment at a section of the beam is the sum of the moments of
every force to the LEFT of that section, taken about the section
itself: upward reactions contribute positively (sagging), downward
applied loads (point loads, UDLs, and UVLs) contribute negatively.
Concentrated applied moments create a jump in the bending moment diagram.

    M(x) = Sum(reaction * (x - reaction_position))
         - Sum(point_load * (x - load_position))
         - Sum(UDL contribution left of x)

Unlike shear, bending moment is continuous across point forces.
Concentrated moments create jumps; distributed-load contributions use
only the portion lying to the left of x.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.calculations.common import (
    critical_positions,
    udl_left_extent,
    uvl_left_moment,
    validate_loads_within_beam,
    validate_position_within_beam,
)
from app.calculations.reactions import Reaction
from app.models.beam import Beam
from app.models.loads import PointLoad, PointMoment, UDL, UVL

_JUMP_TOLERANCE = 1e-9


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
    uvls: list[UVL] | None = None,
    point_moments: list[PointMoment] | None = None,
    side: Literal["before", "after"] = "after",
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
        uvls: Linearly varying distributed loads on the beam. Defaults to none.
        point_moments: Applied couples in kNm; positive is counterclockwise.
            Defaults to none.
        side: At a concentrated moment, "before" excludes the moment and
            "after" includes it. Defaults to "after".

    Returns:
        Bending moment in kilonewton-meters (kNm). Positive = sagging,
        negative = hogging.

    Raises:
        ValueError: if x or any load lies outside the beam.
    """
    point_loads = point_loads or []
    udls = udls or []
    uvls = uvls or []
    point_moments = point_moments or []

    validate_position_within_beam(x, beam)
    validate_loads_within_beam(beam, point_loads, udls, uvls, point_moments)

    inclusive = side == "after"
    reaction_moment = sum(
        r.magnitude * (x - r.position)
        for r in reactions
        if r.position <= x
    )
    reaction_moment -= sum(
        r.moment
        for r in reactions
        if r.moment and (r.position <= x if inclusive else r.position < x)
    )
    point_moment = sum(
        p.magnitude * (x - p.position) for p in point_loads if p.position <= x
    )
    udl_moment = 0.0
    for udl in udls:
        length, centroid = udl_left_extent(x, udl)
        if length > 0:
            udl_moment += udl.magnitude * length * (x - centroid)
    uvl_moment = sum(uvl_left_moment(x, uvl) for uvl in uvls)
    applied_moment = sum(
        moment.magnitude
        for moment in point_moments
        if (moment.position <= x if inclusive else moment.position < x)
    )

    return (
        reaction_moment
        - point_moment
        - udl_moment
        - uvl_moment
        - applied_moment
    )


def moment_diagram(
    beam: Beam,
    reactions: list[Reaction],
    point_loads: list[PointLoad] | None = None,
    udls: list[UDL] | None = None,
    num_points: int = 100,
    uvls: list[UVL] | None = None,
    point_moments: list[PointMoment] | None = None,
) -> list[MomentPoint]:
    """
    Sample the bending moment diagram across the beam.

    Includes every critical position (beam ends, reaction positions,
    point load and moment positions, and distributed-load boundaries)
    plus `num_points` evenly spaced samples in between. Two values at
    the same x represent a jump caused by an applied or support moment.

    Raises:
        ValueError: if any load lies outside the beam.
    """
    point_loads = point_loads or []
    udls = udls or []
    uvls = uvls or []
    point_moments = point_moments or []

    validate_loads_within_beam(beam, point_loads, udls, uvls, point_moments)

    even_samples = (
        [beam.length * i / (num_points - 1) for i in range(num_points)]
        if num_points > 1
        else [0.0, beam.length]
    )
    xs = sorted(
        set(
            critical_positions(
                beam, reactions, point_loads, udls, uvls, point_moments
            )
        )
        | set(even_samples)
    )

    diagram: list[MomentPoint] = []
    for x in xs:
        before = moment_at(
            x, beam, reactions, point_loads, udls, uvls, point_moments, side="before"
        )
        after = moment_at(
            x, beam, reactions, point_loads, udls, uvls, point_moments, side="after"
        )
        if abs(before - after) < _JUMP_TOLERANCE:
            diagram.append(MomentPoint(x=x, moment=after))
        else:
            diagram.append(MomentPoint(x=x, moment=before))
            diagram.append(MomentPoint(x=x, moment=after))
    return diagram


def max_moment(points: list[MomentPoint]) -> MomentPoint:
    """The diagram point with the largest bending moment magnitude."""
    if not points:
        raise ValueError("Cannot find the maximum moment of an empty diagram.")
    return max(points, key=lambda p: abs(p.moment))
