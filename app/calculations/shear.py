"""
Shear force calculations.

Shear force at a section of the beam is the sum of every vertical
force to the LEFT of that section: upward reactions count positively,
downward applied loads (point loads, UDLs, and UVLs) count negatively.

    V(x) = Sum(upward reactions left of x) - Sum(downward loads left of x)

This is the same underlying idea as Phase 1's reaction equilibrium,
just evaluated at a moving cut point x instead of at the whole beam.

A point load (or a reaction) makes V JUMP at its own position -- the
force isn't "in effect" until you've cut past it. A UDL does not
cause a jump; it makes V change smoothly (linearly) as the cut moves
through it, because only part of the UDL's total force lies to the
left of the cut.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from app.calculations.common import (
    critical_positions,
    udl_left_extent,
    uvl_left_resultant,
    validate_loads_within_beam,
    validate_position_within_beam,
)
from app.calculations.reactions import Reaction
from app.models.beam import Beam
from app.models.loads import PointLoad, PointMoment, UDL, UVL

_JUMP_TOLERANCE = 1e-9


class ShearPoint(BaseModel):
    """A single (position, shear) sample on the shear force diagram."""

    model_config = ConfigDict(extra="forbid")

    x: float
    shear: float


def shear_at(
    x: float,
    beam: Beam,
    reactions: list[Reaction],
    point_loads: list[PointLoad] | None = None,
    udls: list[UDL] | None = None,
    side: Literal["before", "after"] = "after",
    uvls: list[UVL] | None = None,
    point_moments: list[PointMoment] | None = None,
) -> float:
    """
    Shear force at position x.

    Args:
        x: Position along the beam, in meters (m). Must be within
            [0, beam.length].
        beam: The beam being analyzed.
        reactions: Support reactions, e.g. from calculate_reactions().
        point_loads: Point loads on the beam. Defaults to none.
        udls: Uniformly distributed loads on the beam. Defaults to none.
        uvls: Linearly varying distributed loads on the beam. Defaults to none.
        side: At a position where a point load or reaction is applied,
            shear jumps -- "before" gives the value just to the left
            of x (V(x-), not yet including anything exactly at x),
            "after" gives the value just to the right (V(x+),
            including everything at x). Away from a jump, both sides
            give the same value.

    Returns:
        Shear force in kilonewtons (kN).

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
    if inclusive:
        reaction_sum = sum(r.magnitude for r in reactions if r.position <= x)
        point_load_sum = sum(p.magnitude for p in point_loads if p.position <= x)
    else:
        reaction_sum = sum(r.magnitude for r in reactions if r.position < x)
        point_load_sum = sum(p.magnitude for p in point_loads if p.position < x)

    udl_sum = sum(udl.magnitude * udl_left_extent(x, udl)[0] for udl in udls)
    uvl_sum = sum(uvl_left_resultant(x, uvl) for uvl in uvls)

    return reaction_sum - point_load_sum - udl_sum - uvl_sum


def shear_diagram(
    beam: Beam,
    reactions: list[Reaction],
    point_loads: list[PointLoad] | None = None,
    udls: list[UDL] | None = None,
    num_points: int = 100,
    uvls: list[UVL] | None = None,
    point_moments: list[PointMoment] | None = None,
) -> list[ShearPoint]:
    """
    Sample the shear force diagram across the beam.

    Includes every critical position (beam ends, reaction positions,
    point load positions, distributed-load start/end positions) plus `num_points`
    evenly spaced samples in between, so both the overall shape and
    every discontinuity are represented exactly. At a position with a
    jump, TWO points are produced at that same x (the "before" value,
    then the "after" value) so plotting the points in order draws the
    vertical jump correctly.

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

    diagram: list[ShearPoint] = []
    for x in xs:
        before = shear_at(
            x, beam, reactions, point_loads, udls, side="before",
            uvls=uvls, point_moments=point_moments,
        )
        after = shear_at(
            x, beam, reactions, point_loads, udls, side="after",
            uvls=uvls, point_moments=point_moments,
        )
        if abs(before - after) < _JUMP_TOLERANCE:
            diagram.append(ShearPoint(x=x, shear=after))
        else:
            diagram.append(ShearPoint(x=x, shear=before))
            diagram.append(ShearPoint(x=x, shear=after))
    return diagram


def max_shear(points: list[ShearPoint]) -> ShearPoint:
    """The diagram point with the largest shear magnitude."""
    if not points:
        raise ValueError("Cannot find the maximum shear of an empty diagram.")
    return max(points, key=lambda p: abs(p.shear))
