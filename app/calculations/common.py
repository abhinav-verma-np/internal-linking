"""
Shared helpers for the shear and bending-moment calculations.

Phase 1's reactions.py is locked and intentionally left untouched --
this module exists purely for the two calculation modules new in
Phase 2 (shear.py, moment.py), so they don't duplicate these checks
between each other.
"""

from app.calculations.reactions import Reaction
from app.models.beam import Beam
from app.models.loads import PointLoad, PointMoment, UDL, UVL


def validate_loads_within_beam(
    beam: Beam,
    point_loads: list[PointLoad],
    udls: list[UDL],
    uvls: list[UVL] | None = None,
    point_moments: list[PointMoment] | None = None,
) -> None:
    """
    Check that every point load and distributed load lies within the beam's span.

    Raises:
        ValueError: describing the first problem found.
    """
    for load in point_loads:
        if not (0 <= load.position <= beam.length):
            raise ValueError(
                "Point load position must be between 0 m and "
                f"{beam.length} m (got {load.position} m)."
            )

    for udl in udls:
        if udl.start < 0 or udl.end > beam.length:
            raise ValueError(
                f"UDL must lie within the beam (0 m to {beam.length} m); "
                f"got {udl.start} m to {udl.end} m."
            )

    for uvl in uvls or []:
        if uvl.start < 0 or uvl.end > beam.length:
            raise ValueError(
                f"UVL must lie within the beam (0 m to {beam.length} m); "
                f"got {uvl.start} m to {uvl.end} m."
            )

    for moment in point_moments or []:
        if not (0 <= moment.position <= beam.length):
            raise ValueError(
                "Point moment position must be between 0 m and "
                f"{beam.length} m (got {moment.position} m)."
            )


def validate_position_within_beam(x: float, beam: Beam) -> None:
    """Check that a position x lies within the beam's span [0, length]."""
    if not (0 <= x <= beam.length):
        raise ValueError(
            f"Position must be between 0 m and {beam.length} m (got {x} m)."
        )


def udl_left_extent(x: float, udl: UDL) -> tuple[float, float]:
    """
    The (length, centroid) of the portion of `udl` lying at or to the
    left of position x -- used by both the shear and moment
    calculations to handle a UDL that the cut point falls inside of.

    Returns (0.0, x) if none of the UDL lies to the left of x (the
    centroid value is meaningless when length is 0, so x is returned
    as a harmless placeholder).
    """
    left_end = min(x, udl.end)
    length = max(0.0, left_end - udl.start)
    if length == 0.0:
        return 0.0, x
    return length, udl.start + length / 2


def uvl_left_resultant(x: float, uvl: UVL) -> float:
    """Resultant magnitude of the linearly varying load to the left of x."""
    length = max(0.0, min(x, uvl.end) - uvl.start)
    if length == 0:
        return 0.0
    slope = (uvl.end_intensity - uvl.start_intensity) / uvl.length
    return uvl.start_intensity * length + slope * length**2 / 2


def uvl_left_moment(x: float, uvl: UVL) -> float:
    """First moment about x of the varying load to the left of x."""
    length = max(0.0, min(x, uvl.end) - uvl.start)
    if length == 0:
        return 0.0
    slope = (uvl.end_intensity - uvl.start_intensity) / uvl.length
    arm_at_start = x - uvl.start
    return (
        uvl.start_intensity * (arm_at_start * length - length**2 / 2)
        + slope * (arm_at_start * length**2 / 2 - length**3 / 3)
    )


def critical_positions(
    beam: Beam,
    reactions: list[Reaction],
    point_loads: list[PointLoad],
    udls: list[UDL],
    uvls: list[UVL] | None = None,
    point_moments: list[PointMoment] | None = None,
) -> list[float]:
    """
    Positions where the shear or moment diagram has a kink or a jump:
    the beam's two ends, every reaction position, every point load
    position, and every distributed load's start/end position.
    """
    positions = {0.0, beam.length}
    positions.update(r.position for r in reactions)
    positions.update(p.position for p in point_loads)
    for u in udls:
        positions.add(u.start)
        positions.add(u.end)
    for u in uvls or []:
        positions.add(u.start)
        positions.add(u.end)
    positions.update(moment.position for moment in point_moments or [])
    return sorted(positions)
