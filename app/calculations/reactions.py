"""
Support reaction calculations.

A statically determinate simply supported beam (one PIN support + one
ROLLER support, loaded only by vertical forces) has exactly two
unknown vertical reactions. They are found from the two static
equilibrium equations:

    Sum(Fy) = 0   The sum of all vertical forces on the beam is zero.
    Sum(M)  = 0   The sum of all moments about any point is zero.

This module applies those two equations to any combination of point
loads and uniformly distributed loads (UDLs).
"""

from pydantic import BaseModel, ConfigDict, Field

from app.models.beam import Beam
from app.models.loads import PointLoad, UDL
from app.models.supports import Support, SupportType


class Reaction(BaseModel):
    """
    The calculated reaction force at a single support.

    Attributes:
        position: Location of the support, in meters (m) from the
            beam's left end.
        support_type: The type of support (PIN or ROLLER).
        magnitude: Vertical reaction force, in kilonewtons (kN).
            Positive means upward -- the direction a reaction must act
            in to hold up a downward-loaded beam.
    """

    model_config = ConfigDict(extra="forbid")

    position: float
    support_type: SupportType
    magnitude: float = Field(
        description="Vertical reaction force, in kN. Positive = upward."
    )
    moment: float = Field(
        default=0.0,
        description="Support reaction moment, in kNm. Non-zero only for a fixed support.",
    )


def _validate_system(
    beam: Beam,
    supports: list[Support],
    point_loads: list[PointLoad],
    udls: list[UDL],
) -> None:
    """
    Check that a beam, its supports, and its loads together describe
    a valid, statically determinate simply supported beam.

    Raises:
        ValueError: describing the first problem found, in engineering
            terms the caller can act on.
    """
    if len(supports) not in (2, 3):
        raise ValueError(
            "A beam needs 2 supports, with an optional third support "
            f"(got {len(supports)})."
        )

    types = {support.support_type for support in supports}
    if len(supports) == 2 and types != {SupportType.PIN, SupportType.ROLLER}:
        raise ValueError(
            "A two-support beam needs exactly one PIN support and "
            "one ROLLER support."
        )
    if len(supports) == 3 and types != {
        SupportType.FIXED,
        SupportType.PIN,
        SupportType.ROLLER,
    }:
        raise ValueError(
            "A three-support beam needs one FIXED, one PIN, and one "
            "ROLLER support."
        )

    positions = [support.position for support in supports]
    if len(set(positions)) != len(positions):
        raise ValueError(
            "Supports must be at different positions."
        )

    for support in supports:
        if not (0 <= support.position <= beam.length):
            raise ValueError(
                f"Support position must be between 0 m and {beam.length} m "
                f"(got {support.position} m)."
            )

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


def _solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Solve a dense linear system using partial-pivot elimination."""
    size = len(vector)
    augmented = [row[:] + [vector[index]] for index, row in enumerate(matrix)]

    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise ValueError("Support arrangement is unstable and cannot restrain the beam.")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        for row in range(column + 1, size):
            factor = augmented[row][column] / augmented[column][column]
            for entry in range(column, size + 1):
                augmented[row][entry] -= factor * augmented[column][entry]

    solution = [0.0] * size
    for row in range(size - 1, -1, -1):
        solution[row] = (
            augmented[row][size]
            - sum(augmented[row][column] * solution[column] for column in range(row + 1, size))
        ) / augmented[row][row]
    return solution


def _calculate_three_support_reactions(
    beam: Beam,
    supports: list[Support],
    point_loads: list[PointLoad],
    udls: list[UDL],
) -> list[Reaction]:
    """Use an Euler--Bernoulli stiffness model for fixed/pin/roller beams.

    Every span uses the same EI, so its numerical value cancels out of the
    reaction solution. Nodes are added at all loads and support locations,
    which makes the distributed-load vector exact for each element.
    """
    nodes = sorted({
        0.0,
        beam.length,
        *(support.position for support in supports),
        *(load.position for load in point_loads),
        *(udl.start for udl in udls),
        *(udl.end for udl in udls),
    })
    node_index = {position: index for index, position in enumerate(nodes)}
    dof_count = 2 * len(nodes)
    stiffness = [[0.0] * dof_count for _ in range(dof_count)]
    loads = [0.0] * dof_count

    for element, (left, right) in enumerate(zip(nodes, nodes[1:])):
        span = right - left
        local = (
            (12 / span**3, 6 / span**2, -12 / span**3, 6 / span**2),
            (6 / span**2, 4 / span, -6 / span**2, 2 / span),
            (-12 / span**3, -6 / span**2, 12 / span**3, -6 / span**2),
            (6 / span**2, 2 / span, -6 / span**2, 4 / span),
        )
        indices = (2 * element, 2 * element + 1, 2 * element + 2, 2 * element + 3)
        for row in range(4):
            for column in range(4):
                stiffness[indices[row]][indices[column]] += local[row][column]

        intensity = sum(udl.magnitude for udl in udls if udl.start <= left and right <= udl.end)
        if intensity:
            equivalent_loads = (
                -intensity * span / 2,
                -intensity * span**2 / 12,
                -intensity * span / 2,
                intensity * span**2 / 12,
            )
            for index, value in zip(indices, equivalent_loads):
                loads[index] += value

    for load in point_loads:
        loads[2 * node_index[load.position]] -= load.magnitude

    constrained = {2 * node_index[support.position] for support in supports}
    constrained.update(
        2 * node_index[support.position] + 1
        for support in supports
        if support.support_type == SupportType.FIXED
    )
    free = [index for index in range(dof_count) if index not in constrained]
    reduced_stiffness = [[stiffness[row][column] for column in free] for row in free]
    displacement = [0.0] * dof_count
    for index, value in zip(free, _solve_linear_system(reduced_stiffness, [loads[row] for row in free])):
        displacement[index] = value

    residual = [
        sum(stiffness[row][column] * displacement[column] for column in range(dof_count)) - loads[row]
        for row in range(dof_count)
    ]
    return [
        Reaction(
            position=support.position,
            support_type=support.support_type,
            magnitude=residual[2 * node_index[support.position]],
            moment=(
                residual[2 * node_index[support.position] + 1]
                if support.support_type == SupportType.FIXED
                else 0.0
            ),
        )
        for support in supports
    ]


def calculate_reactions(
    beam: Beam,
    supports: list[Support],
    point_loads: list[PointLoad] | None = None,
    udls: list[UDL] | None = None,
) -> list[Reaction]:
    """
    Calculate the vertical support reactions for a simply supported
    beam under any combination of point loads and UDLs.

    Method:
        1. Sum(M) = 0 about the first support: taking moments about
           that support makes its own reaction disappear from the
           equation (its moment arm about itself is zero), leaving one
           equation in one unknown -- the second support's reaction.
        2. Sum(Fy) = 0: once the second reaction is known, the first
           is whatever is left over so the vertical forces balance.

    Args:
        beam: The beam being analyzed.
        supports: Exactly two supports (one PIN, one ROLLER).
        point_loads: Point loads on the beam. Defaults to none.
        udls: Uniformly distributed loads on the beam. Defaults to none.

    Returns:
        A list of two Reaction objects, in the same order as
        `supports` was given (reactions[0] corresponds to supports[0],
        and so on) -- regardless of which support is physically on the
        left or right.

    Raises:
        ValueError: if the beam/support/load configuration is invalid.
    """
    point_loads = point_loads or []
    udls = udls or []

    _validate_system(beam, supports, point_loads, udls)

    if len(supports) == 3:
        return _calculate_three_support_reactions(
            beam, supports, point_loads, udls
        )

    support_a, support_b = supports
    xa, xb = support_a.position, support_b.position

    # Sum(Fy) = 0 source: total downward force every load applies.
    total_load = sum(load.magnitude for load in point_loads) + sum(
        udl.resultant_magnitude for udl in udls
    )

    # Sum(M) = 0 about support A: sum of (load magnitude x distance
    # from A) for every load, point or distributed.
    moment_about_a = sum(
        load.magnitude * (load.position - xa) for load in point_loads
    ) + sum(udl.resultant_magnitude * (udl.centroid_position - xa) for udl in udls)

    # Solve Sum(M)_A = 0 for the reaction at B:
    #   R_b * (xb - xa) = moment_about_a
    reaction_b_magnitude = moment_about_a / (xb - xa)

    # Solve Sum(Fy) = 0 for the reaction at A:
    #   R_a + R_b = total_load
    reaction_a_magnitude = total_load - reaction_b_magnitude

    return [
        Reaction(
            position=xa,
            support_type=support_a.support_type,
            magnitude=reaction_a_magnitude,
        ),
        Reaction(
            position=xb,
            support_type=support_b.support_type,
            magnitude=reaction_b_magnitude,
        ),
    ]
