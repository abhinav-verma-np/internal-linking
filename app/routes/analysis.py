"""
POST endpoint that runs the existing Phase 1 + Phase 2 calculation
engine on a beam. This module contains no engineering formulas of its
own -- it only calls calculate_reactions(), shear_diagram(), and
moment_diagram() and shapes their output into JSON.
"""

from fastapi import APIRouter, HTTPException

from app.calculations.moment import max_moment, moment_diagram
from app.calculations.reactions import calculate_reactions
from app.calculations.shear import max_shear, shear_diagram
from app.schemas.analysis import BeamAnalysisRequest, BeamAnalysisResponse

router = APIRouter()


@router.post("/analyze", response_model=BeamAnalysisResponse)
def analyze_beam(request: BeamAnalysisRequest) -> BeamAnalysisResponse:
    """
    Analyze a simply supported beam: support reactions, shear force
    diagram, bending moment diagram, and their peak values.

    Raises:
        HTTPException(422): if the beam/support/load configuration is
            invalid -- wraps the ValueError raised by the calculation
            engine's own validation (e.g. wrong support count, a load
            outside the beam) so the client gets a clear error instead
            of a generic server crash.
    """
    try:
        reactions = calculate_reactions(
            request.beam,
            request.supports,
            request.point_loads,
            request.udls,
            request.uvls,
            request.point_moments,
        )
        shear_points = shear_diagram(
            request.beam,
            reactions,
            request.point_loads,
            request.udls,
            uvls=request.uvls,
            point_moments=request.point_moments,
        )
        moment_points = moment_diagram(
            request.beam,
            reactions,
            request.point_loads,
            request.udls,
            uvls=request.uvls,
            point_moments=request.point_moments,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return BeamAnalysisResponse(
        reactions=reactions,
        shear_diagram=shear_points,
        moment_diagram=moment_points,
        max_shear=max_shear(shear_points),
        max_moment=max_moment(moment_points),
    )
