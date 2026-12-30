"""
Request/response schemas for the beam analysis endpoint.

These compose the existing domain models (Beam, Support, PointLoad,
UDL) and calculation-engine output types (Reaction, ShearPoint,
MomentPoint) from Phase 1/2 rather than duplicating their fields --
the API layer's only new contribution is how these pieces are grouped
into one request and one response.
"""

from pydantic import BaseModel, ConfigDict, Field

from app.calculations.moment import MomentPoint
from app.calculations.reactions import Reaction
from app.calculations.shear import ShearPoint
from app.models.beam import Beam
from app.models.loads import PointLoad, PointMoment, UDL, UVL
from app.models.supports import Support


class BeamAnalysisRequest(BaseModel):
    """Everything needed to analyze one simply supported beam."""

    model_config = ConfigDict(extra="forbid")

    beam: Beam
    supports: list[Support]
    point_loads: list[PointLoad] = Field(default_factory=list)
    point_moments: list[PointMoment] = Field(default_factory=list)
    udls: list[UDL] = Field(default_factory=list)
    uvls: list[UVL] = Field(default_factory=list)


class BeamAnalysisResponse(BaseModel):
    """Full analysis result: reactions, shear/moment diagrams, and their peaks."""

    model_config = ConfigDict(extra="forbid")

    reactions: list[Reaction]
    shear_diagram: list[ShearPoint]
    moment_diagram: list[MomentPoint]
    max_shear: ShearPoint
    max_moment: MomentPoint
