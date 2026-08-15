"""
Beam data model.

Defines the geometry of the beam being analyzed. Version 1 supports a
single straight beam of constant length, analyzed in a 2D plane and
loaded only in the vertical direction.
"""

from pydantic import BaseModel, ConfigDict, Field


class Beam(BaseModel):
    """
    The physical beam being analyzed.

    Attributes:
        length: Total length of the beam, in meters (m).
            Must be greater than 0.
    """

    model_config = ConfigDict(extra="forbid")

    length: float = Field(
        gt=0,
        description="Total length of the beam, in meters (m). Must be > 0.",
    )
