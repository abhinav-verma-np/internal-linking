"""
Beam data model.

Defines the geometry of the beam being analyzed. Version 1 supports a
single straight beam of constant length, analyzed in a 2D plane and
loaded only in the vertical direction.
"""

import math
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Beam(BaseModel):
    """
    The physical beam being analyzed.

    Attributes:
        length: Total length of the beam, in meters (m).
            Must be greater than 0 and finite.
    """

    model_config = ConfigDict(extra="forbid")

    length: float = Field(
        gt=0,
        description="Total length of the beam, in meters (m). Must be > 0 and finite.",
    )

    @field_validator("length")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        """Ensure length is finite (not infinity)."""
        if math.isinf(v):
            raise ValueError("Beam length must be finite (not infinity).")
        return v
