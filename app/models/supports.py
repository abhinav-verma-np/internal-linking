"""
Support data models.

Version 1 models two classic support types used to build a simply
supported beam:

- PIN: restrains both vertical and horizontal movement (2 reaction
  components), but allows rotation.
- ROLLER: restrains vertical movement only (1 reaction component),
  and allows both rotation and horizontal sliding.

Version 1 only deals with vertical loads (point loads and distributed loads), so
the pin support's horizontal reaction is always zero and is not
modeled explicitly yet. Only vertical reactions are calculated.
"""

import math
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SupportType(str, Enum):
    """The kind of physical support restraining the beam."""

    PIN = "pin"
    ROLLER = "roller"
    FIXED = "fixed"


class Support(BaseModel):
    """
    A single support point on the beam.

    Attributes:
        support_type: Whether this is a PIN or ROLLER support.
        position: Distance from the beam's left end (x = 0) to this
            support, in meters (m). Must be >= 0 and finite.
    """

    model_config = ConfigDict(extra="forbid")

    support_type: SupportType
    position: float = Field(
        ge=0,
        description=(
            "Distance from the left end of the beam (x=0) to this "
            "support, in meters (m). Must be finite."
        ),
    )

    @field_validator("position")
    @classmethod
    def _check_position_finite(cls, v: float) -> float:
        """Ensure position is finite (not infinity)."""
        if math.isinf(v):
            raise ValueError("Support position must be finite (not infinity).")
        return v
