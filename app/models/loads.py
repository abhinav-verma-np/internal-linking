"""
Load data models.

Version 1 supports two load types:

- PointLoad: a single concentrated force applied at one location.
- UDL (Uniformly Distributed Load): a constant-intensity load spread
  over a portion (or all) of the beam.

Sign convention: in Version 1 every load magnitude is positive and
represents a downward-acting force (the standard "gravity load" case:
self-weight, an object resting on the beam, etc.). Support reactions
are calculated as positive-upward -- the direction they must act in
to hold a downward-loaded beam up.
"""

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PointLoad(BaseModel):
    """
    A single concentrated (downward) force applied at one point.

    Attributes:
        magnitude: Size of the force, in kilonewtons (kN).
            Must be > 0.
        position: Distance from the beam's left end (x = 0) to where
            the load is applied, in meters (m). Must be >= 0.
    """

    model_config = ConfigDict(extra="forbid")

    magnitude: float = Field(
        gt=0,
        description="Magnitude of the downward point load, in kilonewtons (kN).",
    )
    position: float = Field(
        ge=0,
        description=(
            "Distance from the left end of the beam (x=0) to the load, "
            "in meters (m)."
        ),
    )


class UDL(BaseModel):
    """
    A Uniformly Distributed Load: a constant-intensity downward load
    spread over a straight portion of the beam, from `start` to `end`.

    Attributes:
        magnitude: Intensity of the load, in kilonewtons per meter
            (kN/m). Must be > 0.
        start: Distance from the beam's left end (x = 0) to where the
            UDL begins, in meters (m). Must be >= 0.
        end: Distance from the beam's left end (x = 0) to where the
            UDL ends, in meters (m). Must be greater than `start`.
    """

    model_config = ConfigDict(extra="forbid")

    magnitude: float = Field(
        gt=0,
        description="Intensity of the distributed load, in kilonewtons per meter (kN/m).",
    )
    start: float = Field(
        ge=0,
        description=(
            "Distance from the left end of the beam (x=0) to the start "
            "of the UDL, in meters (m)."
        ),
    )
    end: float = Field(
        ge=0,
        description=(
            "Distance from the left end of the beam (x=0) to the end of "
            "the UDL, in meters (m)."
        ),
    )

    @model_validator(mode="after")
    def _check_start_before_end(self) -> "UDL":
        """Ensure the UDL spans a positive length (start must precede end)."""
        if self.start >= self.end:
            raise ValueError(
                f"UDL start position ({self.start} m) must be less than "
                f"its end position ({self.end} m)."
            )
        return self

    @property
    def length(self) -> float:
        """Length of beam the UDL acts over, in meters (m)."""
        return self.end - self.start

    @property
    def resultant_magnitude(self) -> float:
        """
        Total equivalent concentrated-load magnitude of this UDL, in
        kilonewtons (kN): intensity (kN/m) multiplied by length (m).

        This is the number you'd use in a Sum-of-Forces equation if
        you replaced the UDL with a single equivalent point load.
        """
        return self.magnitude * self.length

    @property
    def centroid_position(self) -> float:
        """
        Position of the resultant force of this UDL, in meters (m)
        from the beam's left end. For a *uniform* load this is simply
        the midpoint of [start, end].
        """
        return (self.start + self.end) / 2
