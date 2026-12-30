"""
Load data models.

Version 1 supports three load types:

- PointLoad: a single concentrated force applied at one location.
- UDL (Uniformly Distributed Load): a constant-intensity load spread
  over a portion (or all) of the beam.
- UVL: a linearly varying intensity over a portion of the beam.

Sign convention: in Version 1 every load magnitude is positive and
represents a downward-acting force (the standard "gravity load" case:
self-weight, an object resting on the beam, etc.). Support reactions
are calculated as positive-upward -- the direction they must act in
to hold a downward-loaded beam up.
"""

import math
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class UVL(BaseModel):
    """A linearly varying downward load over a segment of the beam."""

    model_config = ConfigDict(extra="forbid")

    start_intensity: float = Field(
        ge=0,
        description="Load intensity at start, in kN/m. Must be finite.",
    )
    end_intensity: float = Field(
        ge=0,
        description="Load intensity at end, in kN/m. Must be finite.",
    )
    start: float = Field(ge=0, description="Start position in meters (m).")
    end: float = Field(gt=0, description="End position in meters (m).")

    @field_validator("start_intensity", "end_intensity", "start", "end")
    @classmethod
    def _check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("UVL values must be finite.")
        return value

    @model_validator(mode="after")
    def _check_geometry_and_intensity(self) -> "UVL":
        if self.start >= self.end:
            raise ValueError("UVL start position must be less than its end position.")
        if self.start_intensity == 0 and self.end_intensity == 0:
            raise ValueError("At least one UVL end intensity must be greater than zero.")
        return self

    @property
    def length(self) -> float:
        return self.end - self.start

    @property
    def resultant_magnitude(self) -> float:
        return self.length * (self.start_intensity + self.end_intensity) / 2

    @property
    def centroid_position(self) -> float:
        """Position of the load resultant, obtained from its first moment."""
        return self.start + self.length * (
            self.start_intensity + 2 * self.end_intensity
        ) / (3 * (self.start_intensity + self.end_intensity))


class PointLoad(BaseModel):
    """
    A single concentrated (downward) force applied at one point.

    Attributes:
        magnitude: Size of the force, in kilonewtons (kN).
            Must be > 0 and finite.
        position: Distance from the beam's left end (x = 0) to where
            the load is applied, in meters (m). Must be >= 0 and finite.
    """

    model_config = ConfigDict(extra="forbid")

    magnitude: float = Field(
        gt=0,
        description="Magnitude of the downward point load, in kilonewtons (kN). Must be finite.",
    )
    position: float = Field(
        ge=0,
        description=(
            "Distance from the left end of the beam (x=0) to the load, "
            "in meters (m). Must be finite."
        ),
    )

    @field_validator("magnitude")
    @classmethod
    def _check_magnitude_finite(cls, v: float) -> float:
        """Ensure magnitude is finite (not infinity)."""
        if math.isinf(v):
            raise ValueError("Point load magnitude must be finite (not infinity).")
        return v

    @field_validator("position")
    @classmethod
    def _check_position_finite(cls, v: float) -> float:
        """Ensure position is finite (not infinity)."""
        if math.isinf(v):
            raise ValueError("Point load position must be finite (not infinity).")
        return v


class PointMoment(BaseModel):
    """A concentrated applied moment; positive is counterclockwise."""

    model_config = ConfigDict(extra="forbid")

    magnitude: float = Field(
        description="Applied moment in kNm. Positive = counterclockwise.",
    )
    position: float = Field(
        ge=0,
        description="Distance from the left end of the beam, in meters (m).",
    )

    @field_validator("magnitude", "position")
    @classmethod
    def _check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Point moment values must be finite.")
        return value


class UDL(BaseModel):
    """
    A Uniformly Distributed Load: a constant-intensity downward load
    spread over a straight portion of the beam, from `start` to `end`.

    Attributes:
        magnitude: Intensity of the load, in kilonewtons per meter
            (kN/m). Must be > 0 and finite.
        start: Distance from the beam's left end (x = 0) to where the
            UDL begins, in meters (m). Must be >= 0 and finite.
        end: Distance from the beam's left end (x = 0) to where the
            UDL ends, in meters (m). Must be > start and finite.
    """

    model_config = ConfigDict(extra="forbid")

    magnitude: float = Field(
        gt=0,
        description="Intensity of the distributed load, in kilonewtons per meter (kN/m). Must be finite.",
    )
    start: float = Field(
        ge=0,
        description=(
            "Distance from the left end of the beam (x=0) to the start "
            "of the UDL, in meters (m). Must be finite."
        ),
    )
    end: float = Field(
        ge=0,
        description=(
            "Distance from the left end of the beam (x=0) to the end of "
            "the UDL, in meters (m). Must be finite."
        ),
    )

    @field_validator("magnitude")
    @classmethod
    def _check_magnitude_finite(cls, v: float) -> float:
        """Ensure magnitude is finite (not infinity)."""
        if math.isinf(v):
            raise ValueError("UDL magnitude must be finite (not infinity).")
        return v

    @field_validator("start")
    @classmethod
    def _check_start_finite(cls, v: float) -> float:
        """Ensure start is finite (not infinity)."""
        if math.isinf(v):
            raise ValueError("UDL start position must be finite (not infinity).")
        return v

    @field_validator("end")
    @classmethod
    def _check_end_finite(cls, v: float) -> float:
        """Ensure end is finite (not infinity)."""
        if math.isinf(v):
            raise ValueError("UDL end position must be finite (not infinity).")
        return v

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
