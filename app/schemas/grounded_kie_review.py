from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class GroundedReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_version: int = Field(ge=0)
    reviewed_by: str = Field(min_length=1, max_length=100)
    review_note: str | None = Field(default=None, max_length=4000)
    annotation: dict[str, Any]
    action: Literal["DRAFT", "APPROVED", "REJECTED"] = "DRAFT"
    acknowledged_issues: list[str] = Field(default_factory=list)
    acknowledge_all_issues: bool = False
    confirm_empty: bool = False

    @field_validator("reviewed_by")
    @classmethod
    def reviewer_is_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Reviewer name is required.")
        return value.strip()
