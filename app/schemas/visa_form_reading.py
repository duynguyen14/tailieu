from pydantic import BaseModel, Field


class VisaFormPageInput(BaseModel):
    page_number: int = Field(ge=1)
    image_base64: str = Field(min_length=1)


class VisaFormReadRequest(BaseModel):
    request_id: str
    pages: list[VisaFormPageInput] = Field(min_length=1, max_length=256)


class VisaFormToken(BaseModel):
    text: str
    confidence: float
    bbox: list[int]


class VisaFormFieldReading(BaseModel):
    field_code: str
    bbox: list[int]
    crop_bbox: list[int]
    detector_confidence: float
    raw_text: str = ""
    tokens: list[VisaFormToken] = Field(default_factory=list)
    crop_image_base64: str | None = None
    values: list[str | None] = Field(default_factory=lambda: [None])
    mapping_status: str | None = None


class VisaFormPageReading(BaseModel):
    page_number: int
    fields: list[VisaFormFieldReading] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class VisaFormReadResponse(BaseModel):
    request_id: str
    pages: list[VisaFormPageReading] = Field(default_factory=list)
    processing: dict[str, float] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class VisaFormJob(BaseModel):
    job_id: str
    request_id: str
