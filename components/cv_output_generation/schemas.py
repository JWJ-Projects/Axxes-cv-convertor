from enum import Enum
from pydantic import BaseModel, Field

class ReviewStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    CORRECTED = "corrected"
    REJECTED = "rejected"

class LanguageLevel(str, Enum):
    BASIC = "basic"
    INTERMEDIATE = "intermediate"
    FLUENT = "fluent"
    NATIVE = "native"

class PersonalInformation(BaseModel):
    name: str = Field(min_length=1)
    current_occupation: str = Field(min_length=1)
    city: str | None = None
    country: str | None = None
    date_of_birth: str | None = None
    email: str | None = None
    phone: str | None = None

class ReviewableText(BaseModel):
    text: str = Field(min_length=1)
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_reasons: list[str] = Field(default_factory=list)

class CommercialSkill(BaseModel):
    name: str = Field(min_length=1)
    category: str | None = None
    proficiency_score: int | None = Field(default=None, ge=1, le=4)
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_reasons: list[str] = Field(default_factory=list)

    def should_be_displayed(self) -> bool:
        return self.proficiency_score is not None and self.review_status in {ReviewStatus.APPROVED, ReviewStatus.CORRECTED}

class CommercialLanguage(BaseModel):
    name: str = Field(min_length=1)
    understanding: LanguageLevel | None = None
    speaking: LanguageLevel | None = None
    writing: LanguageLevel | None = None
    overall_level: str | None = None
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_reasons: list[str] = Field(default_factory=list)

    def should_be_displayed(self) -> bool:
        return self.review_status in {ReviewStatus.APPROVED, ReviewStatus.CORRECTED}

class CommercialProject(BaseModel):
    title: str | None = None
    company: str | None = None
    role: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    description: str | None = None
    tasks: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.PENDING
    review_reasons: list[str] = Field(default_factory=list)

class CommercialEducation(BaseModel):
    institution: str | None = None
    degree: str | None = None
    field_of_study: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    description: str | None = None

class CommercialCertificate(BaseModel):
    name: str = Field(min_length=1)
    issuer: str | None = None
    date_achieved: str | None = None
    expiration_date: str | None = None

class CommercialTraining(BaseModel):
    name: str = Field(min_length=1)
    organization: str | None = None
    date: str | None = None

class CommercialWeblink(BaseModel):
    label: str | None = None
    url: str = Field(min_length=1)

class CommercialCV(BaseModel):
    schema_version: str = "1.0"
    personal_information: PersonalInformation
    introduction: ReviewableText | None = None
    skills: list[CommercialSkill] = Field(default_factory=list)
    languages: list[CommercialLanguage] = Field(default_factory=list)
    projects: list[CommercialProject] = Field(default_factory=list)
    education: list[CommercialEducation] = Field(default_factory=list)
    certificates: list[CommercialCertificate] = Field(default_factory=list)
    trainings: list[CommercialTraining] = Field(default_factory=list)
    weblinks: list[CommercialWeblink] = Field(default_factory=list)
    additional_information: list[str] = Field(default_factory=list)
    profile_image_path: str | None = None
