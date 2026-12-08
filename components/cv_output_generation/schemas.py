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

class CommercialSkill(BaseModel):
    name: str = Field(min_length=1)
    category: str | None = None
    proficiency_score: int = Field(ge=0, le=4)
    review_status: ReviewStatus = ReviewStatus.PENDING

    def should_be_displayed(self) -> bool:
        return self.proficiency_score > 0 and self.review_status in {ReviewStatus.APPROVED, ReviewStatus.CORRECTED}

class CommercialLanguage(BaseModel):
    name: str = Field(min_length=1)
    understanding: LanguageLevel
    speaking: LanguageLevel
    writing: LanguageLevel
    review_status: ReviewStatus = ReviewStatus.PENDING

    def should_be_displayed(self) -> bool:
        return self.review_status in {
            ReviewStatus.APPROVED,
            ReviewStatus.CORRECTED,
        }

class CommercialCV(BaseModel):
    schema_version: str = "1.0"
    personal_information: PersonalInformation
    introduction: ReviewableText
    skills: list[CommercialSkill] = Field(default_factory=list)
    languages: list[CommercialLanguage] = Field(default_factory=list)
    profile_image_path: str | None = None
