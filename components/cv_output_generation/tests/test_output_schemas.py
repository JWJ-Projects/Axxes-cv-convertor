import pytest
from pydantic import ValidationError

from components.cv_output_generation.schemas import (
    CommercialCV,
    CommercialLanguage,
    CommercialSkill,
    LanguageLevel,
    PersonalInformation,
    ReviewableText,
    ReviewStatus,
)

def create_valid_cv() -> CommercialCV:
    return CommercialCV(
        personal_information=PersonalInformation(
            name="Emma De Smet",
            current_occupation="Software Engineer",
            city="Antwerp",
            country="Belgium",
        ),
        introduction=ReviewableText(
            text="I am a software engineer with an interest in cloud applications.",
            review_status=ReviewStatus.APPROVED,
        ),
        skills=[
            CommercialSkill(
                name="Python",
                category="Programming Languages",
                proficiency_score=3,
                review_status=ReviewStatus.APPROVED,
            )
        ],
        languages=[
            CommercialLanguage(
                name="Dutch",
                understanding=LanguageLevel.NATIVE,
                speaking=LanguageLevel.NATIVE,
                writing=LanguageLevel.NATIVE,
                review_status=ReviewStatus.APPROVED,
            )
        ],
    )

def test_valid_commercial_cv_is_accepted():
    cv = create_valid_cv()

    assert cv.personal_information.name == "Emma De Smet"
    assert cv.skills[0].proficiency_score == 3
    assert cv.languages[0].name == "Dutch"


def test_skill_score_above_four_is_rejected():
    with pytest.raises(ValidationError):
        CommercialSkill(
            name="Python",
            proficiency_score=5,
            review_status=ReviewStatus.APPROVED,
        )


def test_skill_score_below_zero_is_rejected():
    with pytest.raises(ValidationError):
        CommercialSkill(
            name="Python",
            proficiency_score=-1,
            review_status=ReviewStatus.APPROVED,
        )


def test_profile_image_is_optional():
    cv = create_valid_cv()

    assert cv.profile_image_path is None
