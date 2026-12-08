from .schemas import (
    CommercialCV,
    CommercialCertificate,
    CommercialEducation,
    CommercialLanguage,
    CommercialProject,
    CommercialSkill,
    CommercialTraining,
    CommercialWeblink,
    LanguageLevel,
    PersonalInformation,
    ReviewableText,
)

def convert_introduction(data: dict) -> ReviewableText | None:
    generated = data.get("introduction")
    if generated and generated["text"].strip():
        return ReviewableText(text=generated["text"].strip(), review_reasons=list(generated.get("review_reasons", [])))

    original = data["personal_information"].get("introduction")
    if original and original.strip():
        return ReviewableText(text=original.strip(), review_reasons=["Controleer de oorspronkelijke introductie."])
    
    return None
