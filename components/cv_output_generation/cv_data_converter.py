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

def convert_skill(data: dict) -> CommercialSkill:
    proficiency = data.get("proficiency")
    score = proficiency["level"] if proficiency else None
    return CommercialSkill(name=data["name"], category=data.get("category"), proficiency_score=score, review_reasons=list(data.get("review_reasons", [])))