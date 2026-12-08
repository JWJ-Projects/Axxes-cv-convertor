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

def convert_language(data: dict) -> CommercialLanguage:
    levels = {}
    reasons = []
    for field in ("understanding", "speaking", "writing"):
        value = data.get(field)
        if value is None or not value.strip():
            levels[field] = None
            continue
        try:
            levels[field] = LanguageLevel(value.strip().lower())
        except ValueError:
            levels[field] = None
            reasons.append(f"Onbekend taalniveau bij {field}: {value}.")

    overall = data.get("overall_level")
    if overall and overall.strip():
        reasons.append(f"Algemeen taalniveau in de bron: {overall}. Bevestig de afzonderlijke talavaardigheden.")

    return CommercialLanguage(name=data["name"], understanding=levels["understanding"], speaking=levels["speaking"], writing=levels["speaking"], review_reasons=reasons)

def convert_project(data: dict) -> CommercialProject:
    return CommercialProject(
        title=data.get("title"),
        company=data.get("company"),
        role=data.get("role"),
        start_date=data.get("start_date"),
        end_date=data.get("end_date"),
        description=data.get("description"),
        tasks=list(data.get("tasks", [])),
        skills=list(data.get("skills", [])),
        review_reasons=list(data.get("review_reasons", [])),
    )
