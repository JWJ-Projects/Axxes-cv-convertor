import json
from pathlib import Path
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_PATH = PROJECT_ROOT / "outputs" / "cv_data.json"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "commercial_cv.json"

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

    return CommercialLanguage(
        name=data["name"], 
        understanding=levels["understanding"], 
        speaking=levels["speaking"], 
        writing=levels["writing"],
        overall_level=overall, 
        review_reasons=reasons
    )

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

def convert_to_commercial_cv(data: dict, profile_image_path: str | None = None) -> CommercialCV:
    if data.get("schema_version") != "1.0":
        raise ValueError("De converter verwacht schema_version '1.0'.")

    converted_skills = []
    for skill in data.get("skills", []):
        converted_skill = convert_skill(skill)
        converted_skills.append(converted_skill)

    converted_languages = []
    for language in data.get("languages", []):
        converted_language = convert_language(language)
        converted_languages.append(converted_language)

    converted_projects = []
    for project in data.get("projects", []):
        converted_project = convert_project(project)
        converted_projects.append(converted_project)

    converted_education = []
    for education in data.get("education", []):
        converted_item = CommercialEducation.model_validate(education)
        converted_education.append(converted_item)

    converted_certificates = []
    for certificate in data.get("certificates", []):
        converted_certificate = CommercialCertificate.model_validate(certificate)
        converted_certificates.append(converted_certificate)

    converted_trainings = []
    for training in data.get("trainings", []):
        converted_training = CommercialTraining.model_validate(training)
        converted_trainings.append(converted_training)

    converted_weblinks = []
    for weblink in data.get("weblinks", []):
        converted_weblink = CommercialWeblink.model_validate(weblink)
        converted_weblinks.append(converted_weblink)

    return CommercialCV(
        schema_version=data["schema_version"],
        personal_information=PersonalInformation.model_validate(data["personal_information"]),
        introduction=convert_introduction(data),
        skills=converted_skills,
        languages=converted_languages,
        projects=converted_projects,
        education=converted_education,
        certificates=converted_certificates,
        trainings=converted_trainings,
        weblinks=converted_weblinks,
        additional_information=list(data.get("additional_information", [])),
        profile_image_path=profile_image_path,
    )

def convert_cv_file(input_path: Path, output_path: Path, profile_image_path: str | None = None) -> CommercialCV:
    if output_path.resolve() == input_path.resolve():
        raise ValueError("De uitvoer mag het invoerbestand niet overschrijven.")

    if profile_image_path and output_path.resolve() == Path(profile_image_path).resolve():
        raise ValueError("De uitvoer mag de foto niet overschrijven.")

    data = json.loads(input_path.read_text(encoding="utf-8"))
    cv = convert_to_commercial_cv(data, profile_image_path=profile_image_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cv.model_dump_json(indent=2), encoding="utf-8")
    print(f"CommercialCV opgeslagen in: {output_path}")
    return cv


def main():
    convert_cv_file(INPUT_PATH, OUTPUT_PATH)


if __name__ == "__main__":
    main()

# De converter wordt gestart via: pipenv run python -m components.cv_output_generation.cv_data_converter
