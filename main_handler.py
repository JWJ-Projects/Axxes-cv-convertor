"""PDF (or saved RawCV JSON) -> augmented CV JSON and an Axxes concept PDF."""
import argparse
import gc
from pathlib import Path
import sys

from pydantic import Field

from components.cv_output_generation.cv_data_converter import convert_to_commercial_cv
from components.cv_output_generation.pdf_generator import generate_pdf, pdf_filename
from components.cv_output_generation.schemas import (
       PersonalInformation as CommercialPersonalInformation,
   )
from components.vlm_core_data_extraction.schemas import (
    RawCV, PersonalInformation, Education, Certificate, Language, Training, Weblink,
)
from components.llm_core_data_transformation.schemas import StandardizedSkills
from components.llm_core_data_transformation.introduction_generator import (
    GeneratedIntroduction, LocalIntroductionLLM, generate_introduction,
)
from components.llm_core_data_transformation.skills_handler import transform_skills, prepare_test_model
from components.llm_core_data_transformation.proficiency_resolver import DEFAULT_ADAPTER, GLiNERProficiencyPredictor

PROJECT_ROOT = Path(__file__).resolve().parent
EXTRACTION_OUTPUT = PROJECT_ROOT / "components/vlm_core_data_extraction/outputs"
DEFAULT_INPUT = EXTRACTION_OUTPUT / "Joppe_Iemants_CV.json"


class PipelineCV(StandardizedSkills):
    """Transformation contract plus unchanged extracted sections.

    This is an intermediate renderer input, not the narrower CommercialCV schema.
    Unknown ratings remain null; generated content still requires review.
    """
    personal_information: PersonalInformation = Field(default_factory=PersonalInformation)
    education: list[Education] = Field(default_factory=list)
    certificates: list[Certificate] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)
    trainings: list[Training] = Field(default_factory=list)
    weblinks: list[Weblink] = Field(default_factory=list)
    additional_information: list[str] = Field(default_factory=list)
    introduction: GeneratedIntroduction | None = None


def release_model_memory():
    gc.collect()
    # Do not import torch just to process saved JSON without model inference.
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def extract_pdf(path: Path) -> RawCV:
    # Lazy import: cached/JSON runs do not require the VLM runtime or a GPU.
    from components.vlm_core_data_extraction.vlm_extractor import extract_data_from_cv
    try:
        return extract_data_from_cv(path)
    finally:
        release_model_memory()


def run_pipeline(
    input_path: Path,
    output_path: Path,
    *,
    extract: bool = False,
    reuse_extraction: bool = False,
    interview: Path | None = None,
    adapter: Path | None = DEFAULT_ADAPTER,
    introduction_model: str | None = None,
    introduction_4bit: bool = False,
    test_introduction: bool = False,
    event = None
) -> PipelineCV:
    """Save pipeline JSON and create a concept PDF named after the candidate."""
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.suffix.lower() != ".json":
        raise ValueError("Output must be a .json file; the PDF is saved beside it")
    if input_path.suffix.lower() not in {".pdf", ".json"}:
        raise ValueError("Input must be a PDF or extracted RawCV JSON")
    if extract and input_path.suffix.lower() != ".pdf":
        raise ValueError("--extract requires an original PDF input path")
    if extract and reuse_extraction:
        raise ValueError("--extract and --reuse-extraction cannot be combined")
    if reuse_extraction and input_path.suffix.lower() != ".pdf":
        raise ValueError("--reuse-extraction requires a PDF input path")
    if introduction_4bit and not (introduction_model or test_introduction):
        raise ValueError("--introduction-4bit requires --introduction-model")
    cached_path = EXTRACTION_OUTPUT / f"{input_path.stem}.json"
    protected = [input_path]
    if input_path.suffix.lower() == ".pdf":
        protected.extend([cached_path, cached_path.with_name(f"{input_path.stem}_raw_response.txt")])
    if interview is not None:
        protected.append(interview)
    protected_paths = {p.resolve() for p in protected}
    if output_path.resolve() in protected_paths:
        raise ValueError("JSON output must not overwrite an input or raw extraction artifact")

    # Validate auxiliary inputs before loading expensive models.
    transcript = Path(interview).read_text(encoding="utf-8") if interview else None
    if adapter is not None and not Path(adapter).is_dir():
        raise ValueError(f"Adapter directory does not exist: {adapter}")

    # Initialisation is done, now notify fastapi
    if event is not None:
        event.set()
    if not extract:
        source = cached_path if input_path.suffix.lower() == ".pdf" else input_path
        raw_cv = RawCV.model_validate_json(source.read_text(encoding="utf-8"))
    else:
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        raw_cv = extract_pdf(input_path)
    CommercialPersonalInformation.model_validate(raw_cv.personal_information.model_dump())
    pdf_path = output_path.parent / pdf_filename(raw_cv.personal_information.name)
    if pdf_path.resolve() in protected_paths:
        raise ValueError("PDF output must not overwrite an input or raw extraction artifact")

    predictor = GLiNERProficiencyPredictor(adapter) if adapter else None
    try:
        transformed = transform_skills(raw_cv, transcript, predictor=predictor)
    finally:
        if predictor is not None:
            predictor.model = None
            release_model_memory()

    # Keep personal details, education, languages, etc. instead of dropping them.
    data = raw_cv.model_dump(exclude={"skills", "projects"})
    data.update(transformed.model_dump())
    if test_introduction and not introduction_model:
        introduction_model = prepare_test_model()
    if introduction_model:
        generator = LocalIntroductionLLM(introduction_model, load_in_4bit=introduction_4bit)
        try:
            data["introduction"] = generate_introduction(
                raw_cv, interview_transcript=transcript, generator=generator,
                model_name=introduction_model,
            )
        finally:
            del generator
            release_model_memory()
    result = PipelineCV.model_validate(data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    commercial_cv = convert_to_commercial_cv(result.model_dump())
    generate_pdf(commercial_cv, pdf_path)
    return result


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help=f"Original PDF or saved RawCV JSON (default: {DEFAULT_INPUT})")
    parser.add_argument("output", nargs="?", type=Path, help="Destination pipeline JSON; named PDF goes in the same folder (default: outputs/cv_data.json)")
    parser.add_argument("--extract", action="store_true", help="Run VLM extraction on the supplied original PDF before transformation (default: use saved JSON)")
    parser.add_argument("--reuse-extraction", action="store_true", help="Read the PDF's saved extraction (also the default for PDF paths)")
    parser.add_argument("--interview", type=Path, help="Optional UTF-8 interview transcript")
    inference = parser.add_mutually_exclusive_group()
    inference.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER,
                           help="GLiNER adapter directory (default: bundled stage1/best)")
    inference.add_argument("--no-inference", dest="adapter", action="store_const", const=None,
                           help="Disable GLiNER proficiency inference (no model loading)")
    parser.add_argument("--introduction-model", help="Local chat model path for introduction generation")
    parser.add_argument("--introduction-4bit", action="store_true", help="Quantize the introduction model (CUDA)")
    parser.add_argument("--test-introduction", action="store_true", help="Use saved CV and download/reuse introduction weights unless a model is supplied")
    args = parser.parse_args(argv)
    if args.test_introduction:
        args.input = args.input or DEFAULT_INPUT
        args.output = args.output or PROJECT_ROOT / "outputs/introduction_test.json"
    args.input = args.input or DEFAULT_INPUT
    args.output = args.output or PROJECT_ROOT / "outputs/cv_data.json"
    result = run_pipeline(
        args.input, args.output, extract=args.extract, reuse_extraction=args.reuse_extraction,
        interview=args.interview, adapter=args.adapter,
        introduction_model=args.introduction_model,
        introduction_4bit=args.introduction_4bit, test_introduction=args.test_introduction,
    )
    print(f"Saved {len(result.skills)} skills and {len(result.projects)} projects: {args.output}")
    print(f"Concept PDF saved to: {args.output.parent / pdf_filename(result.personal_information.name)}")
    print("Unknown ratings and review flags must be resolved before publication.")
    if result.introduction:
        print(f"\nIntroduction ({len(result.introduction.text.split())} words; review required):")
        print(result.introduction.text)
    return result


if __name__ == "__main__":
    main()
