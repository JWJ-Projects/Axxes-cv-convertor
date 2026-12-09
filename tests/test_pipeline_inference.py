"""Default inference wiring, without loading model weights."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import main_handler
from components.llm_core_data_transformation import skills_handler
from components.llm_core_data_transformation.proficiency_resolver import DEFAULT_ADAPTER
from components.vlm_core_data_extraction.schemas import RawCV, Project


class PipelineInferenceTests(unittest.TestCase):
    def test_pipeline_default_custom_and_disabled_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "raw.json", Path(tmp) / "out.json"
            source.write_text(RawCV(projects=[Project(
                skills=["Python"], description="Built and maintained Python services for customers.",
            )]).model_dump_json(), encoding="utf-8")
            for kwargs, expected in (({}, DEFAULT_ADAPTER), ({"adapter": Path(tmp)}, Path(tmp)),
                                     ({"adapter": None}, None)):
                with self.subTest(kwargs=kwargs), patch.object(
                    main_handler, "GLiNERProficiencyPredictor",
                ) as factory:
                    factory.return_value.return_value = "Confirmed"
                    result = main_handler.run_pipeline(source, output, **kwargs)
                    skill = result.skills[0]
                    if expected is None:
                        factory.assert_not_called()
                        self.assertIsNone(skill.proficiency)
                    else:
                        factory.assert_called_once_with(expected)
                        self.assertEqual(skill.proficiency.method, "model_inference")
                        self.assertTrue(skill.review_required)
                        self.assertIsNone(factory.return_value.model)

    def test_both_clis_default_and_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "raw.json", Path(tmp) / "out.json"
            source.write_text(RawCV().model_dump_json(), encoding="utf-8")
            for disabled in (False, True):
                args = [str(source), str(output)] + (["--no-inference"] if disabled else [])
                with patch.object(main_handler, "run_pipeline", return_value=main_handler.PipelineCV()) as run:
                    main_handler.main(args)
                    self.assertEqual(run.call_args.kwargs["adapter"], None if disabled else DEFAULT_ADAPTER)
                with patch("sys.argv", ["skills_handler", *args]), patch.object(
                    skills_handler, "GLiNERProficiencyPredictor",
                ) as factory:
                    skills_handler.main()
                    if disabled:
                        factory.assert_not_called()
                    else:
                        factory.assert_called_once_with(DEFAULT_ADAPTER)

    def test_missing_adapter_fails_before_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "out.json"
            with self.assertRaisesRegex(ValueError, "Adapter directory"):
                main_handler.run_pipeline(Path(tmp) / "raw.json", output, adapter=Path(tmp) / "missing")
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
