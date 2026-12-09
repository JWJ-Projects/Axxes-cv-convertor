"""Resolution coverage policies and reviewed-dataset tooling (offline)."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from components.llm_core_data_transformation.proficiency_dataset import (
    load_examples, prepare_examples, evaluate_examples,
)
from components.llm_core_data_transformation.proficiency_evidence import usable_proficiency_evidence
from components.llm_core_data_transformation.skills_handler import transform_skills
from components.vlm_core_data_extraction.schemas import RawCV, Skill, Project, Proficiency


class ProficiencyCoverageTests(unittest.TestCase):
    def test_quality_not_word_count(self):
        for text in ("Maintained production APIs.", "Built Python APIs independently.",
                     "Learning Python basics."):
            self.assertTrue(usable_proficiency_evidence(text), text)
        for text in ("Python, Java, Docker, SQL, Azure, Git and more tools",
                     "I have never used Python to build services.",
                     "I would like to build Python applications.",
                     "Have you maintained Python services?", "Python"):
            self.assertFalse(usable_proficiency_evidence(text), text)

    def test_short_project_evidence_and_context(self):
        predictor = Mock(return_value="Confirmed")
        raw = RawCV(projects=[Project(skills=["Python"], tasks=["Maintained production APIs."],
                                     role="Developer", start_date="2023", end_date="2024")])
        result = transform_skills(raw, predictor=predictor)
        skill = result.skills[0]
        self.assertEqual(skill.proficiency.level, 2)
        self.assertTrue(skill.review_required)
        text = predictor.call_args.args[1][0]
        self.assertIn("Project role: Developer", text)
        self.assertIn("not skill tenure", text)

    def test_no_project_technology_assumption(self):
        predictor = Mock(return_value="Confirmed")
        result = transform_skills(RawCV(skills=[Skill(name="Python")], projects=[
            Project(description="Built a machine learning model.")]), predictor=predictor)
        python = next(s for s in result.skills if s.name == "Python")
        self.assertIsNone(python.proficiency)
        self.assertIn("Missing skill-specific", python.review_reasons[0])

    def test_label_mappings_are_reviewable_and_source_is_preserved(self):
        for label, level in (("Beginner", 1), ("basic", 1), ("Intermediate", 2), ("proficient", 2)):
            skill = transform_skills(RawCV(skills=[Skill(name="Python", proficiency=Proficiency(
                type="text", raw_value=label))])).skills[0]
            self.assertEqual(skill.proficiency.level, level)
            self.assertTrue(skill.review_required)
            self.assertEqual(skill.evidence[0].original_proficiency["raw_value"], label)

    def test_mapped_conflicts_do_not_call_model(self):
        predictor = Mock()
        result = transform_skills(RawCV(skills=[Skill(name="Python", proficiency=Proficiency(
            type="bars", raw_value="beginner", value=4, maximum=4))]), predictor=predictor)
        self.assertIsNone(result.skills[0].proficiency)
        predictor.assert_not_called()

    def test_specific_unresolved_reasons(self):
        raw = RawCV(projects=[Project(skills=["Python"], description="Built production APIs.")])
        disabled = transform_skills(raw).skills[0]
        unavailable = transform_skills(raw, predictor=lambda *_: None).skills[0]
        self.assertIn("disabled", disabled.review_reasons[0])
        self.assertIn("could not determine", unavailable.review_reasons[0])
        bare = transform_skills(RawCV(projects=[Project(skills=["Python"])])).skills[0]
        self.assertIn("lacks demonstrated activity", bare.review_reasons[0])

    def examples(self):
        return [
            dict(candidate_id="a", split="train", skill="Python", evidence=["Built APIs."], label="Confirmed"),
            dict(candidate_id="b", split="validation", skill="Java", evidence=["Maintained APIs."], label="Advanced"),
            dict(candidate_id="c", split="test", skill="Python", evidence=["Built services."], label="Confirmed"),
            dict(candidate_id="d", split="test", skill="Docker", evidence=["Docker, Git, Java"], label=None),
            # Shows why semantic uncertainty is still an evaluation concern.
            dict(candidate_id="e", split="test", skill="SQL", evidence=["Built something."], label=None),
        ]

    def test_dataset_exports_and_selective_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "reviewed.jsonl"
            source.write_text("\n".join(json.dumps(r) for r in self.examples()), encoding="utf-8")
            rows = load_examples(source)
            counts = prepare_examples(rows, Path(tmp) / "prepared")
            self.assertEqual(counts["test"], {"reviewed": 3, "classifier_examples": 1})
            predictor = Mock(return_value="Confirmed")
            report = evaluate_examples(rows, predictor)
            self.assertEqual(predictor.call_count, 2)
            self.assertEqual(report["coverage"], 2 / 3)
            self.assertEqual(report["resolved_known_accuracy"], 1)
            self.assertEqual(report["false_resolutions_on_insufficient_evidence"], 1)

    def test_split_leakage_rejected(self):
        for same_candidate in (True, False):
            rows = self.examples()[:2]
            rows[1] = dict(rows[0], split="test", candidate_id="a" if same_candidate else "z")
            with tempfile.TemporaryDirectory() as tmp:
                source = Path(tmp) / "data.jsonl"
                source.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "leaks across splits"):
                    load_examples(source)


if __name__ == "__main__":
    unittest.main()
