"""Prepare reviewed CV examples and measure selective proficiency resolution.

Input JSONL: {"candidate_id": "anonymous-id", "split": "train"|"validation"|"test",
"skill": "Python", "evidence": ["Maintained production APIs independently."],
"label": "Confirmed"|"Junior"|"Advanced"|"Expert"|null}

A null label means insufficient evidence, NOT Junior. Splits must be assigned by
candidate before annotation/export; real private CV data must not be committed.
"""
import argparse
import json
from pathlib import Path

from .proficiency_evidence import usable_proficiency_evidence
from .proficiency_format import format_proficiency_input
from .proficiency_resolver import DEFAULT_ADAPTER, GLiNERProficiencyPredictor
from .schemas import LABELS


def load_examples(path: Path) -> list[dict]:
    examples = []
    candidates = {}
    inputs = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get("candidate_id"), str)
                or not row["candidate_id"].strip() or row.get("split") not in ("train", "validation", "test")
                or not isinstance(row.get("skill"), str) or not row["skill"].strip()
                or not isinstance(row.get("evidence"), list) or not row["evidence"]
                or not all(isinstance(t, str) and t.strip() for t in row["evidence"])
                or "label" not in row or row["label"] not in (*LABELS, None)):
            raise ValueError(f"Invalid reviewed example on line {number}")
        split = row["split"]
        candidate = row["candidate_id"]
        fingerprint = format_proficiency_input(row["skill"], row["evidence"]).casefold()
        if candidates.setdefault(candidate, split) != split or inputs.setdefault(fingerprint, split) != split:
            raise ValueError(f"Candidate or duplicate evidence leaks across splits on line {number}")
        examples.append(row)
    if not examples:
        raise ValueError("No reviewed examples supplied")
    return examples


def prepare_examples(examples: list[dict], destination: Path) -> dict:
    """Export four-label training data; retain nulls for gate/coverage evaluation."""
    destination.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "validation", "test"):
        rows = [r for r in examples if r["split"] == split]
        records = []
        for row in rows:
            texts = [t for t in row["evidence"] if usable_proficiency_evidence(t)]
            if row["label"] is None or not texts:
                continue
            records.append({
                "input": format_proficiency_input(row["skill"], texts),
                "output": {"classifications": [{"task": "proficiency", "labels": list(LABELS),
                                                "true_label": [row["label"]]}]},
            })
        (destination / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8",
        )
        # Includes insufficient evidence examples, never used as four-class targets.
        (destination / f"{split}_reviewed.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8",
        )
        counts[split] = {"reviewed": len(rows), "classifier_examples": len(records)}
    return counts


def evaluate_examples(examples: list[dict], predictor, split: str = "test") -> dict:
    """Coverage is not accuracy: report unsafe predictions on unknowns separately."""
    rows = [r for r in examples if r["split"] == split]
    resolved = correct = incorrect = known = known_resolved = false_resolutions = 0
    confusion = {label: {pred: 0 for pred in LABELS} for label in LABELS}
    for row in rows:
        texts = list(dict.fromkeys(t for t in row["evidence"] if usable_proficiency_evidence(t)))
        predicted = predictor(row["skill"], texts) if texts else None
        if predicted not in (*LABELS, None):
            raise ValueError(f"Unsupported prediction: {predicted}")
        known += row["label"] is not None
        if predicted is None:
            continue
        resolved += 1
        if row["label"] is None:
            false_resolutions += 1
        else:
            known_resolved += 1
            confusion[row["label"]][predicted] += 1
            correct += predicted == row["label"]
            incorrect += predicted != row["label"]
    return {
        "examples": len(rows), "resolved": resolved,
        "coverage": resolved / len(rows) if rows else None,
        "known_label_coverage": known_resolved / known if known else None,
        "resolved_known_accuracy": correct / known_resolved if known_resolved else None,
        "false_resolutions_on_insufficient_evidence": false_resolutions,
        "incorrect_known_ratings": incorrect, "confusion_actual_to_predicted": confusion,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "evaluate"))
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/proficiency_dataset"))
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    rows = load_examples(args.data)
    if args.action == "prepare":
        report = prepare_examples(rows, args.output)
    else:
        report = evaluate_examples(rows, GLiNERProficiencyPredictor(args.adapter), args.split)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
