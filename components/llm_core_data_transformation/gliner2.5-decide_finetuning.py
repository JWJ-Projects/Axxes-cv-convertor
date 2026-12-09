from gliner2 import AutoExtractor
from gliner2.training.trainer import ExtractorTrainer, TrainingConfig
import argparse
import pandas as pd
import json
import torch
from pathlib import Path
from sklearn.model_selection import train_test_split

try:
    from components.llm_core_data_transformation.proficiency_format import format_proficiency_input
except ModuleNotFoundError:  # Supports direct execution from this component directory.
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from components.llm_core_data_transformation.proficiency_format import format_proficiency_input

COMPONENT_DIR = Path(__file__).resolve().parent
DATA_DIR = COMPONENT_DIR / "data"


def df_to_json(
    df: pd.DataFrame,
    json_train_path: str | Path = DATA_DIR / "train.jsonl",
    json_val_path: str | Path = DATA_DIR / "val.jsonl",
) -> tuple[str, str]:
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["proficiency"],
    )

    for split_df, path in ((train_df, json_train_path), (val_df, json_val_path)):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            for _, row in split_df.iterrows():
                record = {
                    "input": format_proficiency_input(
                        row["language/framework/tool"], [row["description"]],
                    ),
                    "output": {
                        "classifications": [{
                            "task": "proficiency",
                            "labels": ["Junior", "Confirmed", "Advanced", "Expert"],
                            "true_label": [row["proficiency"]],
                        }]
                    },
                }
                file.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("Training class counts:\n", train_df["proficiency"].value_counts())
    print("Validation class counts:\n", val_df["proficiency"].value_counts())
    return str(json_train_path), str(json_val_path)

def main():
    parser = argparse.ArgumentParser(description="Train proficiency adapter on legacy or reviewed CV examples")
    parser.add_argument("--reviewed-data", type=Path, help="Reviewed JSONL; candidates must have disjoint train/validation/test splits")
    parser.add_argument("--output-dir", type=Path, default=COMPONENT_DIR / "decide_proficiency_cv")
    args = parser.parse_args()
    print(torch.cuda.is_available())
    if args.reviewed_data:
        from components.llm_core_data_transformation.proficiency_dataset import load_examples, prepare_examples
        prepared = args.output_dir / "dataset"
        counts = prepare_examples(load_examples(args.reviewed_data), prepared)
        if any(counts[s]["classifier_examples"] == 0 for s in ("train", "validation")):
            raise ValueError("Reviewed training and validation splits must contain eligible labeled examples")
        json_train_path, json_val_path = str(prepared / "train.jsonl"), str(prepared / "validation.jsonl")
    else:
        df_train = pd.read_csv(DATA_DIR / "developer_proficiency_train_val.csv")
        json_train_path, json_val_path = df_to_json(df_train)
    model = AutoExtractor.from_pretrained(
        "fastino/GLiNER2.5-Decide"
    )
    config = TrainingConfig(
        output_dir=str(args.output_dir),
        num_epochs=10,
        batch_size=16,
        eval_batch_size=16,
        encoder_lr=1e-5,
        task_lr=1e-4,
        use_lora=True,
        lora_alpha=64,
        lora_r=32,
        lora_dropout=0,
        early_stopping = True,
        early_stopping_patience = 5,
        num_workers=0
    )

    trainer = ExtractorTrainer(model, config)
    trainer.train(train_data=json_train_path, eval_data=json_val_path)
    return
if __name__ == '__main__':
    main()