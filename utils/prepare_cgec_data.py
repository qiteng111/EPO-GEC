"""Convert the supplied Alpaca splits without changing their reference answers."""
import argparse
import json
from collections import Counter
from pathlib import Path


def read_split(path):
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a non-empty JSON list")
    converted = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}, row {index}: expected an object")
        for key in ("instruction", "input", "output"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"{path}, row {index}: missing/empty string {key}")
        # The existing cgec template provides the shared task instruction.
        # Preserve source and reference text exactly, including punctuation.
        converted.append({"source": row["input"], "target": row["output"]})
    return converted


def prepare(input_dir, output_dir):
    splits = {name: read_split(input_dir / f"{name}_1.json") for name in ("train", "valid", "test")}
    sources = {name: {r["source"].strip() for r in rows} for name, rows in splits.items()}
    held_out = sources["valid"] | sources["test"]
    removed = [i for i, row in enumerate(splits["train"], 1) if row["source"].strip() in held_out]
    report = {
        "mapping": {"input": "source", "output": "target", "instruction": "provided by cgec template"},
        "input_counts": {name: len(rows) for name, rows in splits.items()},
        "source_overlap_before": {f"{a}/{b}": len(sources[a] & sources[b]) for a, b in
                                  (("train", "valid"), ("train", "test"), ("valid", "test"))},
        "removed_train_rows_1based": removed,
        "policy": "Exclude train sources found in valid/test; preserve all held-out rows and within-split duplicates.",
    }
    splits["train"] = [row for row in splits["train"] if row["source"].strip() not in held_out]
    if not splits["train"]:
        raise ValueError("No training rows remain after removing held-out source overlap")
    report["output_counts"] = {name: len(rows) for name, rows in splits.items()}
    report["duplicate_source_rows"] = {
        name: sum(n - 1 for n in Counter(r["source"].strip() for r in rows).values())
        for name, rows in splits.items()
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in {**splits, "report": report}.items():
        (output_dir / f"{name}.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = Path(__file__).resolve().parents[1] / "data"
    parser.add_argument("--input-dir", type=Path, default=default_data)
    parser.add_argument("--output-dir", type=Path, default=default_data / "prepared")
    args = parser.parse_args()
    print(json.dumps(prepare(args.input_dir, args.output_dir), ensure_ascii=False, indent=2))
