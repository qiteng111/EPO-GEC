import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))
from prepare_cgec_data import prepare


def row(source, target):
    return {"instruction": "Correct the sentence", "input": source, "output": target}


class PrepareDataTests(unittest.TestCase):
    def run_prepare(self, train, valid, test):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, rows in (("train", train), ("valid", valid), ("test", test)):
                (root / f"{name}_1.json").write_text(json.dumps(rows), encoding="utf-8")
            report = prepare(root, root / "prepared")
            output = {name: json.loads((root / "prepared" / f"{name}.json").read_text(encoding="utf-8"))
                      for name in ("train", "valid", "test")}
            return report, output

    def test_held_out_sources_never_enter_training_even_with_different_targets(self):
        report, result = self.run_prepare(
            [row("keep", "correct"), row("valid", "different reference"), row("test", "x")],
            [row("valid", "v")], [row("test", "t")],
        )
        self.assertEqual(result["train"], [{"source": "keep", "target": "correct"}])
        self.assertEqual(report["removed_train_rows_1based"], [2, 3])
        self.assertEqual(len(result["valid"]), 1)
        self.assertEqual(len(result["test"]), 1)

    def test_text_and_within_split_duplicates_are_preserved(self):
        item = row(" keep\n", "correct! ")
        report, result = self.run_prepare([item, item], [row("v", "v")], [row("t", "t")])
        self.assertEqual(result["train"], [{"source": item["input"], "target": item["output"]}] * 2)
        self.assertEqual(report["duplicate_source_rows"]["train"], 1)

    def test_invalid_reference_fails_instead_of_silently_dropping_row(self):
        with self.assertRaises(ValueError):
            self.run_prepare([row("a", "")], [row("v", "v")], [row("t", "t")])

    def test_no_training_rows_left_is_an_error(self):
        with self.assertRaises(ValueError):
            self.run_prepare([row("v", "v")], [row("v", "v")], [row("t", "t")])


if __name__ == "__main__":
    unittest.main()
