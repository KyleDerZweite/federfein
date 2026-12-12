from pathlib import Path
import unittest

from federfine.datasets.fidelity import check_pair, check_public
from federfine.training.train import load_pairs, read_rows


class FidelityTests(unittest.TestCase):
    def test_bad_labels(self):
        for raw, target in [
            (
                "please ask like the teacher about the plan",
                "Please ask the teacher about the plan.",
            ),
            ("Ich möchte lieber warten.", "Ich möchte warten."),
            ("Das ist sehr sehr wichtig.", "Das ist sehr wichtig."),
            ("I can't leave.", "I can leave."),
            ("Am Dienstag, nee, Mittwoch.", "Am Dienstag."),
            ("morgen, nee, übermorgen", "Morgen."),
            ("Let's go.", "Let's go, after the next train, after the next train."),
        ]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                check_pair(raw, target)

    def test_approved(self):
        for row in read_rows(Path("seeds.jsonl")):
            check_pair(row.get("spoken", row["target"]), row["target"])
        check_public(read_rows(Path("meaning.jsonl")))

    def test_repeated_target(self):
        with self.assertRaises(ValueError):
            check_public(
                [{"raw": "uh hey", "target": "Hey!"}, {"raw": "Hey!", "target": "Hey!"}]
            )

    def test_holdout(self):
        with self.assertRaises(ValueError):
            load_pairs([Path("meaning.jsonl")])
