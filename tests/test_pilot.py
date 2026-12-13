from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from federfine.colab.colab_job import monitor
from federfine.training.pilot import prepare, split
from federfine.training.train import pad_batch


class PilotTests(TestCase):
    def test_hash_split_is_order_independent(self):
        rows = [dict(raw=f"number {i}", target=f"Number {i}.") for i in range(10)]
        train, holdout = split(rows, 2)
        self.assertEqual((train, holdout), split(rows[::-1], 2))
        self.assertEqual(len(train), 8)
        self.assertEqual(len(holdout), 2)
        self.assertTrue(all(r["split"] == "validation" for r in holdout))
        self.assertFalse({r["raw"] for r in train} & {r["raw"] for r in holdout})

    def test_repeated_text_cannot_cross_split(self):
        with self.assertRaises(ValueError):
            split(
                [dict(raw="okay", target="Okay."), dict(raw="OKAY!", target="Okay!")], 1
            )

    def test_wrong_digest_before_tokenizer_download(self):
        with self.assertRaisesRegex(ValueError, "checksum"):
            prepare(Path("examples.jsonl"))

    def test_padding_is_neither_a_label_nor_an_input(self):
        batch = [([1, 2, 9], [-100, 2, 9]), ([3, 9], [-100, 9])]
        ids, labels, mask = pad_batch(batch, 9)
        self.assertEqual(ids[1], [3, 9, 9])
        self.assertEqual(labels[1], [-100, 9, -100])
        self.assertEqual(mask, [[1, 1, 1], [1, 1, 0]])

    @patch("federfine.colab.colab_job.time.sleep")
    def test_worker_outcome(self, sleep):
        import subprocess
        import time

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def download(*args):
                if sleep.call_count == 1:
                    raise subprocess.TimeoutExpired("download", 1)
                Path(args[-1]).write_text("Adapter ready\n")

            monitor(download, "session", folder, time.monotonic() + 2)
            self.assertEqual(sleep.call_count, 2)
            with self.assertRaises(RuntimeError):
                monitor(
                    lambda *args: Path(args[-1]).write_text("Worker failed\n"),
                    "session",
                    folder,
                    time.monotonic() + 2,
                )


class ConservativeTests(TestCase):
    def test_examples_are_distinct_and_keep_dictionary_terms(self):
        from federfine.training.conservative import additions
        from federfine.datasets.fidelity import check_public, words

        rows = list(additions())
        check_public(rows)
        self.assertEqual(len(rows), 60)
        self.assertEqual(sum(r["raw"] == r["target"] for r in rows), 24)
        self.assertEqual(sum(bool(r["terms"]) for r in rows), 12)
        for row in rows:
            if row["terms"]:
                self.assertEqual(sum(t in row["target"] for t in row["terms"]), 1)
                self.assertEqual(words(row["raw"]), words(row["target"]))
            self.assertNotIn("[", row["raw"])
            self.assertNotIn("]", row["target"])

    def test_rebalance_is_deterministic_and_preserves_corrections(self):
        from federfine.training.conservative import rebalance

        rows = [
            dict(raw=f"page {i}", target=f"Page {i}.", terms=[]) for i in range(198)
        ]
        rows.extend(
            [
                dict(raw="ah hello", target="Hello.", terms=[]),
                dict(raw="use git", target="Use Git.", terms=["Git"]),
            ]
        )
        result = rebalance(rows)
        self.assertEqual(len(result), len(rows))
        self.assertEqual(result, rebalance(rows))
        self.assertEqual(result[-2:], rows[-2:])
        self.assertEqual(sum(r["raw"] == r["target"] for r in result), 75)
        self.assertFalse(any(r["raw"] == r["target"] for r in rows))

    def test_balanced_mix_preserves_size_and_excludes_regression_cases(self):
        from federfine.training.conservative import additions, rebalance
        from federfine.training.train import read_rows
        from federfine.datasets.fidelity import check_public, words

        extra = list(additions("intent.txt", format_all=True))
        self.assertEqual(len(extra), 80)
        self.assertEqual(sum(words(r["raw"]) != words(r["target"]) for r in extra), 40)
        cases = list(read_rows(Path("tests/intent_cases.jsonl")))
        self.assertEqual(len(cases), 24)
        self.assertTrue(all(r["split"] == "validation" for r in cases))
        check_public(extra + list(additions()) + cases)
        rows = [
            dict(raw=f"page {i}", target=f"Page {i}.", terms=[]) for i in range(400)
        ]
        mixed = rebalance(rows, balanced=True)
        self.assertEqual(len(mixed), 400)
        self.assertEqual(sum(r["raw"] == r["target"] for r in mixed), 110)
        self.assertEqual(mixed, rebalance(rows, balanced=True))
