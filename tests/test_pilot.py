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
