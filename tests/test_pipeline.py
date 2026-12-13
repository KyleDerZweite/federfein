from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from federfine.datasets.batches import batches
from federfine.evaluation.benchmark import metrics
from federfine.datasets.corpus import corpus
from federfine.datasets.curate import curate, export, write
from federfine.training.train import load_pairs, read_rows


class PipelineTests(unittest.TestCase):
    def test_scenario_holdout(self):
        rows = corpus()
        self.assertEqual(rows, corpus())
        self.assertEqual(len({r["target"] for r in rows}), 2000)
        train = {r["scenario"] for r in rows if r["split"] == "train"}
        val = [r for r in rows if r["split"] == "validation"]
        self.assertEqual(len(val), 300)
        self.assertTrue(train.isdisjoint(r["scenario"] for r in val))
        self.assertEqual(len({r["voice"] for r in rows}), 4)

    @patch("builtins.print")
    @patch("federfine.datasets.batches.generate")
    def test_resume_and_review(self, generate, _):
        def fake(rows, model, cli, path):
            path.parent.mkdir(exist_ok=True)
            write(path, rows)

        generate.side_effect = fake
        with TemporaryDirectory() as tmp:
            rows = [
                dict(raw="ah hi", target="Hi!", split="train"),
                dict(raw="no", target="No.", split="validation"),
                dict(raw="bad", target="Bad.", split="train"),
            ]
            for _ in range(3):
                folder = batches(rows, Path("m"), "cli", Path(tmp), 1, size=2)
            self.assertEqual(generate.call_count, 2)
            answers = iter(["e", "Hi.", "a", "r"])
            curate(folder, lambda _: next(answers))
            curate(folder, lambda _: self.fail("already reviewed"))
            export(folder)
            self.assertEqual(load_pairs([folder / "train.jsonl"])[0][1], "Hi.")
            self.assertEqual(len(list(read_rows(folder / "validation.jsonl"))), 1)
            with self.assertRaises(ValueError):
                load_pairs([folder / "validation.jsonl"])

    def test_metrics(self):
        row = {"raw": "Keep Git.", "target": "Keep Git.", "terms": ["Git", "Go", "it"]}
        stats = metrics([row], ["Keep Go."])
        self.assertEqual(stats["term_recall"], 0)
        self.assertEqual(stats["distractor_rate"], 0.5)
        self.assertEqual(stats["preserved"], 0)
        self.assertEqual(stats["wer"], 0.5)
        self.assertEqual(stats["cer"], 0.2222)


class RegistryTests(unittest.TestCase):
    def test_public_repo_is_refused(self):
        from federfine.datasets.registry import require_private
        from unittest.mock import Mock

        api = Mock()
        api.repo_info.return_value.private = False
        with self.assertRaises(ValueError):
            require_private(api, "user/data", "dataset")

    def test_public_repo_allowed_when_explicit(self):
        from federfine.datasets.registry import upload_pairs
        from unittest.mock import Mock

        api = Mock()
        api.repo_info.return_value.private = False
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "train.jsonl"
            write(file, [dict(raw="ah hi", target="Hi!")])
            upload_pairs(api, "user/data", file, allow_public=True)
            api.upload_file.assert_called_once()

    def test_upload_excludes_spoken_and_metadata(self):
        from federfine.datasets.registry import upload_pairs
        from unittest.mock import Mock

        api = Mock()
        api.repo_info.return_value.private = True
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "train.jsonl"
            write(
                file,
                [dict(raw="ah hi", target="Hi!", spoken="unused", voice="private")],
            )
            upload_pairs(api, "user/data", file)
            content = api.upload_file.call_args.kwargs["path_or_fileobj"]
            self.assertNotIn(b"unused", content)
            self.assertNotIn(b"private", content)


class NotebookTests(unittest.TestCase):
    def test_colab_cells(self):
        import json

        for path in Path("notebooks").glob("*.ipynb"):
            self.check_cells(json.loads(path.read_text()))

    def check_cells(self, notebook):
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertEqual(cell["outputs"], [])
                compile("".join(cell["source"]), "colab", "exec")
