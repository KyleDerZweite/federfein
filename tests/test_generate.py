import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from federfine.datasets.generate import candidate, generate


class GenerationTests(unittest.TestCase):
    def test_empty_asr(self):
        with self.assertRaises(ValueError):
            candidate({"target": "Never infer missing speech."}, " ", Path("asr.bin"))

    @patch("federfine.datasets.generate.subprocess.run")
    def test_reference_stays_separate(self, run):
        def simulate(args, **kwargs):
            if args[0] == "whisper-cli":
                Path(str(args[-1]) + ".txt").write_text(" uh Wednesday\n")

        run.side_effect = simulate
        with TemporaryDirectory() as folder:
            output = Path(folder) / "result.jsonl"
            seed = {"lang": "en", "spoken": "Uh, Wednesday", "target": "Wednesday."}
            generate([seed], Path("asr.bin"), "whisper-cli", output)
            self.assertEqual(run.call_args_list[0].kwargs["input"], seed["spoken"])
            row = json.loads(output.read_text())
            self.assertEqual(row["target"], seed["target"])
            self.assertEqual(row["raw"], "uh Wednesday")
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_separate_targets(self):
        def targets(name):
            return {
                json.loads(line)["target"]
                for line in Path(name).read_text().splitlines()
            }

        self.assertTrue(targets("seeds.jsonl").isdisjoint(targets("examples.jsonl")))
