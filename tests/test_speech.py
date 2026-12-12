import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from federfine.training.speech import recordings


class SpeechTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.manifest = Path(folder.name) / "clips.jsonl"
        (self.manifest.parent / "a.wav").touch()
        self.row = dict(audio="a.wav", lang="de", split="asr", verbatim="Ähm, ja.")

    def test_relative_audio(self):
        self.manifest.write_text(json.dumps(self.row))
        self.assertEqual(
            recordings(self.manifest)[0]["audio"], self.manifest.parent / "a.wav"
        )

    def test_duplicate_path_across_splits(self):
        self.manifest.write_text(
            json.dumps(self.row)
            + "\n"
            + json.dumps(dict(self.row, audio="./a.wav", split="cleanup", target="Ja."))
        )
        with self.assertRaises(ValueError):
            recordings(self.manifest)

    def test_target_required(self):
        self.manifest.write_text(json.dumps(dict(self.row, split="test")))
        with self.assertRaises((ValueError, KeyError)):
            recordings(self.manifest)
