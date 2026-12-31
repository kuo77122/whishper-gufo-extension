import json
import unittest
from pathlib import Path


class ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads((Path(__file__).resolve().parents[1] / "extension.json").read_text())
        cls.options = {option["name"]: option for option in cls.manifest["options"]}

    def test_only_supported_options_are_public(self):
        self.assertEqual(
            set(self.options),
            {"--whisper-npu-designs", "--whisper-encoder-attention",
             "--whisper-cascade-short-designs", "--whisper-timestamps",
             "--whisper-cpu-decoder", "--whisper-hip", "--whisper-draft-model",
             "--whisper-speculative-tokens", "--whisper-multilingual-draft"},
        )
        for option in self.options.values():
            with self.subTest(option=option["name"]):
                self.assertEqual(set(option["commands"]), {"serve asr", "transcribe"})
        turbo, v2, v3, breeze = ("whisper-large-v3-turbo", "whisper-large-v2",
                                 "whisper-large-v3", "breeze-asr-26")
        for name, providers in {
            "--whisper-timestamps": {turbo, v2, v3},
            "--whisper-hip": {turbo, v2, v3, breeze},
            "--whisper-draft-model": {v2, v3},
            "--whisper-speculative-tokens": {v2, v3},
            "--whisper-multilingual-draft": {v3},
            "--whisper-cpu-decoder": {turbo},
            "--whisper-encoder-attention": {turbo},
            "--whisper-npu-designs": {turbo},
            "--whisper-cascade-short-designs": {turbo},
        }.items():
            with self.subTest(option=name):
                self.assertEqual(set(self.options[name]["providers"]), providers)

    def test_help_distinguishes_qualified_and_experimental_modes(self):
        attention = self.options["--whisper-encoder-attention"]["help"]
        for description in ("--whisper-cpu-decoder", "cascade", "qualified", "cpu", "native",
                            "experimental", "amd", "source-build-only"):
            with self.subTest(description=description):
                self.assertIn(description, attention)
        short = self.options["--whisper-cascade-short-designs"]["help"]
        self.assertIn("Experimental", short)
        self.assertIn("cascade", short)
        self.assertIn("--whisper-cpu-decoder", short)
        self.assertIn("no NPU required", self.options["--whisper-hip"]["help"])

    def test_each_registered_model_has_locked_weights(self):
        root = Path(__file__).resolve().parents[1]
        models = {m["id"]: m for m in self.manifest["models"]}
        providers = {p["id"] for p in self.manifest["providers"]}
        lock = json.loads((root / "models.lock.json").read_text())["models"]
        self.assertEqual(models.keys(), providers)
        self.assertEqual(models.keys(), lock.keys())
        for model_id, model in models.items():
            with self.subTest(model=model_id):
                comp, = model["components"]
                entry = lock[model_id]["weights"]
                self.assertEqual(comp["source"], entry["source"])
                self.assertEqual(set(comp["include"]), {f["path"] for f in entry["files"]})


if __name__ == "__main__":
    unittest.main()
