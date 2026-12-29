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
             "--whisper-cpu-decoder", "--whisper-hip"},
        )
        for option in self.options.values():
            with self.subTest(option=option["name"]):
                self.assertEqual(set(option["commands"]), {"serve asr", "transcribe"})
                self.assertEqual(option["providers"], ["whisper-large-v3-turbo"])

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

    def test_manifest_only_registers_turbo(self):
        self.assertEqual([model["id"] for model in self.manifest["models"]],
                         ["whisper-large-v3-turbo"])
        self.assertEqual([provider["id"] for provider in self.manifest["providers"]],
                         ["whisper-large-v3-turbo"])


if __name__ == "__main__":
    unittest.main()
