import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_dictation.config import (
    DEFAULT_GLOSSARY,
    add_glossary_term,
    apply_corrections,
    load_config,
    load_corrections,
    load_glossary,
    resolve_api_key,
    save_correction,
)


class TestConfig(unittest.TestCase):
    def test_load_config_bootstraps_defaults_and_deep_merges_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            cfg = load_config(config_dir=cfg_dir)
            self.assertEqual(cfg["provider_chain"], ["gemini", "nvidia-whisper", "local-whisper"])
            self.assertEqual(cfg["gemini"]["model"], "gemini-3.5-transcribe")
            self.assertEqual(cfg["nvidia_whisper"]["language"], "id")
            self.assertTrue((cfg_dir / "config.json").exists())

            # Partial override should preserve untouched defaults
            (cfg_dir / "config.json").write_text(
                json.dumps({"gemini": {"model": "gemini-3.5-flash-lite"}}),
                encoding="utf-8",
            )
            cfg2 = load_config(config_dir=cfg_dir)
            self.assertEqual(cfg2["gemini"]["model"], "gemini-3.5-flash-lite")
            self.assertEqual(cfg2["gemini"]["timeout_sec"], 45)
            self.assertEqual(cfg2["recorder"]["max_duration_sec"], 300)
            self.assertEqual(cfg2["nvidia"]["enable_thinking"], False)

    def test_load_glossary_bootstraps_and_filters_comments(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            terms = load_glossary(config_dir=cfg_dir)
            self.assertIn("Hermes", terms)
            self.assertIn("Forged Lavente", terms)
            self.assertEqual(terms, DEFAULT_GLOSSARY)

            (cfg_dir / "glossary.txt").write_text(
                "# comment line\n\n  NeuralKats  \nAGY\n# another\n",
                encoding="utf-8",
            )
            self.assertEqual(load_glossary(config_dir=cfg_dir), ["NeuralKats", "AGY"])

    def test_resolve_api_key_precedence_env_over_local_dotenv_over_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            cfg_dir.mkdir()
            fallback_env = Path(tmp) / "hermes.env"
            (cfg_dir / ".env").write_text('NVIDIA_API_KEY="from-local"\n', encoding="utf-8")
            fallback_env.write_text('NVIDIA_API_KEY="from-hermes"\n', encoding="utf-8")

            with patch.dict(os.environ, {"NVIDIA_API_KEY": "from-env"}, clear=False):
                self.assertEqual(
                    resolve_api_key("nvidia", config_dir=cfg_dir, hermes_env=fallback_env),
                    "from-env",
                )

            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(
                    resolve_api_key("nvidia", config_dir=cfg_dir, hermes_env=fallback_env),
                    "from-local",
                )
                (cfg_dir / ".env").unlink()
                self.assertEqual(
                    resolve_api_key("nvidia", config_dir=cfg_dir, hermes_env=fallback_env),
                    "from-hermes",
                )

    def test_resolve_gemini_key_uses_keyring_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            with patch.dict(os.environ, {}, clear=True), patch(
                "voice_dictation.config._read_gemini_keyring", return_value="from-keyring"
            ):
                self.assertEqual(
                    resolve_api_key("gemini", config_dir=cfg_dir),
                    "from-keyring",
                )

    def test_add_glossary_term_and_corrections_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            self.assertTrue(add_glossary_term("Katsyaa", config_dir=cfg_dir))
            self.assertFalse(add_glossary_term("katsyaa", config_dir=cfg_dir))
            self.assertIn("Katsyaa", load_glossary(config_dir=cfg_dir))

            save_correction("kapersky", "Katsyaa", config_dir=cfg_dir)
            save_correction("gateway teleran", "Gateway Telegram", config_dir=cfg_dir)
            corrs = load_corrections(config_dir=cfg_dir)
            self.assertEqual(corrs["kapersky"], "Katsyaa")
            self.assertIn("Gateway Telegram", load_glossary(config_dir=cfg_dir))

            fixed = apply_corrections(
                "Cek Kapersky di gateway teleran sekarang, bukan kaperskynya.",
                corrs,
            )
            self.assertEqual(
                fixed,
                "Cek Katsyaa di Gateway Telegram sekarang, bukan kaperskynya.",
            )


if __name__ == "__main__":
    unittest.main()
