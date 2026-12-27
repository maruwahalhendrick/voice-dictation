import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_dictation.config import (
    DEFAULT_CORRECTIONS,
    DEFAULT_GLOSSARY,
    add_glossary_term,
    apply_corrections,
    load_config,
    load_corrections,
    load_glossary,
    resolve_api_key,
    save_correction,
    sync_defaults,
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
            self.assertTrue(add_glossary_term("CustomMascot", config_dir=cfg_dir))
            self.assertFalse(add_glossary_term("custommascot", config_dir=cfg_dir))
            self.assertIn("CustomMascot", load_glossary(config_dir=cfg_dir))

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

    def test_sync_defaults_merges_without_overwriting_and_applies_confirmed_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            cfg_dir.mkdir(exist_ok=True)
            (cfg_dir / "glossary.txt").write_text("Hermes\n", encoding="utf-8")
            save_correction("linktree", "CustomLink", config_dir=cfg_dir)
            added_t, added_c = sync_defaults(config_dir=cfg_dir)
            self.assertIn("Lynk.id", added_t)
            self.assertIn("SCP", added_t)
            self.assertIn("Naufal", added_t)
            self.assertTrue(any(w == "@link" for w, _ in added_c))
            corrs = load_corrections(config_dir=cfg_dir)
            self.assertEqual(corrs["linktree"], "CustomLink")
            self.assertEqual(
                apply_corrections(
                    "Cek tugas di @link, buka nvganim untuk sphtml, dan model speakernya mati.",
                    corrs,
                ),
                "Cek tugas di Edlink, buka NVIDIA NIM untuk SPA HTML, dan model pickernya mati.",
            )
            self.assertEqual(
                apply_corrections("Bandingin punya novel dan cek linktree.", DEFAULT_CORRECTIONS),
                "Bandingin punya Naufal dan cek Lynk.id.",
            )
            self.assertEqual(
                apply_corrections("Halo, Fred. Cek ini.", DEFAULT_CORRECTIONS),
                "Halo, bre. Cek ini.",
            )
            self.assertEqual(
                apply_corrections("Halo Fred, cek ini.", DEFAULT_CORRECTIONS),
                "Halo, bre, cek ini.",
            )
            self.assertEqual(
                apply_corrections(
                    "Tanya Ibu Moneita, Ibu Moneta, dan Ibu Mona Ita soal anti-gravity CLI, anti-graph, serta nano banananya.",
                    DEFAULT_CORRECTIONS,
                ),
                "Tanya Ibu Moneyta, Ibu Moneyta, dan Ibu Moneyta soal Antigravity CLI, Antigravity, serta Nano Banana-nya.",
            )
            self.assertEqual(
                apply_corrections(
                    "Nyalain Nighthawk router dan cek Nine Router untuk laporan CV HW Staff.",
                    DEFAULT_CORRECTIONS,
                ),
                "Nyalain 9router dan cek 9router untuk laporan CV HMW Stuff.",
            )
            self.assertEqual(
                apply_corrections(
                    "Cariin logo HMW Staff dan bikin greeting cards untuk PSL.",
                    DEFAULT_CORRECTIONS,
                ),
                "Cariin logo HMW Stuff dan bikin greeting cards untuk BSL.",
            )
            self.assertEqual(
                apply_corrections(
                    "Smart inges pakai P harness dengan Nvidia PL dan model 3,5 PL.",
                    DEFAULT_CORRECTIONS,
                ),
                "smart ingest pakai Pi harness dengan NVIDIA Nemotron 3.5 Super VL dan model 3.5 Super VL.",
            )
            self.assertEqual(
                apply_corrections(
                    "Publish ke Marwah Hall Hendryk dari Mah Hall, taruh trafik email di folder Mac Down, CV HMW.stuff dan CVhmw.stuff, ngikutin novel, cek pemakaian traktir.",
                    DEFAULT_CORRECTIONS,
                ),
                "Publish ke Maruwahal Hendrick dari Maruwahal, taruh draft email di folder Markdown, CV HMW Stuff dan CV HMW Stuff, ngikutin Naufal, cek pemakaian terakhir.",
            )
            self.assertEqual(
                apply_corrections(
                    "Pro tolong buat in key ar-nya buat Smart Ingges.",
                    DEFAULT_CORRECTIONS,
                ),
                "Bro, tolong buatin QR-nya buat smart ingest.",
            )
            self.assertEqual(
                apply_corrections(
                    "Buat alat M3 1,7P di Piharmas dan Piharnas bukan di Hermas, cek smart English, deep-tech berita harian, butuh Dexer, retrieval augmented crap, lakukan di kursif untuk model ALM 3.",
                    DEFAULT_CORRECTIONS,
                ),
                "Buat LFM3 1.7B di Pi harness dan Pi harness bukan di Hermes, cek smart ingest, deep dive berita harian, butuh indexer, Retrieval-Augmented Generation, lakukan recursive untuk model LFM3.",
            )
            self.assertEqual(
                apply_corrections(
                    "Model satu sampai tiga pilihan parameter tetap punya pilihan desain.",
                    DEFAULT_CORRECTIONS,
                ),
                "Model satu sampai tiga billion parameter tetap punya pilihan desain.",
            )
            self.assertEqual(
                apply_corrections(
                    "Pakai collab MCP buat P-harness dan hasil fan tuning LFM 3, bisa pakai P atau OMP.",
                    DEFAULT_CORRECTIONS,
                ),
                "Pakai Colab MCP buat Pi harness dan hasil fine-tuning LFM3, bisa pakai Pi atau OMP.",
            )
            self.assertEqual(
                apply_corrections(
                    "Tolong cek at Lingua dan buka Google Collab untuk model Kaktus Needle 3.",
                    DEFAULT_CORRECTIONS,
                ),
                "Tolong cek Edlink gua dan buka Google Colab untuk model Cactus Needle 3.",
            )
            self.assertEqual(
                apply_corrections(
                    "Token Kael'thas di Telegram BTech pakai harness B, ganti ke Lap Feri, cek Kacie dan Karsia, repo artex, dan Finnish.ai.",
                    DEFAULT_CORRECTIONS,
                ),
                "Token Edlink di Telegram Pi-Tek pakai harness Pi, ganti ke Latveria, cek Katsyaa dan Katsyaa, repo ARTEX, dan Venice.ai.",
            )
            self.assertFalse(load_config(config_dir=cfg_dir)["cleanup"]["enabled"])


if __name__ == "__main__":
    unittest.main()
