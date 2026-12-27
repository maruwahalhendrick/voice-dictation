import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from voice_dictation.config import DEFAULT_CONFIG
from voice_dictation.context import (
    extract_proper_nouns_from_text,
    extract_terms_from_identifier,
    extract_terms_from_window_title,
    gather_context,
    harvest_session_terms,
    harvest_workspace_terms,
    parse_xprop_window_info,
    sanitize_title,
)


class TestContext(unittest.TestCase):
    def test_extract_terms_from_identifier_keeps_distinctive_names_and_filters_stopwords(self):
        self.assertEqual(extract_terms_from_identifier("katsyaa-desktop"), ["Katsyaa"])
        self.assertEqual(extract_terms_from_identifier("edlink-audit"), ["Edlink"])
        self.assertEqual(extract_terms_from_identifier("Prospera.md"), ["Prospera"])
        self.assertEqual(extract_terms_from_identifier(".env"), [])
        self.assertEqual(extract_terms_from_window_title("π - marwhal"), ["Pi", "Pi CLI"])

    def test_extract_proper_nouns_and_sanitize_title_redact_secrets(self):
        dirty = "API sk-1234567890abcdef12345678 https://example.com/app?token=secretvalue Katsyaa"
        cleaned = sanitize_title(dirty)
        self.assertNotIn("sk-1234567890", cleaned)
        self.assertNotIn("token=secretvalue", cleaned)
        self.assertIn("Katsyaa", cleaned)

        nouns = extract_proper_nouns_from_text(
            "Lagi ngerjain maskot Katsyaa di HyperFrames dan Katsyaa sprite",
            min_count=2,
        )
        self.assertEqual(nouns, ["Katsyaa"])

    def test_parse_xprop_window_info_extracts_class_title_and_pid(self):
        sample = (
            'WM_CLASS(STRING) = "gnome-terminal-server", "Gnome-terminal"\n'
            '_NET_WM_NAME(UTF8_STRING) = "marwhal@E430: ~/hermes-default-workspace/katsyaa-desktop"\n'
            "_NET_WM_PID(CARDINAL) = 4242\n"
        )
        classes, title, pid = parse_xprop_window_info(sample)
        self.assertEqual(classes, ["gnome-terminal-server", "Gnome-terminal"])
        self.assertIn("katsyaa-desktop", title)
        self.assertEqual(pid, 4242)

    def test_harvest_workspace_and_session_terms(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "workspace"
            (ws / "katsyaa-desktop").mkdir(parents=True)
            (ws / "prospera-site").mkdir(parents=True)

            terms = harvest_workspace_terms([ws])
            self.assertIn("Katsyaa", terms)
            self.assertIn("Prospera", terms)

            # Fake AGY brain + Hermes sqlite
            agy_dir = root / "brain" / "conv-1"
            agy_dir.mkdir(parents=True)
            (agy_dir / "task.md").write_text(
                "Polish Katsyaa keyframes and Katsyaa sprite sheets with DespillEngine and DespillEngine.\n",
                encoding="utf-8",
            )
            db_path = root / "state.db"
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE sessions (title TEXT, started_at REAL)")
            conn.execute("INSERT INTO sessions VALUES ('Review Katsyaa animation in Cinnamon', 1000.0)")
            conn.commit()
            conn.close()

            stems = harvest_session_terms(agy_brain_dir=root / "brain", hermes_db=db_path)
            self.assertIn("Katsyaa", stems)
            self.assertIn("DespillEngine", stems)
            self.assertIn("Cinnamon", stems)

    def test_gather_context_merges_window_and_ambient_and_uses_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            (ws / "katsyaa-desktop").mkdir(parents=True)
            state_dir = root / "state"
            cfg = {
                **DEFAULT_CONFIG,
                "context": {
                    **DEFAULT_CONFIG["context"],
                    "workspace_roots": [str(ws)],
                    "cache_ttl_sec": 300,
                },
            }
            with patch(
                "voice_dictation.context.capture_active_window_context",
                return_value=("Gnome-terminal", "agy — Katsyaa", "katsyaa-desktop", ["Katsyaa", "SpriteRig"]),
            ):
                ctx = gather_context(
                    cfg,
                    static_glossary=["Hermes"],
                    include_window=True,
                    state_dir=state_dir,
                    agy_brain_dir=root / "no-agy",
                    hermes_db=root / "no.db",
                )
            self.assertEqual(ctx.app_class, "Gnome-terminal")
            self.assertIn("Katsyaa", ctx.dynamic_terms)
            self.assertIn("SpriteRig", ctx.dynamic_terms)
            self.assertIn("App: Gnome-terminal", ctx.prompt_hint())
            self.assertTrue((state_dir / "context_cache.json").is_file())

    def test_gather_context_filters_noisy_stopwords_and_camelcase_fragments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            (ws / "neural-kats-generate-hero-recap-cuman-hmw-stuff-desember-seingat-lalu").mkdir(parents=True)
            cfg = {
                **DEFAULT_CONFIG,
                "context": {**DEFAULT_CONFIG["context"], "workspace_roots": [str(ws)], "cache_ttl_sec": 0},
            }
            ctx = gather_context(
                cfg,
                static_glossary=["NeuralKats", "LifeOS", "HMW Stuff"],
                include_window=False,
                state_dir=root / "state",
                agy_brain_dir=root / "no-agy",
                hermes_db=root / "no.db",
            )
            for noisy in ("Neural", "Kats", "Generate", "Hero", "Recap", "Cuman", "HMW", "Stuff", "Desember", "Seingat", "Lalu"):
                self.assertNotIn(noisy, ctx.dynamic_terms)

    def test_extract_proper_nouns_skips_singleton_sentence_starters(self):
        text = "Walaupun dipakai gua bingung. Gimana menurut lu? \"Maksud gua\" Jalankan Selection. Lagi ngerjain Katsyaa di PKL."
        self.assertEqual(extract_proper_nouns_from_text(text, min_count=1), ["Katsyaa", "PKL"])
        # Repeated sentence-start proper noun IS preserved
        self.assertEqual(
            extract_proper_nouns_from_text("Katsyaa ringan. Katsyaa halus.", min_count=1),
            ["Katsyaa"],
        )

    def test_harvest_session_reads_planner_content_ignores_user_typos_and_outranks_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ws = root / "ws"
            (ws / "stale-prospera").mkdir(parents=True)

            log_dir = root / "brain" / "conv-live" / ".system_generated" / "logs"
            log_dir.mkdir(parents=True)
            (log_dir / "transcript.jsonl").write_text(
                '{"type":"USER_INPUT","content":"Bahas Karsia dan Kaktus di Collab"}\n'
                '{"type":"PLANNER_RESPONSE","content":"Kita pakai Decepticon dan Decepticon dengan Cactus serta Cactus di Colab."}\n',
                encoding="utf-8",
            )

            stems = harvest_session_terms(agy_brain_dir=root / "brain", hermes_db=root / "no.db")
            self.assertIn("Decepticon", stems)
            self.assertIn("Cactus", stems)
            self.assertNotIn("Karsia", stems)
            self.assertNotIn("Kaktus", stems)
            self.assertNotIn("Collab", stems)

            cfg = {
                **DEFAULT_CONFIG,
                "context": {**DEFAULT_CONFIG["context"], "workspace_roots": [str(ws)], "cache_ttl_sec": 0},
            }
            ctx = gather_context(
                cfg,
                static_glossary=["Hermes"],
                include_window=False,
                state_dir=root / "state",
                agy_brain_dir=root / "brain",
                hermes_db=root / "no.db",
            )
            self.assertLess(ctx.dynamic_terms.index("Decepticon"), ctx.dynamic_terms.index("Prospera"))


if __name__ == "__main__":
    unittest.main()
