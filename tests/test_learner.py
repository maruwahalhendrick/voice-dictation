import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from voice_dictation.config import DEFAULT_CONFIG, load_corrections, load_glossary
from voice_dictation.learner import (
    CorrectionSuggestion,
    analyze_history,
    apply_suggestions,
    filter_safe_suggestions,
    is_safe_correction_key,
    read_history,
)


def _mock_response(status_code: int, body: dict):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    resp.text = json.dumps(body)
    return resp


class TestLearner(unittest.TestCase):
    def test_read_history_skips_bad_lines_and_respects_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            (state_dir / "history.jsonl").write_text(
                '{"text": "satu"}\nnot-json\n{"text": "dua"}\n{"text": "tiga"}\n',
                encoding="utf-8",
            )
            rows = read_history(state_dir=state_dir, limit=2)
            self.assertEqual([r["text"] for r in rows], ["dua", "tiga"])

    def test_is_safe_correction_key_blocks_short_and_common_words(self):
        self.assertFalse(is_safe_correction_key("p", "Pi"))
        self.assertFalse(is_safe_correction_key("tie", "Pi"))
        self.assertFalse(is_safe_correction_key("yang", "Yang"))
        self.assertFalse(is_safe_correction_key("1234", "One"))
        self.assertTrue(is_safe_correction_key("atling", "Edlink"))
        self.assertTrue(is_safe_correction_key("anti gravity", "Antigravity"))
        self.assertTrue(is_safe_correction_key("Kacie ya", "Katsyaa"))

    def test_filter_safe_suggestions_dedupes_and_drops_unsafe_keys(self):
        terms, corrs = filter_safe_suggestions(
            ["Edlink", "Hermes", "ComfyUI", "atling"],
            [
                CorrectionSuggestion("atling", "Edlink", "phonetic"),
                CorrectionSuggestion("tie", "Pi", "too short"),
                CorrectionSuggestion("kapersky", "Katsyaa", "already known"),
            ],
            existing_glossary=["Hermes"],
            existing_corrections={"kapersky": "Katsyaa"},
        )
        self.assertEqual(terms, ["Edlink", "ComfyUI"])
        self.assertEqual([(c.wrong, c.right) for c in corrs], [("atling", "Edlink")])

    def test_analyze_history_and_apply_suggestions_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp) / "cfg"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            (cfg_dir / "glossary.txt").write_text("Hermes\n", encoding="utf-8")
            state_dir = Path(tmp) / "state"
            records = [
                {"provider": "gemini", "text": "Cek tugas gua di atling dan buka ComfyUI."},
                {"provider": "gemini", "text": "Buka anti gravity lagi dong."},
            ]
            llm_json = {
                "new_terms": ["Edlink", "ComfyUI"],
                "corrections": [
                    {"wrong": "atling", "right": "Edlink", "reason": "Salah dengar Edlink", "example": "cek atling"},
                    {"wrong": "anti gravity", "right": "Antigravity", "reason": "Terpisah spasi", "example": "anti gravity"},
                    {"wrong": "b", "right": "Pi", "reason": "unsafe short key", "example": "si b"},
                ],
                "summary": "Ditemukan istilah Edlink dan ComfyUI serta typo atling.",
            }
            fake_resp = _mock_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": json.dumps(llm_json)}]}}]},
            )
            with patch("httpx.post", return_value=fake_resp), patch(
                "voice_dictation.learner.resolve_api_key", return_value="fake-key"
            ):
                sug = analyze_history(records, DEFAULT_CONFIG, config_dir=cfg_dir)

            self.assertEqual(sug.new_terms, ["Edlink", "ComfyUI"])
            self.assertEqual([(c.wrong, c.right) for c in sug.corrections], [
                ("atling", "Edlink"),
                ("anti gravity", "Antigravity"),
            ])

            added_terms, added_corrs = apply_suggestions(sug, config_dir=cfg_dir, state_dir=state_dir)
            self.assertEqual(added_terms, ["Edlink", "ComfyUI"])
            self.assertEqual(len(added_corrs), 2)
            self.assertIn("Edlink", load_glossary(config_dir=cfg_dir))
            self.assertEqual(load_corrections(config_dir=cfg_dir)["atling"], "Edlink")
            self.assertTrue((state_dir / "learn_state.json").is_file())


if __name__ == "__main__":
    unittest.main()
