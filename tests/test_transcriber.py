import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

from voice_dictation.config import DEFAULT_CONFIG
from voice_dictation.transcriber import (
    TranscriptResult,
    TranscriptionError,
    _decode_riva_recognize_response,
    _encode_riva_recognize_request,
    build_prompt,
    clean_transcript_text,
    detect_audio_mime,
    is_whisper_hallucination,
    transcribe_audio,
    transcribe_with_provider,
)


def _mock_response(status_code: int, json_body: dict | None = None, text: str = "") -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text or (str(json_body) if json_body else "")
    resp.json.return_value = json_body or {}
    return resp


class TestTranscriber(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.audio = Path(self.tmp.name) / "sample.wav"
        self.audio.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64)
        self.cfg = copy.deepcopy(DEFAULT_CONFIG)
        self.glossary = ["Hermes", "AGY", "NeuralKats", "Forged Lavente"]

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_prompt_includes_glossary_and_strict_output_rule(self):
        prompt = build_prompt(self.glossary, mode="natural_clean")
        self.assertIn("NeuralKats", prompt)
        self.assertIn("Forged Lavente", prompt)
        self.assertIn("ONLY", prompt)

    def test_gemini_flash_lite_uses_generate_content_endpoint(self):
        self.cfg["gemini"]["model"] = "gemini-3.5-flash-lite"
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return _mock_response(
                200,
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "Bro, cek repo NeuralKats."}]}}
                    ]
                },
            )

        with patch("httpx.post", side_effect=fake_post), patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-gem-key"
        ):
            res = transcribe_with_provider("gemini", self.audio, self.glossary, self.cfg)
            self.assertEqual(res.text, "Bro, cek repo NeuralKats.")
            self.assertEqual(res.provider, "gemini")
            self.assertIn("gemini-3.5-flash-lite:generateContent", captured["url"])
            self.assertEqual(captured["headers"]["x-goog-api-key"], "fake-gem-key")

    def test_gemini_transcribe_model_uses_interactions_endpoint(self):
        self.cfg["gemini"]["model"] = "gemini-3.5-transcribe"
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["json"] = json
            return _mock_response(
                200,
                {
                    "steps": [
                        {"type": "model_output", "content": [{"type": "text", "text": "Halo dunia."}]}
                    ]
                },
            )

        with patch("httpx.post", side_effect=fake_post), patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-gem-key"
        ):
            res = transcribe_with_provider("gemini", self.audio, self.glossary, self.cfg)
            self.assertEqual(res.text, "Halo dunia.")
            self.assertTrue(captured["url"].endswith("/v1beta/interactions"))
            self.assertEqual(captured["json"]["model"], "gemini-3.5-transcribe")

    def test_nvidia_adapter_disables_thinking_and_parses_content(self):
        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["json"] = json
            return _mock_response(
                200,
                {"choices": [{"message": {"content": "Check repo Hermes."}}]},
            )

        with patch("httpx.post", side_effect=fake_post), patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-nv-key"
        ):
            res = transcribe_with_provider("nvidia", self.audio, self.glossary, self.cfg)
            self.assertEqual(res.text, "Check repo Hermes.")
            self.assertEqual(captured["json"]["chat_template_kwargs"], {"enable_thinking": False})

    def test_riva_protobuf_encode_and_decode_roundtrip(self):
        req = _encode_riva_recognize_request(b"\x01\x02\x03\x04", sample_rate=16000, channels=1, language="id")
        self.assertIn(b"id", req)
        self.assertIn(b"\x01\x02\x03\x04", req)

        # Build valid Riva RecognizeResponse: field 1 -> field 1 -> field 1 = "Halo bro"
        def _ld(num: int, payload: bytes) -> bytes:
            return bytes([(num << 3) | 2, len(payload)]) + payload

        resp = _ld(1, _ld(1, _ld(1, b"Halo bro")))
        self.assertEqual(_decode_riva_recognize_response(resp), "Halo bro")

    def test_fallback_chain_moves_from_failed_gemini_to_nvidia_whisper(self):
        with patch("voice_dictation.transcriber._transcribe_gemini", side_effect=TranscriptionError("rate limit")), \
             patch("voice_dictation.transcriber._transcribe_nvidia_whisper") as mock_nw:
            mock_nw.return_value = TranscriptResult("Fallback whisper ok.", "nvidia-whisper", "openai/whisper-large-v3 (id)", 1.0)
            res = transcribe_audio(self.audio, self.glossary, self.cfg)
            self.assertEqual(res.provider, "nvidia-whisper")
            self.assertEqual(res.text, "Fallback whisper ok.")

    def test_fallback_chain_moves_from_failed_gemini_to_nvidia(self):
        self.cfg["provider_chain"] = ["gemini", "nvidia"]
        def fake_post(url, headers=None, json=None, timeout=None):
            if "googleapis.com" in url:
                raise httpx.ConnectError("network down")
            return _mock_response(
                200,
                {"choices": [{"message": {"content": "Fallback transcript ok."}}]},
            )

        with patch("httpx.post", side_effect=fake_post), patch(
            "voice_dictation.transcriber.resolve_api_key",
            side_effect=lambda p, **kw: "fake-key",
        ), patch("time.sleep"):
            res = transcribe_audio(self.audio, self.glossary, self.cfg)
            self.assertEqual(res.provider, "nvidia")
            self.assertEqual(res.text, "Fallback transcript ok.")

    def test_detect_audio_mime_handles_telegram_ogg_and_mp3(self):
        self.assertEqual(detect_audio_mime(Path("voice.ogg")), "audio/ogg")
        self.assertEqual(detect_audio_mime(Path("voice.oga")), "audio/ogg")
        self.assertEqual(detect_audio_mime(Path("clip.mp3")), "audio/mpeg")
        self.assertEqual(detect_audio_mime(Path("clip.wav")), "audio/wav")

    def test_all_providers_failing_raises_aggregated_error(self):
        self.cfg["provider_chain"] = ["gemini", "nvidia"]
        with patch("voice_dictation.transcriber.resolve_api_key", return_value=None):
            with self.assertRaises(TranscriptionError) as ctx:
                transcribe_audio(self.audio, self.glossary, self.cfg)
            self.assertIn("gemini", str(ctx.exception))
            self.assertIn("nvidia", str(ctx.exception))

    def test_build_prompt_includes_context_hint_guardrail(self):
        p = build_prompt(
            ["Katsyaa"],
            mode="natural_clean",
            context_hint="App: Gnome-terminal | Workspace: katsyaa-desktop",
        )
        self.assertIn("Katsyaa", p)
        self.assertIn("Workspace: katsyaa-desktop", p)
        self.assertIn("never copy unspoken text", p)

    def test_transcribe_audio_applies_deterministic_corrections(self):
        fake_resp = _mock_response(
            200,
            {"outputs": [{"type": "text", "text": "Buka maskot Kapersky di proyek ini."}]},
        )
        with patch("httpx.post", return_value=fake_resp), patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-key"
        ):
            res = transcribe_audio(
                self.audio,
                self.glossary,
                self.cfg,
                provider_override="gemini",
                context_hint="Workspace: katsyaa-desktop",
                corrections={"kapersky": "Katsyaa"},
            )
            self.assertEqual(res.text, "Buka maskot Katsyaa di proyek ini.")

    def test_gemini_vision_two_step_refines_proper_noun_and_blocks_hijack(self):
        calls = []

        def fake_post(url, *, headers=None, json=None, **kw):
            calls.append((url, json))
            if "interactions" in url:
                return _mock_response(
                    200,
                    {"outputs": [{"type": "text", "text": "Buka maskot Kapersky di browser."}]},
                )
            return _mock_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": "Buka maskot Katsyaa di browser."}]}}]},
            )

        with tempfile.TemporaryDirectory() as tmp:
            jpg = Path(tmp) / "win.jpg"
            jpg.write_bytes(b"\xff\xd8\xff\xd9")
            with patch("httpx.post", side_effect=fake_post), patch(
                "voice_dictation.transcriber.resolve_api_key", return_value="fake-key"
            ):
                res = transcribe_audio(
                    self.audio,
                    self.glossary,
                    self.cfg,
                    provider_override="gemini",
                    image_path=jpg,
                )
        self.assertEqual(len(calls), 2)
        self.assertIn("/interactions", calls[0][0])
        self.assertIn("gemini-3.5-flash-lite:generateContent", calls[1][0])
        self.assertEqual(res.text, "Buka maskot Katsyaa di browser.")

        # Now simulate a hallucinated screenshot hijack -> safety guard must reject it!
        def fake_hijack(url, *, headers=None, json=None, **kw):
            if "interactions" in url:
                return _mock_response(
                    200,
                    {"outputs": [{"type": "text", "text": "The green circle is ready."}]},
                )
            return _mock_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": "Mau donat? Hehe.."}]}}]},
            )

        with tempfile.TemporaryDirectory() as tmp:
            jpg = Path(tmp) / "win.jpg"
            jpg.write_bytes(b"\xff\xd8\xff\xd9")
            with patch("httpx.post", side_effect=fake_hijack), patch(
                "voice_dictation.transcriber.resolve_api_key", return_value="fake-key"
            ):
                res2 = transcribe_audio(
                    self.audio,
                    self.glossary,
                    self.cfg,
                    provider_override="gemini",
                    image_path=jpg,
                )
        self.assertEqual(res2.text, "The green circle is ready.")

    def test_whisper_hallucination_filter_rejects_silence_phrases(self):
        self.assertTrue(is_whisper_hallucination("terima kasih telah menonton"))
        self.assertTrue(is_whisper_hallucination("Terima kasih telah menonton!"))
        self.assertTrue(is_whisper_hallucination("Thank you for watching."))
        self.assertFalse(is_whisper_hallucination("Terima kasih bro, lanjut aja."))

    def test_gemini_transcribe_failure_falls_back_to_flash_lite_before_whisper(self):
        urls = []

        def fake_post(url, *, headers=None, json=None, **kw):
            urls.append(url)
            if "interactions" in url:
                return _mock_response(503, {"error": "unavailable"})
            return _mock_response(
                200,
                {"candidates": [{"content": {"parts": [{"text": "Fallback flash-lite sukses."}]}}]},
            )

        with patch("httpx.post", side_effect=fake_post), patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-key"
        ), patch("time.sleep"):
            res = transcribe_audio(self.audio, self.glossary, self.cfg)
        self.assertEqual(res.provider, "gemini")
        self.assertEqual(res.model, "gemini-3.5-flash-lite")
        self.assertEqual(res.text, "Fallback flash-lite sukses.")
        self.assertTrue(any("interactions" in u for u in urls))
        self.assertTrue(any("gemini-3.5-flash-lite:generateContent" in u for u in urls))

    def test_clean_transcript_text_strips_fillers_stutters_and_preserves_reduplications(self):
        self.assertEqual(clean_transcript_text("Oke, Bro. eh, ceritanya gua cek ee di di katalog."), "Oke, Bro. Ceritanya gua cek di katalog.")
        self.assertEqual(clean_transcript_text("Config. Hmm. Cron token wise."), "Config. Cron token wise.")
        self.assertEqual(clean_transcript_text("Config. Hmm. Cron token wise. Tunggu..."), "Config. Cron token wise. Tunggu...")
        self.assertEqual(clean_transcript_text("Oh, by the way, lebih lebih lebih sederhana."), "By the way, lebih sederhana.")
        self.assertEqual(clean_transcript_text("Lalu Canva, Canva cuma tempat taruh gambar."), "Lalu Canva cuma tempat taruh gambar.")
        self.assertEqual(clean_transcript_text("Langsung langsung cek konteksnya konteksnya."), "Langsung cek konteksnya.")
        self.assertEqual(clean_transcript_text("Eh, enggak jadi, itu fitur-fitur bener-bener bagus."), "Eh, enggak jadi, itu fitur-fitur bener-bener bagus.")
        self.assertEqual(clean_transcript_text("Tes satu satu dan pakai em dash 10 mm."), "Tes satu satu dan pakai em dash 10 mm.")
        self.assertEqual(clean_transcript_text("Pindahin ee ke .env aja."), "Pindahin ke .env aja.")
        self.assertEqual(clean_transcript_text("Oke. Ee halo. npm run dev."), "Oke. Halo. npm run dev.")
        self.assertEqual(clean_transcript_text("di ee di katalog"), "di katalog")
        self.assertEqual(clean_transcript_text("Ee, hmm, oh."), "")
        once = clean_transcript_text("Ee lu cek di di eh reponya ya, hmm. Oh, oke.")
        self.assertEqual(clean_transcript_text(once), once)

    def test_whisper_hallucination_filter_catches_repeated_loops(self):
        self.assertTrue(is_whisper_hallucination("terima kasih terima kasih terima kasih"))
        self.assertTrue(is_whisper_hallucination("hai hai hai hai"))
        self.assertTrue(is_whisper_hallucination("halo, halo, halo!"))
        self.assertFalse(is_whisper_hallucination("Hai bro, cek repo ini."))

    def test_build_prompt_mentions_ee_oh_hmm_and_stutters(self):
        p = build_prompt(["Lynk.id", "Freebuff"], mode="natural_clean")
        for tok in ("'ee'", "'eh'", "'oh'", "'hmm'", "stutters", "Lynk.id"):
            self.assertIn(tok, p)

    def test_llm_cleanup_pass_polishes_rambling_and_blocks_unsafe_edits(self):
        calls = []

        def fake_clean(url, *, headers=None, json=None, **kw):
            calls.append(url)
            if "interactions" in url:
                return _mock_response(200, {"outputs": [{"type": "text", "text": "Oke saya belum tahu saya belum tahu apakah linktree ini jalan atau enggak ya."}]})
            return _mock_response(200, {"candidates": [{"content": {"parts": [{"text": "Oke, saya belum tahu apakah linktree ini jalan atau enggak."}]}}]})

        with patch("httpx.post", side_effect=fake_clean), patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-key"
        ):
            res = transcribe_audio(
                self.audio, self.glossary, self.cfg, provider_override="gemini",
                corrections={"linktree": "Lynk.id"},
            )
        self.assertTrue(res.cleanup_used)
        self.assertEqual(res.text, "Oke, saya belum tahu apakah Lynk.id ini jalan atau enggak.")
        self.assertIn("saya belum tahu saya belum tahu", res.raw_text)
        self.assertEqual(len(calls), 2)

        # Short clean sentence (<24 words, no phrase repeat) skips LLM cleanup pass completely
        with patch("httpx.post", return_value=_mock_response(200, {"outputs": [{"type": "text", "text": "Bro, cek yang ada di Nine Router sekarang juga ya."}]})) as mshort, patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-key"
        ):
            res_s = transcribe_audio(
                self.audio, self.glossary, self.cfg, provider_override="gemini",
                corrections={"nine router": "9router"},
            )
        self.assertFalse(res_s.cleanup_used)
        self.assertEqual(mshort.call_count, 1)
        self.assertEqual(res_s.text, "Bro, cek yang ada di 9router sekarang juga ya.")

        # Negation flip must be rejected by safety guard
        flip_cfg = copy.deepcopy(self.cfg)
        flip_cfg["cleanup"]["min_words"] = 8
        def fake_flip(url, *, headers=None, json=None, **kw):
            if "interactions" in url:
                return _mock_response(200, {"outputs": [{"type": "text", "text": "Jangan eksekusi dulu untuk perubahan database di repo ini ya."}]})
            return _mock_response(200, {"candidates": [{"content": {"parts": [{"text": "Eksekusi dulu untuk perubahan database di repo ini."}]}}]})

        with patch("httpx.post", side_effect=fake_flip), patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-key"
        ):
            res2 = transcribe_audio(self.audio, self.glossary, flip_cfg, provider_override="gemini")
        self.assertFalse(res2.cleanup_used)
        self.assertIn("Jangan eksekusi", res2.text)

        # Verbatim mode must preserve fillers and skip cleanup pass
        self.cfg["gemini"]["mode"] = "verbatim"
        with patch("httpx.post", return_value=_mock_response(200, {"outputs": [{"type": "text", "text": "Ee lu cek di di repo."}]})) as mpost, patch(
            "voice_dictation.transcriber.resolve_api_key", return_value="fake-key"
        ):
            res3 = transcribe_audio(self.audio, self.glossary, self.cfg, provider_override="gemini")
        self.assertEqual(res3.text, "Ee lu cek di di repo.")
        self.assertEqual(mpost.call_count, 1)


if __name__ == "__main__":
    unittest.main()
