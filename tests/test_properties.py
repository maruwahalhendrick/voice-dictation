"""Hypothesis property-based test suite generalizing every tested bug & behavior in voice-dictation."""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from voice_dictation.config import (
    _deep_merge,
    _parse_dotenv,
    add_glossary_term,
    apply_corrections,
    load_corrections,
    load_glossary,
    resolve_api_key,
    save_correction,
)
from voice_dictation.context import (
    _STOPWORDS,
    _dedupe_terms,
    _load_or_refresh_ambient_terms,
    extract_proper_nouns_from_text,
    extract_terms_from_identifier,
    parse_xprop_window_info,
    sanitize_title,
)
from voice_dictation.injector import TERMINAL_CLASSES, parse_xprop_wm_class, paste_shortcut_for_class
from voice_dictation.learner import (
    CorrectionSuggestion,
    filter_safe_suggestions,
    is_safe_correction_key,
    read_history,
)
from voice_dictation.recorder import RecordingTooShortError, read_state, stop_recording
from voice_dictation.transcriber import (
    TranscriptionError,
    TranscriptResult,
    _NEGATIONS,
    _clean_output,
    _decode_riva_recognize_response,
    _encode_riva_recognize_request,
    _is_safe_vision_edit,
    _pb_varint,
    build_prompt,
    is_whisper_hallucination,
    transcribe_audio,
)
from voice_dictation.vision import (
    DEFAULT_SENSITIVE_PATTERNS,
    clamp_geometry,
    is_sensitive_window,
    parse_window_geometry,
)

ALPHA_WORD = st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=4, max_size=12)
SIMPLE_JSON_LEAF = st.one_of(st.integers(-100, 100), st.booleans(), st.text(alphabet="abcdefghij0123", max_size=8))


# --- config.py properties ---

@given(
    base=st.dictionaries(st.text("abc", min_size=1, max_size=3), st.dictionaries(st.text("xyz", min_size=1, max_size=3), SIMPLE_JSON_LEAF, max_size=3), max_size=4),
    override=st.dictionaries(st.text("abc", min_size=1, max_size=3), st.dictionaries(st.text("xyz", min_size=1, max_size=3), SIMPLE_JSON_LEAF, max_size=3), max_size=4),
)
def test_prop_deep_merge_immutability_and_override_dominance(base, override):
    b_copy, o_copy = copy.deepcopy(base), copy.deepcopy(override)
    merged = _deep_merge(base, override)
    assert base == b_copy and override == o_copy
    for k, sub in override.items():
        for sk, sv in sub.items():
            assert merged[k][sk] == sv
    for k, sub in base.items():
        for sk, sv in sub.items():
            if k not in override or sk not in override[k]:
                assert merged[k][sk] == sv


@given(a=ALPHA_WORD, b=ALPHA_WORD, c=ALPHA_WORD)
def test_prop_apply_corrections_non_cascading_single_pass(a, b, c):
    if len({a.lower(), b.lower(), c.lower()}) < 3:
        return
    # Single-pass must map a -> b without cascading b -> c in the same pass.
    assert apply_corrections(a, {a: b, b: c}) == b


@given(
    pairs=st.lists(st.tuples(ALPHA_WORD, ALPHA_WORD), min_size=1, max_size=8, unique_by=lambda kv: kv[0].lower()),
    sentence=st.lists(ALPHA_WORD, min_size=1, max_size=12),
)
def test_prop_apply_corrections_order_independence(pairs, sentence):
    text = " ".join(sentence)
    fwd = apply_corrections(text, dict(pairs))
    rev = apply_corrections(text, dict(reversed(pairs)))
    assert fwd == rev


@given(wrong=ALPHA_WORD, right=ALPHA_WORD, prefix=st.sampled_from(["", "x"]), suffix=st.sampled_from(["", "y"]))
def test_prop_apply_corrections_word_boundary_and_case_insensitive(wrong, right, prefix, suffix):
    if wrong.lower() == right.lower():
        return
    token = prefix + wrong.upper() + suffix
    out = apply_corrections(f"hello {token} world", {wrong: right})
    if not prefix and not suffix:
        assert out == f"hello {right} world"
    else:
        assert out == f"hello {token} world"


@given(
    inner=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-'\" ", min_size=1, max_size=20).filter(lambda s: s.strip() == s),
    quote=st.sampled_from(['"', "'"]),
)
def test_prop_parse_dotenv_preserves_inner_quotes(inner, quote):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / ".env"
        p.write_text(f"MYKEY={quote}{inner}{quote}\n", encoding="utf-8")
        assert _parse_dotenv(p)["MYKEY"] == inner


@given(term=st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -", min_size=1, max_size=24).filter(lambda s: s.strip() and not s.strip().startswith("#")))
def test_prop_add_glossary_term_case_insensitive_idempotency(term):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        first = add_glossary_term(term, config_dir=d)
        before = load_glossary(config_dir=d)
        second = add_glossary_term(term.swapcase(), config_dir=d)
        after = load_glossary(config_dir=d)
        assert second is False
        assert before == after
        assert any(t.lower() == term.strip().lower() for t in after)
        if first:
            assert term.strip() in after


@given(wrong=ALPHA_WORD, right=ALPHA_WORD)
def test_prop_save_correction_case_insensitive_dedup_and_glossary_sync(wrong, right):
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        save_correction(wrong.lower(), right, config_dir=d)
        save_correction(wrong.upper(), right + "V2", config_dir=d)
        corrs = load_corrections(config_dir=d)
        matching = [k for k in corrs if k.lower() == wrong.lower()]
        assert len(matching) == 1
        assert corrs[matching[0]] == right + "V2"
        assert any(t.lower() == (right + "V2").lower() for t in load_glossary(config_dir=d))


@given(env_v=ALPHA_WORD, local_v=ALPHA_WORD, hermes_v=ALPHA_WORD)
def test_prop_resolve_api_key_strict_precedence(env_v, local_v, hermes_v):
    with tempfile.TemporaryDirectory() as tmp:
        cfg_d, h_env = Path(tmp) / "cfg", Path(tmp) / "hermes.env"
        cfg_d.mkdir()
        (cfg_d / ".env").write_text(f'NVIDIA_API_KEY="{local_v}"\n', encoding="utf-8")
        h_env.write_text(f'NVIDIA_API_KEY="{hermes_v}"\n', encoding="utf-8")
        with patch.dict(os.environ, {"NVIDIA_API_KEY": env_v}, clear=True):
            assert resolve_api_key("nvidia", config_dir=cfg_d, hermes_env=h_env) == env_v
        with patch.dict(os.environ, {}, clear=True):
            assert resolve_api_key("nvidia", config_dir=cfg_d, hermes_env=h_env) == local_v
            (cfg_d / ".env").unlink()
            assert resolve_api_key("nvidia", config_dir=cfg_d, hermes_env=h_env) == hermes_v


# --- context.py properties ---

@given(title=st.text(max_size=240), max_len=st.integers(min_value=-5, max_value=150))
def test_prop_sanitize_title_strict_length_bound_and_idempotency(title, max_len):
    out = sanitize_title(title, max_len=max_len)
    assert len(out) <= max(0, max_len)
    assert sanitize_title(out, max_len=max_len) == out


@given(
    prefix=st.sampled_from(["", "key_", "auth=", " "]),
    secret_head=st.sampled_from(["sk-", "nvapi-", "AIza", "ghp_"]),
    secret_body=st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", min_size=12, max_size=20),
    scheme=st.sampled_from(["http://", "https://", "HTTPS://", "HTTP://"]),
    query=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789=&", min_size=4, max_size=16),
)
def test_prop_sanitize_title_redacts_secrets_and_urls(prefix, secret_head, secret_body, scheme, query):
    secret = secret_head + secret_body
    dirty = f"{prefix}{secret} {scheme}user:pass@example.com/app?{query} Katsyaa"
    cleaned = sanitize_title(dirty, max_len=200)
    assert secret not in cleaned
    assert query not in cleaned
    assert "user:pass@" not in cleaned


@given(name=st.text(max_size=80))
def test_prop_extract_terms_from_identifier_invariants(name):
    terms = extract_terms_from_identifier(name)
    if name.startswith("."):
        assert terms == []
    lows = [t.lower() for t in terms]
    assert len(lows) == len(set(lows))
    for t in terms:
        assert 3 <= len(t) <= 36
        assert t.lower() not in _STOPWORDS
        assert any(c.isalpha() for c in t)


@given(
    terms=st.lists(st.text(max_size=16), max_size=30),
    excludes=st.sets(st.text(max_size=8), max_size=6),
    limit=st.one_of(st.none(), st.integers(min_value=0, max_value=20)),
)
def test_prop_dedupe_terms_invariants(terms, excludes, limit):
    ex_low = {e.lower() for e in excludes}
    out = _dedupe_terms(terms, exclude_lower=ex_low, limit=limit)
    assert len({t.lower() for t in out}) == len(out)
    assert all(t.lower() not in ex_low for t in out)
    if limit is not None:
        assert len(out) <= limit


@given(raw=st.text(max_size=200))
def test_prop_parse_xprop_window_info_totality(raw):
    classes, title, pid = parse_xprop_window_info(raw)
    assert isinstance(classes, list) and isinstance(title, str)
    assert pid is None or isinstance(pid, int)


@given(offset=st.floats(min_value=10.0, max_value=1e6, allow_nan=False, allow_infinity=False))
def test_prop_context_cache_rejects_future_timestamps(offset):
    with tempfile.TemporaryDirectory() as tmp:
        sd = Path(tmp)
        (sd / "context_cache.json").write_text(json.dumps({"ts": time.time() + offset, "terms": ["StaleFuture"]}))
        terms = _load_or_refresh_ambient_terms(
            {"context": {"cache_ttl_sec": 120, "harvest_workspaces": False, "harvest_sessions": False}},
            state_dir=sd,
        )
        assert "StaleFuture" not in terms


# --- vision.py properties ---

@given(
    x=st.integers(-5000, 5000), y=st.integers(-5000, 5000),
    w=st.integers(-2000, 5000), h=st.integers(-2000, 5000),
    sw=st.integers(-100, 4096), sh=st.integers(-100, 4096),
)
def test_prop_clamp_geometry_universal_bounds(x, y, w, h, sw, sh):
    res = clamp_geometry(x, y, w, h, sw, sh)
    if res is not None:
        x0, y0, cw, ch = res
        assert 0 <= x0 and 0 <= y0
        assert x0 + cw <= sw and y0 + ch <= sh
        assert cw >= 16 and ch >= 16
        assert cw % 2 == 0 and ch % 2 == 0


@given(x=st.integers(-1000, 4000), y=st.integers(-1000, 4000), w=st.integers(1, 4000), h=st.integers(1, 4000))
def test_prop_parse_window_geometry_roundtrip(x, y, w, h):
    out = f"WINDOW=1\nX={x}\nY={y}\nWIDTH={w}\nHEIGHT={h}\n"
    assert parse_window_geometry(out) == (x, y, w, h)


@given(
    pat=st.sampled_from(DEFAULT_SENSITIVE_PATTERNS),
    zw_pos=st.integers(0, 10),
    extra=st.lists(st.text(max_size=10), max_size=5),
)
def test_prop_is_sensitive_window_non_bypassable_and_zero_width_safe(pat, zw_pos, extra):
    idx = min(zw_pos, len(pat))
    obfuscated = pat[:idx] + "\u200b" + pat[idx:]
    assert is_sensitive_window("App", f"My {obfuscated.upper()} window", patterns=[]) is not None
    assert is_sensitive_window("App", f"My {obfuscated} window", patterns=extra) is not None
    # Cross-field non-contamination: splitting "private browsing" across app & title must not false-match.
    assert is_sensitive_window("private", "browsing notes") is None


# --- injector.py properties ---

@given(raw=st.text(max_size=150))
def test_prop_parse_xprop_wm_class_totality(raw):
    res = parse_xprop_wm_class(raw)
    assert all(isinstance(s, str) and s.strip() == s and len(s) > 0 for s in res)


@given(classes=st.lists(st.one_of(st.sampled_from(sorted(TERMINAL_CLASSES)), ALPHA_WORD), max_size=5))
def test_prop_paste_shortcut_exact_terminal_partition(classes):
    has_term = any(c.strip().lower() in TERMINAL_CLASSES for c in classes)
    assert paste_shortcut_for_class(classes) == ("ctrl+shift+v" if has_term else "ctrl+v")


# --- recorder.py properties ---

@given(garbage=st.text(max_size=120).filter(lambda s: not s.strip().startswith("{")))
def test_prop_read_state_corrupt_recovers_and_unlinks(garbage):
    with tempfile.TemporaryDirectory() as tmp:
        sp = Path(tmp) / "state.json"
        sp.write_text(garbage, encoding="utf-8")
        assert read_state(sp) is None
        assert not sp.exists()


@given(skew_back=st.floats(min_value=1.0, max_value=3600.0, allow_nan=False, allow_infinity=False))
def test_prop_stop_recording_immune_to_wall_clock_rollback(skew_back):
    with tempfile.TemporaryDirectory() as tmp:
        sp, af, last = Path(tmp) / "state.json", Path(tmp) / "rec.wav", Path(tmp) / "last.wav"
        af.write_bytes(b"RIFF" + b"\x00" * 200)
        # Real monotonic duration is 2.0s, even though wall clock jumped backward by skew_back!
        sp.write_text(json.dumps({
            "pid": 9999999, "audio_path": str(af),
            "started_at": time.time() + skew_back,
            "started_mono": time.monotonic() - 2.0,
        }))
        with patch("voice_dictation.recorder._is_pid_alive", return_value=False):
            out, dur = stop_recording(state_path=sp, last_audio_path=last, min_duration_sec=0.4)
            assert out == last and last.is_file() and dur >= 1.9


# --- transcriber.py properties ---

@given(n=st.integers(min_value=-1000, max_value=-1))
def test_prop_pb_varint_rejects_negative(n):
    with pytest.raises(ValueError):
        _pb_varint(n)


@given(
    pcm=st.binary(min_size=0, max_size=256),
    sr=st.sampled_from([8000, 16000, 44100, 48000]),
    ch=st.integers(1, 2),
    phrases=st.lists(st.text(alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ", min_size=1, max_size=24).filter(lambda s: s.strip()), min_size=1, max_size=5),
)
def test_prop_riva_protobuf_roundtrip(pcm, sr, ch, phrases):
    req = _encode_riva_recognize_request(pcm, sample_rate=sr, channels=ch, language="id")
    assert pcm in req
    def _ld(fnum: int, data: bytes) -> bytes:
        return _pb_varint((fnum << 3) | 2) + _pb_varint(len(data)) + data
    wire = b"".join(_ld(1, _ld(1, _ld(1, p.encode("utf-8")))) for p in phrases)
    assert _decode_riva_recognize_response(wire) == " ".join(p.strip() for p in phrases)


@given(raw=st.one_of(st.binary(max_size=256), st.just(b"\x80" * 500), st.just(b"\x0a\xff\xff\xff\xff\x7f")))
def test_prop_decode_riva_response_total_on_arbitrary_bytes(raw):
    res = _decode_riva_recognize_response(raw)
    assert isinstance(res, str)


@given(text=st.text(max_size=120))
def test_prop_clean_output_idempotency(text):
    once = _clean_output(text)
    assert _clean_output(once) == once


@given(prefix=ALPHA_WORD, wrong=ALPHA_WORD, right=ALPHA_WORD)
def test_prop_is_safe_vision_edit_allows_single_proper_noun_fix(prefix, wrong, right):
    if wrong in _NEGATIONS or right in _NEGATIONS:
        return
    assert _is_safe_vision_edit(f"{prefix} {wrong}", f"{prefix} {right}") is True
    assert _is_safe_vision_edit(f"{prefix} {wrong}", "") is False


@given(
    phrase=st.sampled_from(["terima kasih telah menonton", "thank you for watching", "please subscribe"]),
    punct=st.sampled_from(["", "!", ".", "?!", " ... "]),
)
def test_prop_whisper_hallucination_invariance_and_non_substring(phrase, punct):
    assert is_whisper_hallucination(phrase.upper() + punct) is True
    assert is_whisper_hallucination(f"{phrase} proyek NeuralKats hari ini") is False


@given(glossary=st.lists(ALPHA_WORD, min_size=1, max_size=6), mode=st.sampled_from(["natural_clean", "verbatim"]))
def test_prop_build_prompt_includes_all_terms_and_strict_rule(glossary, mode):
    p = build_prompt(glossary, mode=mode, context_hint="Workspace: katsyaa")
    for term in glossary:
        assert term in p
    assert "ONLY" in p and "never copy unspoken text" in p


@given(mask=st.lists(st.booleans(), min_size=1, max_size=5))
def test_prop_failover_chain_picks_first_healthy_or_aggregates(mask):
    names = [f"p{i}" for i in range(len(mask))]
    cfg = {"provider_chain": names}
    def fake_with_provider(prov, *a, **kw):
        idx = int(prov[1:])
        if mask[idx]:
            return TranscriptResult(f"ok-{prov}", prov, "m", 0.1)
        raise TranscriptionError(f"fail-{prov}")
    with patch("voice_dictation.transcriber.transcribe_with_provider", side_effect=fake_with_provider):
        if any(mask):
            res = transcribe_audio(Path("a.wav"), [], cfg)
            assert res.provider == f"p{mask.index(True)}"
        else:
            with pytest.raises(TranscriptionError) as ei:
                transcribe_audio(Path("a.wav"), [], cfg)
            for nm in names:
                assert nm in str(ei.value)


# --- learner.py properties ---

@given(sw1=st.sampled_from(sorted(_STOPWORDS)), sw2=st.sampled_from(sorted(_STOPWORDS)), right=ALPHA_WORD)
def test_prop_is_safe_correction_key_blocks_all_stopwords(sw1, sw2, right):
    assert is_safe_correction_key(sw1, right) is False
    assert is_safe_correction_key(f"{sw1} {sw2}", right) is False
    assert is_safe_correction_key("12345", right) is False
    assert is_safe_correction_key("abc", right) is False


@given(
    raw_terms=st.lists(ALPHA_WORD, max_size=10),
    raw_corrs=st.lists(st.tuples(ALPHA_WORD, ALPHA_WORD), max_size=8),
    existing_g=st.lists(ALPHA_WORD, max_size=5),
)
def test_prop_filter_safe_suggestions_disjointness_and_safety(raw_terms, raw_corrs, existing_g):
    corrs_in = [CorrectionSuggestion(w, r) for w, r in raw_corrs]
    terms, corrs = filter_safe_suggestions(raw_terms, corrs_in, existing_glossary=existing_g, existing_corrections={})
    term_lows = {t.lower() for t in terms}
    wrong_lows = {c.wrong.lower() for c in corrs}
    assert term_lows.isdisjoint(wrong_lows)
    assert term_lows.isdisjoint({g.lower() for g in existing_g})
    assert all(is_safe_correction_key(c.wrong, c.right) for c in corrs)


@settings(max_examples=40)
@given(
    lines=st.lists(
        st.one_of(
            st.builds(lambda t: json.dumps({"text": t}), st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", min_size=1, max_size=40).filter(lambda s: s.strip())),
            st.just("not-valid-json"),
            st.just('{"text": "   "}'),
            st.just(""),
        ),
        max_size=60,
    ),
    limit=st.integers(min_value=1, max_value=25),
)
def test_prop_read_history_tail_exact_equivalence_with_full_scan(lines, limit):
    with tempfile.TemporaryDirectory() as tmp:
        sd = Path(tmp)
        (sd / "history.jsonl").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        full = read_history(state_dir=sd, limit=0)
        tail = read_history(state_dir=sd, limit=limit)
        assert tail == full[-limit:]
