"""25 Hz Slice 1 source guard: the LM token budget and KV length follow the LM config.

Four sites in engine/src/pipeline-lm.cpp hardcoded `(int)(duration * 5) + 100`
(5 Hz codes), and qw3lm_load in engine/src/qwen3-lm.h overwrote the config's
max_seq_len with the engine's requested 8192. A 25 Hz LM needs 25 codes/s and a
bigger KV cache. The numeric behaviour lives in the C++ test
engine/tests/test-lm-code-rate-budget.cpp; this guard keeps the four sites and
the loader from regressing to hardcoded 5 Hz. Runs on CPU with no build.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "engine" / "src"

HARDCODED_5HZ = re.compile(r"\(\s*int\s*\)\s*\(\s*\w+(?:\.|->)duration\s*\*\s*5\s*\)\s*\+\s*100")


def _read(name):
    return (SRC / name).read_text(encoding="utf-8")


def test_no_hardcoded_5hz_budget_in_pipeline_lm():
    hits = [m.group(0) for m in HARDCODED_5HZ.finditer(_read("pipeline-lm.cpp"))]
    print(f"hardcoded 5 Hz budget sites in pipeline-lm.cpp: {len(hits)} (want 0)")
    assert len(hits) == 0, hits


def test_all_four_budget_sites_use_the_helper():
    n = _read("pipeline-lm.cpp").count("lm_duration_token_budget(")
    print(f"lm_duration_token_budget calls in pipeline-lm.cpp: {n} (want >= 4)")
    assert n >= 4


def test_budget_sites_read_the_model_rate():
    src = _read("pipeline-lm.cpp")
    n = len(re.findall(r"(?:->|\.)cfg\.audio_code_hz", src))
    print(f"cfg.audio_code_hz reads in pipeline-lm.cpp: {n} (want >= 4)")
    assert n >= 4


def test_config_has_audio_code_hz_with_5hz_default():
    src = _read("config-json.h")
    m = re.search(r"int\s+audio_code_hz\s*=\s*(\d+)\s*;", src)
    print(f"Qwen3LMConfig.audio_code_hz default: {m.group(1) if m else None} (want 5)")
    assert m and m.group(1) == "5"


def test_loader_does_not_blindly_overwrite_max_seq():
    src = _read("qwen3-lm.h")
    body = src[src.index("static bool qw3lm_load("):]
    body = body[: body.index("const Qwen3LMConfig & c = m->cfg;")]
    blind = re.search(r"if\s*\(\s*max_seq_len\s*>\s*0\s*\)\s*\{\s*m->cfg\.max_seq_len\s*=\s*max_seq_len\s*;", body)
    print(f"qw3lm_load blind max_seq overwrite: {bool(blind)} (want False); "
          f"uses lm_effective_max_seq: {'lm_effective_max_seq(' in body} (want True)")
    assert not blind
    assert "lm_effective_max_seq(" in body


def test_gguf_config_reads_code_rate():
    src = _read("qwen3-lm.h")
    keys = [k for k in ("audio_code_hz", "max_position_embeddings") if f'"{k}"' in src]
    print(f"GGUF config keys read in qwen3-lm.h: {keys} (want both)")
    assert len(keys) == 2
