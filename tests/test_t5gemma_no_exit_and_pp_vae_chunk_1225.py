"""Card rm-fe80aa70bda4 (hs-p1-t5gemma-no-exit-and-vae-chunk-1225).

A. sa3-t5gemma-enc.h must not kill the whole engine process with exit(1) when
   ggml_backend_sched_alloc_graph fails (an OOM on one text-encode request took
   down ace-server and every queued job). sa3_t5gemma_forward now returns bool,
   frees its graph context on the failure path, and every caller checks it.

B. POST /pp-vae-reencode hard-coded vae_chunk=1024 / vae_overlap=64 and ignored
   both the server's --vae-chunk and any per-request value, so a low-VRAM box
   that started the server with a small chunk still OOMed here. The handler now
   inherits g_synth_params and honours a ?vae_chunk= / ?vae_overlap= override.

Source-contract tests (the engine build needs CUDA + real weights to exercise
these paths at runtime).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENC = ROOT / "engine" / "src" / "sa3-t5gemma-enc.h"
REFINE = ROOT / "engine" / "src" / "sa3-refine.h"
TRAIN_DATA = ROOT / "engine" / "src" / "train" / "sa3-train-data.h"
TRAIN_RUN = ROOT / "engine" / "src" / "train" / "sa3-train-run.h"
GGML_TEST = ROOT / "engine" / "tools" / "sa3-ggml-test.cpp"
SERVER = ROOT / "engine" / "tools" / "hot-step-server.cpp"


def _strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def _func_body(src: str, signature_regex: str) -> str:
    m = re.search(signature_regex, src)
    assert m, f"signature not found: {signature_regex}"
    i = src.index("{", m.end() - 1 if src[m.end() - 1] == "{" else m.end())
    depth = 0
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[i : j + 1]
    raise AssertionError("unbalanced braces")


# ---------------------------------------------------------------- A: no exit(1)

def test_t5gemma_header_has_no_process_exit():
    code = _strip_comments(ENC.read_text(encoding="utf-8"))
    n = len(re.findall(r"\bexit\s*\(", code)) + len(re.findall(r"\babort\s*\(", code))
    print(f"exit/abort calls in sa3-t5gemma-enc.h: {n}")
    assert n == 0


def test_t5gemma_forward_returns_bool_and_cleans_up_on_alloc_failure():
    code = _strip_comments(ENC.read_text(encoding="utf-8"))
    assert re.search(r"static\s+bool\s+sa3_t5gemma_forward\s*\(", code), "forward must return bool"
    body = _func_body(code, r"static\s+\w+\s+sa3_t5gemma_forward\s*\([^)]*\)\s*\{")
    branch = _func_body(body, r"if\s*\(\s*!\s*ggml_backend_sched_alloc_graph\s*\([^)]*\)\s*\)\s*\{")
    print(f"alloc-failure branch: {' '.join(branch.split())}")
    assert "ggml_free(ctx)" in branch, "graph context leaks on the failure path"
    # A failed reserve leaves ggml's gallocr holding stale tensor assignments
    # with a NULL buffer; sched_reset does not clear them and the NEXT text
    # encode dereferences it (0xC0000005). The scheduler must be rebuilt.
    freed = "ggml_backend_sched_free(m->sched)" in branch
    rebuilt = re.search(r"m->sched\s*=\s*backend_sched_new\s*\(", branch) is not None
    print(f"sched freed={freed} rebuilt={rebuilt}")
    assert freed and rebuilt, "scheduler not rebuilt after failed alloc; next request reuses stale gallocr state"
    assert re.search(r"return\s+false\s*;", branch)
    # happy path reports success
    assert re.search(r"return\s+true\s*;\s*\}\s*$", body), "forward must end with return true"


def test_every_t5gemma_forward_caller_checks_result():
    refine = _strip_comments(REFINE.read_text(encoding="utf-8"))
    te = _func_body(refine, r"bool\s+text_encode\s*\([^)]*\)\s*override\s*\{")
    assert re.search(r"(return|if\s*\(\s*!)\s*sa3_t5gemma_forward\s*\(", te), "sa3-refine text_encode ignores failure"

    data = _strip_comments(TRAIN_DATA.read_text(encoding="utf-8"))
    assert re.search(r"static\s+bool\s+sa3t_text_encode\s*\(", data), "sa3t_text_encode must return bool"
    ste = _func_body(data, r"static\s+\w+\s+sa3t_text_encode\s*\([^)]*\)\s*\{")
    assert re.search(r"if\s*\(\s*!\s*sa3_t5gemma_forward\s*\(", ste)

    run = _strip_comments(TRAIN_RUN.read_text(encoding="utf-8"))
    calls = re.findall(r"[^\n]*sa3t_text_encode\s*\([^\n]*", run)
    unchecked = [c.strip() for c in calls if not re.search(r"(if\s*\(\s*!|=)\s*sa3t_text_encode", c)]
    print(f"sa3t_text_encode calls: {len(calls)}, unchecked: {len(unchecked)}")
    assert len(calls) >= 2 and not unchecked, unchecked

    tool = _strip_comments(GGML_TEST.read_text(encoding="utf-8"))
    calls = re.findall(r"[^\n]*sa3_t5gemma_forward\s*\([^\n]*", tool)
    unchecked = [c.strip() for c in calls if not re.search(r"(if\s*\(\s*!|=)\s*sa3_t5gemma_forward", c)]
    assert calls and not unchecked, unchecked


# ------------------------------------------------- B: dynamic vae_chunk on PP-VAE

def _pp_vae_handler() -> str:
    src = SERVER.read_text(encoding="utf-8")
    start = src.index('svr.Post("/pp-vae-reencode"')
    nxt = re.search(r"\n\s*svr\.(Post|Get|Put|Delete)\(", src[start + 10 :])
    return _strip_comments(src[start : start + 10 + (nxt.start() if nxt else len(src))])


def test_pp_vae_reencode_vae_chunk_is_not_hard_coded():
    h = _pp_vae_handler()
    hard = re.findall(r"int\s+vae_chunk\s*=\s*\d+\s*;", h) + re.findall(r"int\s+vae_overlap\s*=\s*\d+\s*;", h)
    print(f"hard-coded vae tiling literals in /pp-vae-reencode: {len(hard)} {hard}")
    assert not hard
    assert "g_synth_params.vae_chunk" in h, "must inherit server --vae-chunk"
    assert "g_synth_params.vae_overlap" in h, "must inherit server --vae-overlap"


def test_pp_vae_reencode_honours_request_vae_chunk():
    h = _pp_vae_handler()
    assert 'req.has_param("vae_chunk")' in h
    assert 'req.has_param("vae_overlap")' in h
    # overlap must stay below half the chunk or tiled encode/decode has no core region
    assert re.search(r"vae_overlap\s*\*\s*2\s*>=\s*vae_chunk|2\s*\*\s*vae_overlap\s*>=\s*vae_chunk", h), "no overlap/chunk sanity clamp"
    # the chosen tiling is logged so a user can see which chunk ran
    assert re.search(r'fprintf\([^;]*chunk=%d[^;]*vae_chunk', h, flags=re.S)
