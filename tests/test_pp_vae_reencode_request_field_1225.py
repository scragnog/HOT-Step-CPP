"""pp_vae_reencode request field must be honest (card hs-pp-vae-reencode-request-field-honest-1225).

Dead-control audit finding: engine/src/request.cpp parses and echoes
pp_vae_reencode, but ops_pp_vae_reencode had no caller on the generation path,
so API callers sending pp_vae_reencode:true got un-reencoded audio with no
warning.

Contract checked here (CPU-only, source level; no models, no GPU):
  1. ace_synth_job_run_vae (the single VAE phase of every /synth generation,
     reached via synth_batch_run) calls ops_pp_vae_reencode when
     rr.pp_vae_reencode is true.
  2. With no PP-VAE model loaded it fails the job (returns -1) with a log line
     naming the field, never a silent ignore.
  3. POST /synth rejects pp_vae_reencode:true with a 400 naming the field when
     the registry has no PP-VAE model, before a job is created.
  4. ops_pp_vae_reencode no longer returns 0 ("skipping") when its encoder or
     decoder cannot be loaded.
  5. Guard: the separate /pp-vae-reencode endpoint the UI uses is unchanged
     from master.

Set HS_SRC_REF=<git ref> to read the sources from that ref instead of the
working tree (used for the fail-first run against master).
"""
import os
import re
import subprocess
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.environ.get("HS_SRC_REF", "").strip()


def read_src(rel, ref=None):
    ref = REF if ref is None else ref
    if ref:
        return subprocess.run(
            ["git", "-C", ROOT, "show", f"{ref}:{rel}"],
            check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def func_body(src, signature_regex):
    """Return the brace-balanced body of the first function matching signature_regex."""
    m = re.search(signature_regex, src)
    if not m:
        return ""
    i = src.index("{", m.end())
    depth = 0
    for j in range(i, len(src)):
        c = src[j]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[i:j + 1]
    return ""


def endpoint_block(src):
    """The svr.Post("/pp-vae-reencode", ...) registration up to its closing '}));'."""
    start = src.find('svr.Post("/pp-vae-reencode"')
    if start < 0:
        return ""
    end = src.find("}));", start)
    return src[start:end + 4]


class PpVaeReencodeRequestField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.synth = read_src("engine/src/pipeline-synth.cpp")
        cls.ops = read_src("engine/src/pipeline-synth-ops.cpp")
        cls.server = read_src("engine/tools/hot-step-server.cpp")
        cls.run_vae = func_body(cls.synth, r"int\s+ace_synth_job_run_vae\s*\(")
        cls.handle_synth = func_body(cls.server, r"static\s+void\s+handle_synth\s*\(")
        cls.op = func_body(cls.ops, r"int\s+ops_pp_vae_reencode\s*\(")
        print(f"\n[src] ref={REF or 'worktree'} run_vae={len(cls.run_vae)}B "
              f"handle_synth={len(cls.handle_synth)}B op={len(cls.op)}B")

    def test_1_generation_path_calls_op_when_field_true(self):
        self.assertTrue(self.run_vae, "ace_synth_job_run_vae not found")
        calls = len(re.findall(r"\bops_pp_vae_reencode\s*\(", self.run_vae))
        gated = "rr.pp_vae_reencode" in self.run_vae
        print(f"[1] ops_pp_vae_reencode calls in run_vae={calls} gated_on_field={gated}")
        self.assertGreaterEqual(calls, 1)
        self.assertTrue(gated)

    def test_2_missing_pp_vae_fails_job_naming_field(self):
        m = re.search(r"if\s*\(\s*!\s*ctx->have_pp_vae\s*\)\s*\{(.*?)\}", self.run_vae, re.S)
        branch = m.group(1) if m else ""
        names = "pp_vae_reencode" in branch
        fails = re.search(r"return\s+-1\s*;", branch) is not None
        print(f"[2] have_pp_vae branch found={bool(m)} names_field={names} returns_-1={fails}")
        self.assertTrue(m)
        self.assertTrue(names)
        self.assertTrue(fails)

    def test_3_synth_rejects_field_without_pp_vae_model(self):
        self.assertTrue(self.handle_synth, "handle_synth not found")
        m = re.search(
            r"pp_vae_reencode\s*&&\s*g_registry\.pp_vae\.empty\(\)\s*\)\s*\{\s*"
            r"json_error\(\s*res\s*,\s*(\d+)\s*,\s*\"([^\"]*)\"",
            self.handle_synth)
        status = int(m.group(1)) if m else 0
        msg = m.group(2) if m else ""
        pos_check = m.start() if m else -1
        pos_job = self.handle_synth.find("job_create()")
        print(f"[3] status={status} msg={msg!r} check_at={pos_check} job_create_at={pos_job}")
        self.assertEqual(status, 400)
        self.assertIn("pp_vae_reencode", msg)
        self.assertTrue(0 <= pos_check < pos_job, "check must run before the job is created")

    def test_4_op_does_not_silently_skip(self):
        self.assertTrue(self.op, "ops_pp_vae_reencode not found")
        silent = 0
        for model in ("enc_ggml", "dec_ggml"):
            m = re.search(r"if\s*\(\s*!\s*%s\s*\)\s*\{(.*?)\}" % model, self.op, re.S)
            if not m or re.search(r"return\s+0\s*;", m.group(1)):
                silent += 1
        print(f"[4] unavailable-model branches returning 0 (silent skip)={silent} of 2")
        self.assertEqual(silent, 0)

    def test_5_guard_ui_endpoint_unchanged(self):
        here = endpoint_block(self.server)
        try:
            base = endpoint_block(read_src("engine/tools/hot-step-server.cpp", ref="upstream/master"))
        except subprocess.CalledProcessError:
            base = endpoint_block(read_src("engine/tools/hot-step-server.cpp", ref="master"))
        print(f"[5] /pp-vae-reencode block len here={len(here)} base={len(base)} equal={here == base}")
        self.assertTrue(here)
        self.assertEqual(here, base)


if __name__ == "__main__":
    unittest.main(verbosity=2)
