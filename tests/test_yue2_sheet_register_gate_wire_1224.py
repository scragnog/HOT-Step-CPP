"""Live-entrypoint pytest for the Refined register gate wire (card hs-cover-vocal-or-sweep-fix-2-1224-wire).

  python -I -m pytest tests/test_yue2_sheet_register_gate_wire_1224.py

Runs server/src/routes/preferences.registerGate.test.ts under `node --import tsx --test`.
That test mounts the real /api/preferences router on a fresh DATA_DIR database, saves the
transcriber choice with PUT /settings/sheet-transcriber, and checks the args the AR sheet
stage (yue2ArTrainRunner, `refined` unset) builds from the stored choice. On master the
schema strips registerGate and the source never returns it, so the gate cases fail there.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_DIR = os.path.join(REPO_ROOT, "server")
TEST_FILE = "src/routes/preferences.registerGate.test.ts"
NODE_EXE = shutil.which("node") or "node"
EXPECTED_TESTS = 4


def _main_server_node_modules():
    git = shutil.which("git")
    if not git:
        print("node_modules link: git not on PATH, not linking", file=sys.stderr)
        return None
    res = subprocess.run([git, "rev-parse", "--git-common-dir"], cwd=REPO_ROOT,
                         capture_output=True, text=True, timeout=5, check=False)
    common = res.stdout.strip() if res.returncode == 0 else ""
    if not common:
        print(f"node_modules link: git rev-parse rc={res.returncode}, not linking", file=sys.stderr)
        return None
    if not os.path.isabs(common):
        common = os.path.abspath(os.path.join(REPO_ROOT, common))
    cand = os.path.normpath(os.path.join(os.path.dirname(common), "server", "node_modules"))
    return cand if os.path.isdir(cand) else None


@pytest.fixture(scope="module", autouse=True)
def _ensure_server_node_modules():
    """Link the main repo's server/node_modules into a fresh worktree (auto-CI) for the run."""
    local_nm = os.path.normpath(os.path.join(SERVER_DIR, "node_modules"))
    main_nm = None if os.path.exists(local_nm) else _main_server_node_modules()
    created = False
    if main_nm:
        try:
            if os.name == "nt":
                subprocess.run(["cmd", "/c", "mklink", "/J", local_nm, main_nm],
                               capture_output=True, text=True, check=True)
            else:
                os.symlink(main_nm, local_nm, target_is_directory=True)
            created = True
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"node_modules link: could not link {local_nm} -> {main_nm}: {exc}", file=sys.stderr)
            created = False
    try:
        yield
    finally:
        if created:
            try:
                if os.name == "nt":
                    os.rmdir(local_nm)
                else:
                    os.unlink(local_nm)
            except OSError as exc:
                print(f"node_modules link: could not remove {local_nm}: {exc}", file=sys.stderr)


def test_register_gate_wire_route_to_sheet_stage():
    cmd = [NODE_EXE, "--import", "tsx", "--test", "--test-force-exit", "--test-reporter=tap", TEST_FILE]
    res = subprocess.run(cmd, cwd=SERVER_DIR, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=300)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    p = re.search(r"^# pass (\d+)", out, re.M)
    f = re.search(r"^# fail (\d+)", out, re.M)
    assert p and f, "no TAP summary from node --test (rc=%s):\n%s" % (res.returncode, out[-3000:])
    passed, failed = int(p.group(1)), int(f.group(1))
    print("preferences.registerGate.test.ts: pass=%d fail=%d" % (passed, failed))
    assert failed == 0, "register gate wire failed:\n" + out[-4000:]
    assert passed == EXPECTED_TESTS, "expected %d tests, got pass=%d:\n%s" % (EXPECTED_TESTS, passed, out[-3000:])
