"""pytest wrapper for the Refined register gate node test (cover vocal 12st audit Item 2).

  python -I -m pytest tests/test_yue2_sheet_register_gate_1224.py

Auto-CI collects only python test_*.py files, so a server/*.test.ts change alone reads
ZERO_TESTS_COLLECTED. This runs server/src/services/training/yue2Sheet.test.ts under
`node --import tsx --test` (TAP reporter) and asserts real counts:

- the gate test ('Refined register gate ...') runs at least once and passes: on master
  buildYue2SheetArgs never emits --octave-register-gate, so it fails there;
- the whole yue2Sheet.test.ts file has zero failures and a non-zero pass count.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER_DIR = os.path.join(REPO_ROOT, "server")
TEST_FILE = "src/services/training/yue2Sheet.test.ts"
GATE_PATTERN = "Refined register gate"
NODE_EXE = shutil.which("node") or "node"


def _find_main_server_node_modules():
    """In a git worktree without server/node_modules, locate the main repo's server/node_modules."""
    git = shutil.which("git")
    if not git:
        print("node_modules link: git not on PATH, not linking", file=sys.stderr)
        return None
    res = subprocess.run(
        [git, "rev-parse", "--git-common-dir"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=5, check=False,
    )
    common_dir = res.stdout.strip() if res.returncode == 0 else ""
    if not common_dir:
        print(f"node_modules link: git rev-parse rc={res.returncode}, not linking", file=sys.stderr)
        return None
    if not os.path.isabs(common_dir):
        common_dir = os.path.abspath(os.path.join(REPO_ROOT, common_dir))
    candidate = os.path.normpath(os.path.join(os.path.dirname(common_dir), "server", "node_modules"))
    return candidate if os.path.isdir(candidate) else None


@pytest.fixture(scope="module", autouse=True)
def _ensure_server_node_modules():
    """Link the main repo's server/node_modules into a fresh worktree (auto-CI) for the run."""
    local_nm = os.path.normpath(os.path.join(SERVER_DIR, "node_modules"))
    if os.path.exists(local_nm):
        yield
        return
    main_nm = _find_main_server_node_modules()
    if not main_nm:
        yield
        return
    created = False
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


def _run_node_test(name_pattern=None):
    """-> (pass, fail, output) from the TAP summary of one node --test run."""
    cmd = [NODE_EXE, "--import", "tsx", "--test", "--test-force-exit", "--test-reporter=tap"]
    if name_pattern:
        cmd += ["--test-name-pattern", name_pattern]
    cmd.append(TEST_FILE)
    res = subprocess.run(cmd, cwd=SERVER_DIR, capture_output=True, text=True,
                         encoding="utf-8", errors="replace", timeout=300)
    out = (res.stdout or "") + "\n" + (res.stderr or "")
    p = re.search(r"^# pass (\d+)", out, re.M)
    f = re.search(r"^# fail (\d+)", out, re.M)
    assert p and f, "no TAP summary from node --test (rc=%s):\n%s" % (res.returncode, out[-3000:])
    return int(p.group(1)), int(f.group(1)), out


def test_refined_register_gate_node_test_passes():
    passed, failed, out = _run_node_test(GATE_PATTERN)
    print("gate test: pass=%d fail=%d" % (passed, failed))
    assert passed >= 1, "the register gate test did not run (pattern matched nothing):\n" + out[-3000:]
    assert failed == 0, "register gate test failed:\n" + out[-3000:]


def test_yue2_sheet_test_file_all_pass():
    passed, failed, out = _run_node_test()
    print("yue2Sheet.test.ts: pass=%d fail=%d" % (passed, failed))
    assert passed >= 10, "expected the full yue2Sheet suite to run, got pass=%d:\n%s" % (passed, out[-3000:])
    assert failed == 0, "yue2Sheet.test.ts has failures:\n" + out[-3000:]
