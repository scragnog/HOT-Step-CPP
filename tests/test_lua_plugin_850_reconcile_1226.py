"""Source contract for the #850 Lua-plugin conflict reconcile (card hs-lua-plugin-850-conflict-reconcile-1226).

Two branches both rewrote lua_call_solver_step's error path:
  - b2/rm-bd47b5b90517 (a1fe39362): Lua errors are logged through lua_error_message(), never lua_tostring(),
    so a nil/table/boolean error object no longer prints "(null)";
  - b2/hs-dopri5-status-sampler-log-1225: dopri5.lua returns (status, substeps), lua_call_solver_step reads
    them into SolverState.dopri5_status / dopri5_substeps, and both samplers summarise them once per
    generation through SolverStatusLog.
The reconcile (c5e45bfb8) must keep BOTH. These checks read the shipped sources, so they run anywhere
pytest runs (no LuaJIT lib or compiler needed). The behavioural C++ self-checks live in
engine/tests/test-lua-dopri5-status.cpp, test-lua-dopri5-sampler-log.cpp and test-lua-solver-error-stress.cpp.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "engine"
LUA_PLUGIN_H = ENGINE / "src" / "lua-plugin.h"
SOLVER_IFACE_H = ENGINE / "src" / "solvers" / "solver-interface.h"
SAMPLERS = (ENGINE / "src" / "hot-step-sampler.h", ENGINE / "src" / "hot-step-sampler-trt.h")
DOPRI5_LUA = ENGINE / "plugins" / "solvers" / "dopri5.lua"
CPP_SELF_CHECKS = (
    ENGINE / "tests" / "test-lua-dopri5-status.cpp",
    ENGINE / "tests" / "test-lua-dopri5-sampler-log.cpp",
    ENGINE / "tests" / "test-lua-solver-error-stress.cpp",
)
RECONCILED = (LUA_PLUGIN_H, SOLVER_IFACE_H, *SAMPLERS, DOPRI5_LUA)


def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="replace")


def _func_body(src: str, signature_rx: str) -> str:
    """Brace-matched body of the first function whose header matches signature_rx."""
    m = re.search(signature_rx, src)
    assert m, f"function matching {signature_rx!r} not found"
    body_open = re.compile(r"\)\s*\{").search(src, m.end())   # skip default args such as `= LuaModelContext{}`
    assert body_open, f"no body after {signature_rx!r}"
    i = body_open.end() - 1
    depth = 0
    for j in range(i, len(src)):
        if src[j] == "{":
            depth += 1
        elif src[j] == "}":
            depth -= 1
            if depth == 0:
                return src[i:j + 1]
    raise AssertionError(f"unbalanced braces after {signature_rx!r}")


def _solver_step_body() -> str:
    return _func_body(_read(LUA_PLUGIN_H), r"static\s+void\s+lua_call_solver_step\s*\(")


def test_no_conflict_markers_left_in_reconciled_files():
    rx = re.compile(r"^(<{7}|={7}|>{7})(\s|$)", re.M)
    hits = {p.name: len(rx.findall(_read(p))) for p in RECONCILED}
    print("conflict markers per file:", hits)
    assert sum(hits.values()) == 0, hits


def test_error_logs_never_use_lua_tostring():
    # a1fe39362 side: every "[Plugins] ERROR ... %s" fed by the Lua stack goes through lua_error_message().
    src = _read(LUA_PLUGIN_H)
    raw = re.findall(r"ERROR[^;]*?lua_tostring\s*\(\s*L\s*,\s*-1\s*\)", src, re.S)
    clean = re.findall(r"ERROR[^;]*?lua_error_message\s*\(\s*L\s*,\s*-1\s*\)", src, re.S)
    print(f"ERROR logs via lua_tostring={len(raw)} via lua_error_message={len(clean)}")
    assert "static std::string lua_error_message(lua_State * L, int idx)" in src
    assert len(raw) == 0, raw
    assert len(clean) >= 4, clean  # host prelude, plugin load, solver step(), full-loop sample()


def test_solver_step_error_path_keeps_both_sides():
    body = _solver_step_body()
    # dopri5 side: both pcall branches ask for 2 results (status, substeps).
    pcalls = re.findall(r"lua_pcall\s*\(\s*L\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*0\s*\)", body)
    print("solver step pcalls (nargs, nresults):", pcalls)
    assert sorted(pcalls) == [("5", "2"), ("7", "2")], pcalls
    # error-message side: the failure is logged through lua_error_message, the error object popped, then return
    # BEFORE the optional returns are read (an error leaves 1 value on the stack, not 2).
    err = re.search(r"if\s*\(\s*!ok\s*\)\s*\{(.*?)\n    \}", body, re.S)
    assert err, "no single `if (!ok)` error block in lua_call_solver_step"
    eb = err.group(1)
    assert "lua_error_message(L, -1)" in eb and "lua_tostring" not in eb, eb
    assert re.search(r"lua_pop\s*\(\s*L\s*,\s*1\s*\)\s*;\s*return\s*;", eb), eb
    assert body.index("if (!ok)") < body.index("state.dopri5_status = (int) lua_tointeger(L, -2)")
    assert re.search(r"lua_pop\s*\(\s*L\s*,\s*2\s*\)", body), "returns not popped on success"


def test_solver_step_resets_status_before_early_return():
    body = _solver_step_body()
    reset = [body.find("state.dopri5_status   = 0;"), body.find("state.dopri5_substeps = 0;")]
    early = body.find("if (!L) return;")
    print("reset offsets", reset, "early-return offset", early)
    assert min(reset) >= 0 and early >= 0 and max(reset) < early


def test_solver_state_carries_status_fields():
    src = _read(SOLVER_IFACE_H)
    assert re.search(r"int\s+dopri5_status\s*=\s*0\s*;", src)
    assert re.search(r"int\s+dopri5_substeps\s*=\s*0\s*;", src)


def test_both_samplers_note_each_step_and_emit_once():
    assert "struct SolverStatusLog" in _read(LUA_PLUGIN_H)
    for p in SAMPLERS:
        src = _read(p)
        decl = src.count("SolverStatusLog solver_status_log;")
        note = src.count("solver_status_log.note(solver_state, step);")
        emit = src.count("solver_status_log.emit(solver_plugin->name);")
        print(f"{p.name}: decl={decl} note={note} emit={emit}")
        assert (decl, note, emit) == (1, 1, 1), p.name
        call = src.find("lua_call_solver_step(")
        assert 0 <= src.find("SolverStatusLog solver_status_log;") < call < src.find("solver_status_log.note(") \
            < src.find("solver_status_log.emit("), p.name


def test_dopri5_lua_stops_on_nan_and_returns_status():
    src = _read(DOPRI5_LUA)
    step = src[src.index("function step("):]
    nan = step.find("err_norm ~= err_norm")
    accept = step.find("if err_norm <= 1 then")
    count = step.find("sub = sub + 1")
    print(f"dopri5.lua step offsets: sub++={count} nan_check={nan} accept={accept}")
    assert 0 <= count < nan < accept, "sub must count the attempt, and NaN must stop before acceptance"
    assert re.search(r"status\s*=\s*2\s*\n\s*break", step[nan:accept])
    assert re.search(r"if status == 0 and \(t - t_end\) > 1e-10 then\s*\n\s*status = 1", step)
    assert re.search(r"return status, sub\s*\nend\s*$", step.rstrip() + "\n")


def test_cpp_self_checks_present_with_build_lines():
    for p in CPP_SELF_CHECKS:
        assert p.is_file(), f"missing {p.relative_to(ROOT)}"
        src = _read(p)
        assert '#include "lua-plugin.h"' in src and re.search(r"\bint\s+main\s*\(", src), p.name
        assert "cl /std:c++17" in src, f"{p.name} has no build line"
