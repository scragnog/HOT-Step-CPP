// Stress check (CPU only): repeated Lua solver calls with ragged inputs and
// thrown errors. Verifies that
//   - step() sees the exact length for n = 0, 1 and odd sizes and writes every
//     element (sample() too, including an empty schedule table);
//   - a Lua runtime error in step()/sample() is logged with a clean, non-empty
//     message whatever the error object is (string, number, nil, table, table
//     with __tostring, boolean), never "(null)";
//   - the next call after an error recovers and computes the right answer;
//   - the VM stack is balanced and memory is flat over many mixed calls.
// Needs the LuaJIT lib from an engine build:
//   cl /std:c++17 /EHsc /utf-8 /I..\src /I..\vendor\luajit\src test-lua-solver-error-stress.cpp ..\build\luajit\src\lua51.lib
#include "lua-plugin.h"
#include <cstdio>
#include <string>
#include <vector>

#ifdef _WIN32
#    include <io.h>
#    define DUP _dup
#    define DUP2 _dup2
#    define CLOSE _close
#    define FILENO _fileno
#else
#    include <unistd.h>
#    define DUP dup
#    define DUP2 dup2
#    define CLOSE close
#    define FILENO fileno
#endif

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const char * name, const std::string & detail = "") {
    std::printf("%-58s %s%s%s\n", name, ok ? "PASS" : "FAIL", detail.empty() ? "" : "  ", detail.c_str());
    if (ok) g_pass++; else g_fail++;
}

// Run fn with stderr redirected to a temp file; return what was written.
template <class F> static std::string capture_stderr(F && fn) {
    std::fflush(stderr);
    FILE * tmp   = std::tmpfile();
    int    saved = DUP(FILENO(stderr));
    DUP2(FILENO(tmp), FILENO(stderr));
    fn();
    std::fflush(stderr);
    DUP2(saved, FILENO(stderr));
    CLOSE(saved);
    std::string out;
    std::rewind(tmp);
    char buf[512];
    size_t k;
    while ((k = std::fread(buf, 1, sizeof buf, tmp)) > 0) out.append(buf, k);
    std::fclose(tmp);
    return out;
}

static void make_plugin(LuaPlugin & p, const char * name, const char * src) {
    p.name = name;
    p.L    = luaL_newstate();
    lua_setup_sandbox(p.L);
    if (luaL_dostring(p.L, src) != 0) {
        std::fprintf(stderr, "plugin source failed: %s\n", lua_tostring(p.L, -1));
        std::exit(2);
    }
}

// Euler-like step: xt[i] += vt[i] * (t_prev - t_curr). With err_kind set and
// step_index == 1 it raises that error object after writing half the array.
static const char * STEP_SRC = R"LUA(
err_kind = nil
function step(xt, vt, t_curr, t_prev, n)
  if #xt ~= n or #vt ~= n then error('length mismatch ' .. #xt .. ' ' .. n) end
  local dt = t_prev - t_curr
  local half = math.floor(n / 2)
  for i = 0, n - 1 do
    if step_index == 1 and err_kind ~= nil and i == half then
      if err_kind == 'string' then error('boom-string', 0)
      elseif err_kind == 'number' then error(42)
      elseif err_kind == 'nil' then error(nil)
      elseif err_kind == 'table' then error({ code = 7 })
      elseif err_kind == 'tostring' then error(setmetatable({}, { __tostring = function() return 'boom-meta' end }))
      elseif err_kind == 'badmeta' then error(setmetatable({}, { __tostring = function() error('meta broke') end }))
      elseif err_kind == 'bool' then error(false)
      elseif err_kind == 'oob' then local _ = xt[n] end
    end
    xt[i] = xt[i] + vt[i] * dt
  end
end
)LUA";

static bool run_step(LuaPlugin & p, std::vector<float> & xt, const std::vector<float> & vt, int step_index) {
    SolverState st;
    st.step_index = step_index;
    std::unordered_map<std::string, std::string> params;
    lua_call_solver_step(p, xt.data(), vt.data(), 1.0f, 0.5f, (int) xt.size(), st, nullptr, nullptr, params);
    for (size_t i = 0; i < xt.size(); i++) {
        float want = (float) (i + 1) - 0.5f * (float) i;  // x0 = i+1, v = i, dt = t_prev - t_curr = -0.5
        if (xt[i] != want) return false;
    }
    return true;
}

static void fill(std::vector<float> & xt, std::vector<float> & vt, int n) {
    xt.resize(n); vt.resize(n);
    for (int i = 0; i < n; i++) { xt[i] = (float) (i + 1); vt[i] = (float) i; }
}

static void set_err(LuaPlugin & p, const char * kind) {
    if (kind) lua_pushstring(p.L, kind); else lua_pushnil(p.L);
    lua_setglobal(p.L, "err_kind");
}

static std::string error_tail(const std::string & log) {
    const std::string tag = "step(): ";
    size_t pos = log.find(tag);
    if (pos == std::string::npos) return "<no ERROR line>";
    std::string tail = log.substr(pos + tag.size());
    while (!tail.empty() && (tail.back() == '\n' || tail.back() == '\r')) tail.pop_back();
    return tail;
}

int main() {
    std::vector<float> xt, vt;

    // ── 1. Ragged lengths through step() ─────────────────────────────────
    {
        LuaPlugin p;
        make_plugin(p, "ragged", STEP_SRC);
        int bad = 0;
        std::string log = capture_stderr([&] {
            for (int n : {0, 1, 2, 3, 7, 31, 1023}) {
                fill(xt, vt, n);
                if (!run_step(p, xt, vt, 0)) bad++;
            }
        });
        check(bad == 0 && log.find("ERROR") == std::string::npos, "step(): n in {0,1,2,3,7,31,1023} exact",
              "bad=" + std::to_string(bad));
    }

    // ── 2. Error objects: clean message, then recovery on the next call ──
    struct Case { const char * kind; const char * want; };
    const Case cases[] = {
        {"string",   "boom-string"},
        {"number",   "42"},
        {"nil",      "(error object is a nil value)"},
        {"table",    "(error object is a table value)"},
        {"tostring", "boom-meta"},
        {"badmeta",  "(error object is a table value)"},
        {"bool",     "(error object is a boolean value)"},
        {"oob",      "out of range [0, 7)"},
    };
    for (const Case & c : cases) {
        LuaPlugin p;
        make_plugin(p, "err", STEP_SRC);
        const int top0 = lua_gettop(p.L);
        set_err(p, c.kind);
        fill(xt, vt, 7);
        std::string log = capture_stderr([&] { run_step(p, xt, vt, 1); });
        std::string tail = error_tail(log);
        bool clean = tail.find(c.want) != std::string::npos && tail.find("(null)") == std::string::npos;
        check(clean, (std::string("error(") + c.kind + ") message clean").c_str(), "got \"" + tail + "\"");

        // Recovery: same state, next step, no error injected.
        set_err(p, nullptr);
        fill(xt, vt, 7);
        bool ok = false;
        std::string log2 = capture_stderr([&] { ok = run_step(p, xt, vt, 2); });
        check(ok && log2.find("ERROR") == std::string::npos && lua_gettop(p.L) == top0,
              (std::string("error(") + c.kind + ") next call recovers").c_str(),
              "top " + std::to_string(top0) + "->" + std::to_string(lua_gettop(p.L)));
    }

    // ── 3. Leak check: 20000 mixed calls, stack balanced, memory flat ─────
    {
        LuaPlugin p;
        make_plugin(p, "leak", STEP_SRC);
        const char * kinds[] = {nullptr, "string", "table", "nil", "oob", "tostring"};
        lua_gc(p.L, LUA_GCCOLLECT, 0);
        const int top0 = lua_gettop(p.L);
        int kb0 = 0, maxtop = top0;
        std::string log = capture_stderr([&] {
            for (int i = 0; i < 20000; i++) {
                if (i == 1000) { lua_gc(p.L, LUA_GCCOLLECT, 0); kb0 = lua_gc(p.L, LUA_GCCOUNT, 0); }
                set_err(p, kinds[i % 6]);
                int n = (i * 7) % 17;  // 0..16, ragged
                fill(xt, vt, n);
                run_step(p, xt, vt, i % 2);
                if (lua_gettop(p.L) > maxtop) maxtop = lua_gettop(p.L);
            }
        });
        lua_gc(p.L, LUA_GCCOLLECT, 0);
        int kb1 = lua_gc(p.L, LUA_GCCOUNT, 0);
        check(maxtop == top0 && lua_gettop(p.L) == top0, "20000 mixed calls: stack balanced",
              "top0=" + std::to_string(top0) + " max=" + std::to_string(maxtop));
        check(kb1 - kb0 < 64, "20000 mixed calls: GC heap flat (<64 KB growth)",
              std::to_string(kb0) + " KB -> " + std::to_string(kb1) + " KB");
    }

    // ── 4. Full-loop sample(): empty schedule, error, recovery ───────────
    {
        LuaPlugin p;
        make_plugin(p, "loop", R"LUA(
fail = false
function sample(xt, vt, schedule, n, model_fn)
  if #schedule ~= num_steps then error('schedule length ' .. #schedule) end
  if fail then error({}) end
  for i = 0, n - 1 do xt[i] = xt[i] + #schedule end
end
)LUA");
        auto model = [](const float *, float) {};
        auto on_step = [](int, float, float) { return false; };
        std::unordered_map<std::string, std::string> params;
        const int top0 = lua_gettop(p.L);
        std::vector<float> x(3, 1.0f), v(3, 0.0f);
        std::vector<float> sched;  // empty
        bool ok0 = lua_call_solver_loop(p, x.data(), v.data(), sched.data(), 0, 3, 1, 3, 1, model, on_step, params);
        check(ok0 && x[0] == 1.0f && x[2] == 1.0f, "sample(): empty schedule table, n=3");

        lua_pushboolean(p.L, 1); lua_setglobal(p.L, "fail");
        bool okE = true;
        std::string log = capture_stderr([&] {
            okE = lua_call_solver_loop(p, x.data(), v.data(), sched.data(), 0, 3, 1, 3, 1, model, on_step, params);
        });
        size_t pos = log.find("sample(): ");
        std::string tail = pos == std::string::npos ? "<no ERROR line>" : log.substr(pos + 10);
        while (!tail.empty() && (tail.back() == '\n' || tail.back() == '\r')) tail.pop_back();
        check(!okE && tail.find("(error object is a table value)") != std::string::npos,
              "sample(): error({}) returns false, message clean", "got \"" + tail + "\"");

        lua_pushboolean(p.L, 0); lua_setglobal(p.L, "fail");
        std::vector<float> s2 = {1.0f, 0.5f};
        bool ok1 = lua_call_solver_loop(p, x.data(), v.data(), s2.data(), 2, 3, 1, 3, 1, model, on_step, params);
        check(ok1 && x[0] == 3.0f && x[2] == 3.0f && lua_gettop(p.L) == top0, "sample(): next call recovers");
    }

    std::printf("\n%d pass, %d fail\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
