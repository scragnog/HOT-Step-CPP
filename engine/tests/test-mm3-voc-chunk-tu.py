"""g_mm3_voc_chunk is ONE variable shared by every translation unit (#350 follow-up).

Run from the repo root in a C++ developer shell:
  python engine/tests/test-mm3-voc-chunk-tu.py [--baseline <git-revision>]
The real declaration line is taken from engine/src/minimax/mm3-vocoder-graph.h and
put in a tiny header. Two separate .cpp files include it: one sets the value (as
hot-step-server.cpp does), the other reads it (as a decode call compiled elsewhere
would). With `static` each file has its own copy, so the reader sees MM3_VOC_CHUNK.
With C++17 `inline` both see the same variable. No model weights, no GPU, no ggml.
"""
import pathlib
import shutil
import subprocess
import sys
import tempfile

if __name__ != "__main__":
    import pytest
    pytest.skip("standalone script; run it directly with python", allow_module_level=True)

root = pathlib.Path(__file__).resolve().parents[2]
baseline = sys.argv[2] if len(sys.argv) == 3 and sys.argv[1] == "--baseline" else None
hdr_path = "engine/src/minimax/mm3-vocoder-graph.h"
if baseline:
    text = subprocess.check_output(["git", "show", f"{baseline}:{hdr_path}"], cwd=root, encoding="utf-8")
else:
    text = (root / hdr_path).read_text(encoding="utf-8")
decl = [l for l in text.splitlines() if "int g_mm3_voc_chunk" in l]
if len(decl) != 1:
    print(f"FAIL: expected exactly one g_mm3_voc_chunk declaration in {hdr_path}, found {len(decl)}")
    sys.exit(1)
print("declaration under test:", decl[0])

with tempfile.TemporaryDirectory(prefix="mm3-voc-tu-") as tmp:
    out = pathlib.Path(tmp)
    (out / "voc-tu-shared.h").write_text(
        "#pragma once\n#define MM3_VOC_CHUNK 1024\n" + decl[0] + "\n", encoding="utf-8"
    )
    inc = '#include "voc-tu-shared.h"\n'
    (out / "voc-tu-setter.cpp").write_text(
        inc + "int * setter_addr() { return &g_mm3_voc_chunk; }\nvoid setter_set(int v) { g_mm3_voc_chunk = v; }\n",
        encoding="utf-8",
    )
    (out / "voc-tu-reader.cpp").write_text(
        inc + "int * reader_addr() { return &g_mm3_voc_chunk; }\nint reader_get() { return g_mm3_voc_chunk; }\n",
        encoding="utf-8",
    )
    (out / "voc-tu-main.cpp").write_text(
        r"""
#include <cstdio>
int * setter_addr(); void setter_set(int); int * reader_addr(); int reader_get();
int main() {
    int fails = 0;
    printf("default value seen by reader: %d (want 1024)\n", reader_get());
    if (reader_get() != 1024) fails++;
    setter_set(512);
    printf("%s reader sees value set by the other TU: got %d want 512\n", reader_get() == 512 ? "ok  " : "FAIL", reader_get());
    if (reader_get() != 512) fails++;
    printf("%s same address in both TUs: %p vs %p\n", setter_addr() == reader_addr() ? "ok  " : "FAIL", (void *) setter_addr(), (void *) reader_addr());
    if (setter_addr() != reader_addr()) fails++;
    printf(fails ? "FAILED %d\n" : "ALL PASS\n", fails);
    return fails ? 1 : 0;
}
""",
        encoding="utf-8",
    )

    srcs = [out / f"voc-tu-{n}.cpp" for n in ("setter", "reader", "main")]
    exe = out / ("voc-tu" + (".exe" if sys.platform == "win32" else ""))
    if sys.platform == "win32":
        compiler = [
            "cl", "/nologo", "/EHsc", "/std:c++17", "/Od", f"/I{out}",
            *map(str, srcs), f"/Fe:{exe}", f"/Fo{out}\\",
        ]
    else:
        compiler = ["c++", "-std=c++17", "-O0", f"-I{out}", *map(str, srcs), "-o", str(exe)]
    if shutil.which(compiler[0]) is None:
        print(f"SKIP: MM3 voc-chunk TU test needs the C++ compiler '{compiler[0]}' on PATH (not found); not a failure")
        sys.exit(0)
    subprocess.run(compiler, cwd=root, check=True, timeout=120)
    r = subprocess.run([str(exe)], cwd=root, timeout=30)
    sys.exit(r.returncode)
