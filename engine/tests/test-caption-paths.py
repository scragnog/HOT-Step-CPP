"""Test both caption writers without models (run in a C++ developer shell).

    python engine/tests/test-caption-paths.py [--baseline <git-revision>]

The writer bodies are compiled from ace-caption.cpp so --baseline can verify
that the regression test fails against an earlier revision.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile
import os

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--baseline")
args = parser.parse_args()
path = "engine/tools/ace-caption.cpp"
source = (subprocess.check_output(["git", "show", f"{args.baseline}:{path}"], cwd=root, text=True)
          if args.baseline else (root / path).read_text(encoding="utf-8"))

def function(name):
    start = source.rfind("\n", 0, source.index(name + "(")) + 1
    opening = source.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end]

helper = function("filename_extension_dot") if "filename_extension_dot(" in source else ""
flamingo = function("emit_mode")
start = source.index("            std::string dst = out_file;", source.index("int main("))
end = source.index("            fclose(f);", start) + len("            fclose(f);")
moss = source[start:end]

program = r'''
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
static FILE * hs_fopen(const std::string & path, const char * mode) {
    return fopen(path.c_str(), mode);
}
''' + helper + '\n' + flamingo + r'''
static bool moss_write(const std::string & out_file, const std::string & mname) {
    const std::vector<std::string> modes = {"prose", "mm3", "yue2"};
    const std::string text = "caption";
    int rc = 0;
    do {
''' + moss + r'''
    } while (false);
    return rc == 0;
}
int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    const std::filesystem::path dir = std::filesystem::path(argv[1]) / "parent.with.dot";
    std::filesystem::create_directories(dir);
    bool passed = true;
    for (const auto & writer : {std::string("flamingo"), std::string("moss")}) {
        const std::string base = (dir / writer).string();
        for (const auto & mode : {std::string("prose"), std::string("mm3"), std::string("yue2")}) {
            bool ok = writer == "moss" ? moss_write(base, mode)
                : emit_mode("test", base, 3, mode, "caption", 0);
            if (!ok || !std::filesystem::is_regular_file(base + "." + mode + ".txt")) {
                fprintf(stderr, "missing %s sidecar for %s\n", mode.c_str(), writer.c_str());
                passed = false;
            }
        }
    }
    return passed ? 0 : 1;
}
'''

with tempfile.TemporaryDirectory(prefix="caption-test-") as temp:
    work = Path(temp)
    cpp = work / "caption-test.cpp"
    cpp.write_text(program, encoding="utf-8")
    exe = work / ("caption-test.exe" if os.name == "nt" else "caption-test")
    command = (["cl", "/nologo", "/std:c++17", "/EHsc", str(cpp), f"/Fe:{exe}"]
               if os.name == "nt" else ["c++", "-std=c++17", str(cpp), "-o", str(exe)])
    subprocess.run(command, cwd=work, check=True)
    subprocess.run([str(exe), str(work)], check=True)
print("caption path test: PASS")
