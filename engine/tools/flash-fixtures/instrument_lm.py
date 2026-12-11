"""Install the trace command into the pinned standalone upstream tree."""

from pathlib import Path
import subprocess


def instrument_lm(source: Path):
    relative = "src/cpp/tools/acemusic-lm.cpp"
    path = source / relative
    original = subprocess.check_output(["git", "-C", source, "show", f"HEAD:{relative}"]).decode("utf-8")
    code = Path(__file__).with_name("lm_trace.inc").read_text(encoding="utf-8-sig")

    def replace_once(old, new):
        nonlocal original
        if original.count(old) != 1:
            raise ValueError(f"Cannot instrument pinned LM: expected one {old!r}")
        original = original.replace(old, new)

    replace_once("static void emit_token(", code + "\nstatic void emit_token(")
    replace_once('} else if (command == "sample") {',
                 '} else if (command == "sample" || command == "trace") {\n'
                 '            const bool tracing = command == "trace";')
    replace_once("if (e.speculative && r.draft > 0) {",
                 """if (tracing) {
                auto ids = read_ids(prompt);
                std::getline(std::cin, line);
                std::istringstream forced(line);
                forced >> command;  // "ids"
                trace_logits(e, r, std::move(ids), read_ids(forced));
            } else if (e.speculative && r.draft > 0) {""")
    result = original.encode("utf-8")
    if path.read_bytes().replace(b"\r\n", b"\n") != result:
        path.write_bytes(result)
