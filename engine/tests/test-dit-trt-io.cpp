// Pure TensorRT I/O dtype capability decisions (dit-trt.h), no TRT runtime.
// Exit 0 = every case passed.
#include "../src/dit-trt.h"

#include <cstdio>

static int fails = 0;

static void expect(bool ok, const char * name) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) fails++;
}

int main() {
    using namespace dit_trt_caps;
    expect(adapters_supported(IO_BF16), "bf16 I/O supports adapters");
    expect(!adapters_supported(IO_FP16), "fp16 I/O skips adapters");
    expect(!adapters_supported(IO_FP32), "fp32 I/O skips adapters");

    const std::string w32 = adapter_skip_warning("/adapters/foo.safetensors", IO_FP32);
    expect(w32.find("/adapters/foo.safetensors") != std::string::npos, "fp32 warning names the adapter");
    expect(w32.find("fp32") != std::string::npos, "fp32 warning names the dtype");
    expect(w32.find("not bf16") != std::string::npos, "warning says why it is skipped");
    expect(w32.find("skipped") != std::string::npos, "warning is not silent");

    const std::string w16 = adapter_skip_warning("/adapters/bar", IO_FP16);
    expect(w16.find("fp16") != std::string::npos, "fp16 warning names the dtype");

    return fails == 0 ? 0 : 1;
}
