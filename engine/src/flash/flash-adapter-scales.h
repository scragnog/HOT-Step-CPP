#pragma once
// Per-group, per-third adapter strength for the Flash LM and DiT (lm.h, dit.h).
//
// The same formula as yue2_adapter_effective (yue2/yue2-adapter.h): master, times the
// group dial, times the depth-third dial. Flash has no cross-attention, so the groups
// are attention, delta net and MLP. Thirds go by the owning block's ordinal among the
// blocks that own adapter pairs (the LM's looped core counts once), never by GGUF id.

struct FlashAdapterScales {
    float master = 1.0f;
    float attn   = 1.0f;
    float delta  = 1.0f;
    float mlp    = 1.0f;
    float early  = 1.0f;
    float mid    = 1.0f;
    float late   = 1.0f;

    bool operator==(const FlashAdapterScales & o) const {
        return master == o.master && attn == o.attn && delta == o.delta && mlp == o.mlp && early == o.early &&
               mid == o.mid && late == o.late;
    }
    bool operator!=(const FlashAdapterScales & o) const { return !(*this == o); }
};

enum FlashAdapterGroup { FLASH_GROUP_ATTN, FLASH_GROUP_DELTA, FLASH_GROUP_MLP };

// `base` is the adapter file's own alpha / rank. Every dial at 1 returns `base * master`
// exactly (multiplying by 1.0f is exact), so the default path matches the single-scale one.
static float flash_adapter_effective(float base, const FlashAdapterScales & s, FlashAdapterGroup group, int ordinal,
                                     int n_owners) {
    float v = base * s.master;
    v *= group == FLASH_GROUP_ATTN ? s.attn : group == FLASH_GROUP_DELTA ? s.delta : s.mlp;
    if (n_owners > 0) {
        v *= ordinal < n_owners / 3 ? s.early : ordinal < (2 * n_owners) / 3 ? s.mid : s.late;
    }
    return v;
}
