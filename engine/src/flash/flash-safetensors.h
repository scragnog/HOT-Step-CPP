#pragma once
// Reading LoRA factors from a safetensors adapter (ace-train flash-lm-train, flash-dit-train).

#include "../safetensors.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>

// An F32 entry of exactly this shape (torch order, slowest first) whose bytes lie inside
// the mapped file, or null. safetensors.h does not bound an entry's offsets by the file
// size, so a truncated file would otherwise read past the mapping.
static const float * flash_st_f32(const STFile & st, const char * name, std::initializer_list<int64_t> shape) {
    const STEntry * e = st_find(st, name);
    if (!e || e->dtype != "F32" || e->n_dims != (int) shape.size()) {
        return nullptr;
    }
    const size_t room = st.file_size - st.data_offset;  // st_open checked data_offset <= file_size
    size_t       n    = 1;
    int          d    = 0;
    for (int64_t s : shape) {
        // bound each factor before multiplying, so n * sizeof(float) cannot wrap
        if (s <= 0 || e->shape[d++] != s || (uint64_t) s > room / sizeof(float) / n) {
            return nullptr;
        }
        n *= (size_t) s;
    }
    if (e->data_end < e->data_start || e->data_end > room || e->data_end - e->data_start != n * sizeof(float)) {
        return nullptr;
    }
    return (const float *) st_data(st, *e);
}
