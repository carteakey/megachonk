#include "llama-kpool-bank.h"

#include "../llama-io.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

//
// selection
//

ggml_type llama_kpool_type_k_idx(llm_arch arch, ggml_type type_k, ggml_type requested, bool compact) {
    if (arch != LLM_ARCH_QWEN4EXP) {
        return type_k;
    }
    if (compact) {
        return llama_kpool_bank::TYPE;
    }
    if (requested != GGML_TYPE_COUNT) {
        return requested;
    }
    // bits per weight = 8*type_size/blck_size
    return (int64_t) ggml_type_size(type_k) < ggml_blck_size(type_k) ? GGML_TYPE_Q8_0 : type_k;
}

const char * llama_kpool_compact_reject(const llama_kpool_compact_params & params) {
    if (params.arch != LLM_ARCH_QWEN4EXP || params.kpool == 0) {
        return "the model has no QSA indexer";
    }
    if (params.n_seq_max != 1) {
        return "it holds a single sequence, use -np 1";
    }
    if (params.image_input) {
        return "image (M-RoPE) input is not supported";
    }
    if (params.requested != GGML_TYPE_COUNT && params.requested != llama_kpool_bank::TYPE) {
        return "it stores f16 keys, but another --cache-type-k-idx is set";
    }
    return nullptr;
}

//
// llama_kpool_track
//

void llama_kpool_track::append(uint32_t n_tokens) {
    GGML_ASSERT(!broken && n_tokens <= n_ring);

    n += n_tokens;
    lo = std::max(lo, n > n_ring ? n - n_ring : 0);

    // the append can overwrite the checkpoint tail
    anchor = NONE;
}

bool llama_kpool_track::can_cut(uint32_t n_keep) const {
    if (n_keep == 0 || n_keep == anchor) {
        return true;
    }
    if (broken || n_keep > n) {
        return false;
    }
    return n_keep == n || n_keep - n_keep%kpool >= lo;
}

void llama_kpool_track::cut(uint32_t n_keep) {
    GGML_ASSERT(can_cut(n_keep));

    if (n_keep == 0) {
        lo = 0;
    } else if (n_keep == anchor) {
        // the ring can hold rows of both the checkpoint and the dropped tokens, only the tail is known to be valid
        lo = n_keep - n_keep%kpool;
    }

    n      = n_keep;
    anchor = NONE;
    broken = false;
}

void llama_kpool_track::restore(uint32_t n_tokens, uint32_t n_raw) {
    GGML_ASSERT(n_raw <= n_tokens && n_raw <= n_ring);

    n      = n_tokens;
    lo     = n_tokens - n_raw;
    anchor = NONE;
    broken = false;
}

//
// llama_kpool_bank
//

uint32_t llama_kpool_bank::pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

llama_kpool_bank::llama_kpool_bank(const params & p, const std::vector<layer_desc> & descs, const alloc_fn & alloc) : prm(p) {
    GGML_ASSERT(p.n_embd > 0 && p.kpool > 1 && p.n_ctx > 0 && p.n_ubatch > 0);

    const uint32_t n_pool_max = (p.n_ctx + p.kpool - 1)/p.kpool;

    // the scorer reads pad(n_pool) rows
    n_slots  = std::max(n_pool_max + p.n_seq_max, pad(n_pool_max));
    n_window = std::max(p.n_rollback, MIN_ROLLBACK);

    track.kpool  = p.kpool;
    track.n_ring = GGML_PAD(p.n_ubatch + n_window + p.kpool, 64u);

    std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context_ptr>> ctxs;

    for (const auto & d : descs) {
        auto it = std::find_if(ctxs.begin(), ctxs.end(), [&](const auto & c) { return c.first == d.buft; });
        if (it == ctxs.end()) {
            ggml_init_params ip = {
                /*.mem_size   =*/ 2*descs.size()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr ctx(ggml_init(ip));
            if (!ctx) {
                throw std::runtime_error("failed to create the ggml context of the compact QSA index");
            }
            it = ctxs.emplace(ctxs.end(), d.buft, std::move(ctx));
        }

        layer l;
        l.pooled = ggml_new_tensor_2d(it->second.get(), TYPE, p.n_embd, n_slots);
        l.raw    = ggml_new_tensor_2d(it->second.get(), TYPE, p.n_embd, track.n_ring);
        ggml_format_name(l.pooled, "kpool_pooled_l%d", d.il);
        ggml_format_name(l.raw,    "kpool_raw_l%d",    d.il);

        if (!layers.emplace(d.il, l).second) {
            throw std::runtime_error("duplicate layer in the compact QSA index");
        }
    }

    for (auto & [buft, ctx] : ctxs) {
        alloc(std::move(ctx), buft);
    }
}

bool llama_kpool_bank::can_remove(uint32_t i0, uint32_t i1) const {
    if (i0 >= i1) {
        return true;
    }
    return i1 >= track.n && track.can_cut(i0);
}

void llama_kpool_bank::remove(uint32_t i0, uint32_t i1) {
    if (i0 >= i1) {
        return;
    }
    GGML_ASSERT(can_remove(i0, i1));
    track.cut(i0);
}

ggml_tensor * llama_kpool_bank::get_pooled(int32_t il) const {
    return layers.at(il).pooled;
}

ggml_tensor * llama_kpool_bank::get_raw(int32_t il) const {
    return layers.at(il).raw;
}

ggml_tensor * llama_kpool_bank::build_store_raw(ggml_context * ctx, int32_t il, ggml_tensor * k_raw, ggml_tensor * k_idxs) const {
    return ggml_set_rows(ctx, get_raw(il), k_raw, k_idxs);
}

ggml_tensor * llama_kpool_bank::build_store_pooled(ggml_context * ctx, int32_t il, ggml_tensor * k_new, ggml_tensor * idxs, int64_t n_pool) const {
    GGML_ASSERT(n_pool <= (int64_t) n_slots);

    // a view of the written tensor, so the scorer depends on the write
    ggml_tensor * slots = ggml_set_rows(ctx, get_pooled(il), k_new, idxs);

    return ggml_view_3d(ctx, slots, prm.n_embd, 1, n_pool, slots->nb[1], slots->nb[1], 0);
}

uint32_t llama_kpool_bank::new_pool_first(uint32_t n_tokens) const {
    GGML_ASSERT(n_tokens <= track.n);

    return (track.n - n_tokens)/prm.kpool;
}

void llama_kpool_bank::set_input_k_idxs(int64_t * data, uint32_t n_tokens) const {
    GGML_ASSERT(n_tokens <= track.n && n_tokens <= track.n_ring);

    for (uint32_t i = 0; i < n_tokens; ++i) {
        data[i] = (track.n - n_tokens + i)%track.n_ring;
    }
}

void llama_kpool_bank::set_input_new(int32_t * members, int64_t * slots, uint32_t n_new, uint32_t n_tokens) const {
    const uint32_t kpool  = prm.kpool;
    const uint32_t n_pool = get_n_pool();
    const uint32_t first  = new_pool_first(n_tokens);

    GGML_ASSERT(n_new >= n_pool - first && first + n_new <= n_slots);
    GGML_ASSERT(first == n_pool || first*kpool >= track.lo);

    // a row that this ubatch wrote, so the padding reads finite values
    const int32_t pad_row = (int32_t) ((track.n - n_tokens)%track.n_ring);

    for (uint32_t i = 0; i < n_new; ++i) {
        const uint32_t ip = first + i;
        slots[i] = ip;
        for (uint32_t k = 0; k < kpool; ++k) {
            members[(size_t) i*kpool + k] = ip < n_pool ? (int32_t) ((ip*kpool + k)%track.n_ring) : pad_row;
        }
    }
}

//
// state
//

struct llama_kpool_bank::header {
    uint32_t magic;
    uint32_t version;
    uint32_t kind;
    uint32_t type;
    uint32_t n_embd;
    uint32_t kpool;
    uint32_t n_layer;
    uint32_t n;     // tokens
    uint32_t n_raw; // raw keys of the last n_raw tokens
};

namespace {

enum : uint32_t {
    KPOOL_STATE_FULL = 0,
    KPOOL_STATE_TAIL = 1,
};

[[noreturn]] void state_fail(const std::string & msg) {
    throw std::runtime_error("failed to restore the compact QSA index: " + msg);
}

}

llama_kpool_bank::header llama_kpool_bank::make_header(uint32_t kind) const {
    return { STATE_MAGIC, STATE_VERSION, kind, (uint32_t) TYPE, prm.n_embd, prm.kpool, (uint32_t) layers.size(), 0, 0 };
}

void llama_kpool_bank::read_header(llama_io_read_i & io, uint32_t kind, header & h) const {
    io.read(&h.magic, sizeof(h.magic));
    if (h.magic != STATE_MAGIC) {
        state_fail("the state was saved with the legacy index layout, restore it without CHONK_QSA_COMPACT=1");
    }
    io.read(&h.version, sizeof(h) - sizeof(h.magic));

    const header ref = make_header(kind);
    if (h.version != ref.version) {
        state_fail("version " + std::to_string(h.version) + ", expected " + std::to_string(ref.version));
    }
    if (h.kind != ref.kind) {
        state_fail("a checkpoint and a full state cannot stand in for each other");
    }
    if (h.type != ref.type) {
        state_fail("row type " + std::to_string(h.type) + ", expected " + ggml_type_name(TYPE));
    }
    if (h.n_embd != ref.n_embd || h.kpool != ref.kpool || h.n_layer != ref.n_layer) {
        state_fail("the state has " + std::to_string(h.n_layer) + " layers with pools of " + std::to_string(h.kpool) +
                " x " + std::to_string(h.n_embd) + ", expected " + std::to_string(ref.n_layer) + " with " +
                std::to_string(ref.kpool) + " x " + std::to_string(ref.n_embd));
    }
}

void llama_kpool_bank::for_ring(uint32_t r0, uint32_t r1, const std::function<void(size_t, size_t)> & fn) const {
    const size_t row = ggml_row_size(TYPE, prm.n_embd);

    while (r0 < r1) {
        const uint32_t i = r0%track.n_ring;
        const uint32_t c = std::min(r1 - r0, track.n_ring - i);
        fn(i*row, c*row);
        r0 += c;
    }
}

void llama_kpool_bank::state_write(llama_io_write_i & io, bool empty) const {
    header h = make_header(KPOOL_STATE_FULL);

    if (!empty) {
        if (track.broken) {
            throw std::runtime_error("cannot save the compact QSA index: a restored checkpoint was not cut to its length");
        }
        h.n     = track.n;
        h.n_raw = std::min(track.n - track.lo, n_window + prm.kpool);
    }
    io.write(&h, sizeof(h));

    const size_t row = ggml_row_size(TYPE, prm.n_embd);

    for (const auto & [il, l] : layers) {
        io.write(&il, sizeof(il));
        if (h.n/prm.kpool > 0) {
            io.write_tensor(l.pooled, 0, h.n/prm.kpool*row);
        }
        for_ring(h.n - h.n_raw, h.n, [&, raw = l.raw](size_t offs, size_t size) { io.write_tensor(raw, offs, size); });
    }
}

void llama_kpool_bank::state_read(llama_io_read_i & io, uint32_t n_tokens) {
    header h;
    read_header(io, KPOOL_STATE_FULL, h);

    if (h.n != n_tokens) {
        state_fail("it covers " + std::to_string(h.n) + " tokens, the attention cache " + std::to_string(n_tokens));
    }
    if (h.n_raw > h.n || h.n_raw < h.n%prm.kpool) {
        state_fail("bad raw key count " + std::to_string(h.n_raw));
    }
    if (h.n/prm.kpool > n_slots || h.n_raw > track.n_ring) {
        state_fail(std::to_string(h.n) + " tokens with " + std::to_string(h.n_raw) + " raw keys do not fit " +
                std::to_string(n_slots) + " pools and a ring of " + std::to_string(track.n_ring));
    }

    const size_t row = ggml_row_size(TYPE, prm.n_embd);

    // the rows are overwritten from here on
    clear();

    for (const auto & [il, l] : layers) {
        int32_t il_ref;
        io.read(&il_ref, sizeof(il_ref));
        if (il_ref != il) {
            state_fail("layer " + std::to_string(il_ref) + ", expected " + std::to_string(il));
        }
        if (h.n/prm.kpool > 0) {
            io.read_tensor(l.pooled, 0, h.n/prm.kpool*row);
        }
        for_ring(h.n - h.n_raw, h.n, [&, raw = l.raw](size_t offs, size_t size) { io.read_tensor(raw, offs, size); });
    }

    track.restore(h.n, h.n_raw);
}

void llama_kpool_bank::state_write_tail(llama_io_write_i & io, int32_t pos_last) const {
    if (track.broken) {
        throw std::runtime_error("cannot save the compact QSA index: a restored checkpoint was not cut to its length");
    }

    header h = make_header(KPOOL_STATE_TAIL);
    h.n     = track.n;
    h.n_raw = track.n%prm.kpool;
    io.write(&h, sizeof(h));
    io.write(&pos_last, sizeof(pos_last));

    for (const auto & [il, l] : layers) {
        io.write(&il, sizeof(il));
        for_ring(h.n - h.n_raw, h.n, [&, raw = l.raw](size_t offs, size_t size) { io.write_tensor(raw, offs, size); });
    }
}

void llama_kpool_bank::state_read_tail(llama_io_read_i & io, uint32_t n_tokens, const std::function<int32_t(uint32_t)> & pos_at) {
    header h;
    read_header(io, KPOOL_STATE_TAIL, h);

    int32_t pos_last;
    io.read(&pos_last, sizeof(pos_last));

    if (h.n_raw != h.n%prm.kpool) {
        state_fail("bad raw key count " + std::to_string(h.n_raw));
    }
    if (n_tokens != track.n) {
        state_fail("the index is out of step with the attention cache");
    }
    // the pooled keys are not part of a checkpoint
    if (h.n > track.n || (h.n > 0 && pos_at(h.n - 1) != pos_last)) {
        state_fail("the checkpoint covers " + std::to_string(h.n) + " tokens that the cache no longer holds");
    }

    for (const auto & [il, l] : layers) {
        int32_t il_ref;
        io.read(&il_ref, sizeof(il_ref));
        if (il_ref != il) {
            state_fail("layer " + std::to_string(il_ref) + ", expected " + std::to_string(il));
        }
        for_ring(h.n - h.n_raw, h.n, [&, raw = l.raw](size_t offs, size_t size) { io.read_tensor(raw, offs, size); });
    }

    // a tail that is still live gets its own rows back
    if (!track.can_cut(h.n)) {
        track.anchor = h.n;
        track.broken = true;
    }
}
