#include "bridge.h"

#include "dflash2_mtp.h"
#include "dspark_mtp.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <variant>

namespace inkling::detail {
void repack_dense_to_soa_q8(uint32_t, const void *, int8_t *, __half *, int, int,
                            int, hipStream_t);
}

namespace {
using namespace inkling;
constexpr int embedding_bytes = 1296;
constexpr int head_bytes = 1584;
constexpr uint32_t q4_k = 12, q5_k = 13;

void check(hipError_t code) {
    if (code != hipSuccess) throw std::runtime_error(hipGetErrorString(code));
}

void describe(char *error, size_t capacity, const char *message) {
    std::snprintf(error, capacity, "%s", message);
}

template <typename Submit>
int guard(char *error, size_t capacity, Submit submit) noexcept {
    try {
        submit();
        return 0;
    } catch (const std::exception &e) {
        describe(error, capacity, e.what());
    } catch (...) {
        describe(error, capacity, "native draft operation failed");
    }
    return -1;
}
} // namespace

struct InkDraft {
    explicit InkDraft(const InkDraftConfig &config)
        : stream(static_cast<hipStream_t>(config.stream)), embedding(config.embedding) {}

    explicit InkDraft(const InkDraft &owner)
        : stream(owner.stream), embedding(owner.embedding), packed_row(owner.packed_row),
          owns_operands(false) {}

    ~InkDraft() {
        (void)hipStreamSynchronize(stream);
        producer.emplace<std::monostate>();
        if (!owns_operands) return;
        if (packed_row) (void)hipFree(packed_row);
        if (weights.tok_embd.qs) (void)hipFree(weights.tok_embd.qs);
        if (weights.tok_embd.d) (void)hipFree(weights.tok_embd.d);
        if (weights.lm_head.qs) (void)hipFree(weights.lm_head.qs);
        if (weights.lm_head.d) (void)hipFree(weights.lm_head.d);
        if (weights.tok_norm) (void)hipFree(weights.tok_norm);
    }

    void open(const InkDraftConfig &config) {
        check(hipMalloc(&weights.tok_norm, N_EMBD * sizeof(float)));
        operand_bytes += N_EMBD * sizeof(float);
        check(hipMemcpyAsync(weights.tok_norm, config.norm, N_EMBD * sizeof(float),
                             hipMemcpyHostToDevice, stream));
        if (config.kind == INK_DRAFT_DSPARK) {
            check(hipMalloc(&packed_row, embedding_bytes));
            operand_bytes += embedding_bytes;
            weights.tok_embd.rows = weights.lm_head.rows = VOCAB_UNPADDED;
            weights.tok_embd.K = weights.lm_head.K = N_EMBD;
            weights.tok_embd.packed = packed_row;
            weights.lm_head.packed = config.head;
            auto &d = producer.emplace<DSparkDrafter>();
            if (!d.init(config.weights_path, config.shortlist_path, weights,
                        config.target_extent, VOCAB_UNPADDED, stream)) {
                throw std::runtime_error("could not initialise DSpark weights, shortlist, or HIP state");
            }
        } else {
            repack(weights.tok_embd, config.embedding, q4_k, embedding_bytes, true);
            repack(weights.lm_head, config.head, q5_k, head_bytes, false);
            auto &d = producer.emplace<DFlash2Drafter>();
            if (!d.init(config.weights_path, weights, config.target_extent, VOCAB_UNPADDED, stream)) {
                throw std::runtime_error("could not initialise DFlash2 weights or HIP state");
            }
        }
    }

    void reset() {
        ds_or_df([](auto &d) { d.reset(); });
        check(hipGetLastError());
    }

    void commit(const uint16_t *features, const int32_t *ids, int32_t pos, int32_t n) {
        ds_or_df([&](auto &d) {
            if (d.length() != pos) throw std::runtime_error("draft commit does not start at its frontier");
            d.note_tokens(ids, n);
            d.commit(features, n, pos);
            check(hipGetLastError());
            if (d.length() != pos + n) throw std::runtime_error("draft commit did not advance its frontier");
        });
    }

    const int32_t *propose(int32_t root, int32_t pos) {
        if (root < 0 || root >= VOCAB_UNPADDED) throw std::runtime_error("invalid draft root ID");
        return ds_or_df([&](auto &d) {
            if (d.length() != pos) throw std::runtime_error("draft root does not match the committed frontier");
            if (packed_row) {
                check(hipMemcpyAsync(packed_row, embedding + size_t(root) * embedding_bytes,
                                     embedding_bytes, hipMemcpyHostToDevice, stream));
            }
            const auto draft = d.draft(root, pos);
            check(hipGetLastError());
            if (!draft.tokens) throw std::runtime_error("draft did not return device proposals");
            return draft.tokens;
        });
    }

    size_t bytes() const {
        if (const auto *d = std::get_if<DSparkDrafter>(&producer)) return d->vram_bytes();
        return std::get<DFlash2Drafter>(producer).vram_bytes();
    }

    hipStream_t stream;
    const uint8_t *embedding;
    ModelWeights weights{};
    std::variant<std::monostate, DSparkDrafter, DFlash2Drafter> producer;
    uint8_t *packed_row = nullptr;
    size_t operand_bytes = 0;
    bool owns_operands = true;

    size_t context_bytes() const {
        if (const auto *d = std::get_if<DSparkDrafter>(&producer)) return d->context_bytes();
        return std::get<DFlash2Drafter>(producer).context_bytes();
    }

private:
    template <typename F>
    auto ds_or_df(F f) -> decltype(f(std::declval<DSparkDrafter &>())) {
        if (auto *d = std::get_if<DSparkDrafter>(&producer)) return f(*d);
        return f(std::get<DFlash2Drafter>(producer));
    }

    void repack(SoaQ8Matrix &matrix, const uint8_t *input, uint32_t type,
                size_t row_bytes, bool host) {
        const size_t words = size_t(VOCAB_UNPADDED) * N_EMBD;
        matrix.rows = VOCAB_UNPADDED;
        matrix.K = N_EMBD;
        check(hipMalloc(&matrix.qs, words));
        check(hipMalloc(&matrix.d, words / 16));
        operand_bytes += words + words / 16;
        constexpr int batch = 4096;
        uint8_t *staging = nullptr;
        if (host) check(hipMalloc(&staging, batch * row_bytes));
        try {
            for (int offset = 0; offset < VOCAB_UNPADDED; offset += batch) {
                const int rows = std::min(batch, VOCAB_UNPADDED - offset);
                const auto *source = input + offset * row_bytes;
                if (staging) {
                    check(hipMemcpyAsync(staging, source, rows * row_bytes,
                                         hipMemcpyHostToDevice, stream));
                    source = staging;
                }
                detail::repack_dense_to_soa_q8(type, source, matrix.qs, matrix.d,
                                               rows, N_EMBD, offset, stream);
                check(hipGetLastError());
            }
            check(hipStreamSynchronize(stream));
        } catch (...) {
            if (staging) (void)hipFree(staging);
            throw;
        }
        if (staging) check(hipFree(staging));
    }
};

extern "C" InkDraft *ink_draft_open(const InkDraftConfig *config, char *error, size_t len) {
    std::unique_ptr<InkDraft> draft;
    const int status = guard(error, len, [&] {
        if ((config->kind != INK_DRAFT_DSPARK && config->kind != INK_DRAFT_DFLASH2) ||
            (config->kind == INK_DRAFT_DSPARK) != (config->shortlist_path != nullptr)) {
            throw std::runtime_error("invalid native draft backend and shortlist combination");
        }
        draft = std::make_unique<InkDraft>(*config);
        draft->open(*config);
    });
    return status == 0 ? draft.release() : nullptr;
}

extern "C" InkDraft *ink_draft_fork_context(const InkDraft *owner, char *error, size_t len) {
    std::unique_ptr<InkDraft> draft;
    const int status = guard(error, len, [&] {
        draft = std::make_unique<InkDraft>(*owner);
        if (const auto *d = std::get_if<DSparkDrafter>(&owner->producer)) {
            draft->producer.emplace<DSparkDrafter>().fork_context(*d);
        } else {
            draft->producer.emplace<DFlash2Drafter>().fork_context(std::get<DFlash2Drafter>(owner->producer));
        }
    });
    return status == 0 ? draft.release() : nullptr;
}

extern "C" size_t ink_draft_context_bytes(const InkDraft *draft) {
    return draft->context_bytes();
}

extern "C" void ink_draft_close(InkDraft *draft) { delete draft; }

extern "C" int ink_draft_reset(InkDraft *draft, char *error, size_t len) {
    return guard(error, len, [&] { draft->reset(); });
}

extern "C" int ink_draft_commit(InkDraft *draft, const uint16_t *features,
                                const int32_t *ids, int32_t pos, int32_t n,
                                char *error, size_t len) {
    return guard(error, len, [&] { draft->commit(features, ids, pos, n); });
}

extern "C" int ink_draft_propose(InkDraft *draft, int32_t root, int32_t pos,
                                 const int32_t **tokens, char *error, size_t len) {
    *tokens = nullptr;
    return guard(error, len, [&] { *tokens = draft->propose(root, pos); });
}

extern "C" void ink_draft_bytes(const InkDraft *draft, size_t bytes[2]) {
    bytes[0] = draft->bytes();
    bytes[1] = draft->operand_bytes;
}

struct InkDraftCheckpoint {
    std::variant<DSparkDrafter::Checkpoint, DFlash2Drafter::Checkpoint> state;
};

// Both producers expose the same frontier contract: a host-RAM image of exactly
// one committed frontier, and 0 bytes when `pos` is not that frontier yet.
extern "C" size_t ink_draft_checkpoint_bytes(const InkDraft *draft, int32_t pos) {
    if (const auto *d = std::get_if<DSparkDrafter>(&draft->producer)) {
        const size_t bytes = d->checkpoint_bytes(pos);
        return bytes == 0 ? 0 : bytes - sizeof(DSparkDrafter::Checkpoint) + sizeof(InkDraftCheckpoint);
    }
    if (const auto *d = std::get_if<DFlash2Drafter>(&draft->producer)) {
        const size_t bytes = d->checkpoint_bytes(pos);
        return bytes == 0 ? 0 : bytes - sizeof(DFlash2Drafter::Checkpoint) + sizeof(InkDraftCheckpoint);
    }
    return 0;
}

extern "C" InkDraftCheckpoint *ink_draft_checkpoint_save(InkDraft *draft, int32_t pos,
                                                        char *error, size_t len) {
    std::unique_ptr<InkDraftCheckpoint> ckpt;
    const int rc = guard(error, len, [&] {
        ckpt = std::make_unique<InkDraftCheckpoint>();
        auto &state = ckpt->state;
        if (auto *d = std::get_if<DSparkDrafter>(&draft->producer)) {
            if (d->checkpoint_bytes(pos) == 0) throw std::runtime_error("DSpark checkpoint frontier mismatch");
            if (!d->save_checkpoint(state.emplace<DSparkDrafter::Checkpoint>())) {
                throw std::runtime_error("DSpark checkpoint download failed");
            }
        } else if (auto *d = std::get_if<DFlash2Drafter>(&draft->producer)) {
            if (d->checkpoint_bytes(pos) == 0) throw std::runtime_error("DFlash2 checkpoint frontier mismatch");
            if (!d->save_checkpoint(state.emplace<DFlash2Drafter::Checkpoint>())) {
                throw std::runtime_error("DFlash2 checkpoint download failed");
            }
        } else {
            throw std::runtime_error("native draft producer is closed");
        }
    });
    if (rc == 0) return ckpt.release();
    // An earlier copy may still be using the image's buffers.
    (void)hipStreamSynchronize(draft->stream);
    return nullptr;
}

extern "C" int ink_draft_checkpoint_restore(InkDraft *draft, const InkDraftCheckpoint *ckpt,
                                           char *error, size_t len) {
    const int rc = guard(error, len, [&] {
        if (auto *d = std::get_if<DSparkDrafter>(&draft->producer)) {
            const auto *state = std::get_if<DSparkDrafter::Checkpoint>(&ckpt->state);
            if (state == nullptr) throw std::runtime_error("DSpark draft cannot restore a DFlash2 checkpoint");
            if (!d->restore_checkpoint(*state)) throw std::runtime_error("DSpark checkpoint upload failed");
        } else if (auto *d = std::get_if<DFlash2Drafter>(&draft->producer)) {
            const auto *state = std::get_if<DFlash2Drafter::Checkpoint>(&ckpt->state);
            if (state == nullptr) throw std::runtime_error("DFlash2 draft cannot restore a DSpark checkpoint");
            if (!d->restore_checkpoint(*state)) throw std::runtime_error("DFlash2 checkpoint upload failed");
        } else {
            throw std::runtime_error("native draft producer is closed");
        }
        check(hipGetLastError());
    });
    if (rc != 0) (void)hipStreamSynchronize(draft->stream);
    return rc;
}

extern "C" void ink_draft_checkpoint_close(InkDraftCheckpoint *ckpt) { delete ckpt; }
