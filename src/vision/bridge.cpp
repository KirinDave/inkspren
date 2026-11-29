// C ABI shim over the pinned llama.cpp mtmd build for Inkling's vision projector.
//
// src/vision.rs validates the compressed image, its MIME type and its dimensions
// before anything allocates pixels; this shim decodes that one buffer with the
// stb decoder mtmd carries, runs the projector graph on the CPU, and hands back
// the row-major projected latents.

#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>

namespace {

// Largest projector row width accepted, so a corrupt mmproj cannot make a copy
// length wrap. Inkling 2 Mini's residual width is 2304.
constexpr uint32_t MAX_WIDTH = 1u << 16;
// A rejected encode carries at most this much of what the library logged.
constexpr size_t LOG_LIMIT = 4096;

// Only warnings and errors are kept: a projector load or an encode dumps
// megabytes of per-tensor lines that say nothing about a failure.
thread_local std::string * log_capture = nullptr;

void capture_log(ggml_log_level level, const char * text, void * /*user_data*/) {
    if (log_capture == nullptr || text == nullptr) return;
    if (level != GGML_LOG_LEVEL_ERROR && level != GGML_LOG_LEVEL_WARN) return;
    log_capture->append(text);
    if (log_capture->size() > LOG_LIMIT) {
        log_capture->erase(0, log_capture->size() - LOG_LIMIT);
    }
}

// Routes llama.cpp and mtmd logging into the calling thread's scope.
struct capture_scope {
    std::string text;
    capture_scope() { log_capture = &text; }
    capture_scope(const capture_scope &) = delete;
    capture_scope & operator=(const capture_scope &) = delete;
    ~capture_scope() { log_capture = nullptr; }
};

void report(char * err, size_t cap, const std::string & message, const std::string & log) {
    if (err == nullptr || cap == 0) return;
    std::string text = message;
    if (!log.empty()) {
        text += ": ";
        text += log;
        while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
    }
    std::snprintf(err, cap, "%s", text.c_str());
}

// Reads the mmproj's header so the latents' width never has to be guessed: the
// text model is loaded vocabulary-only, so it has no embedding width of its own.
struct gguf_reader {
    FILE * file = nullptr;
    bool ok = true;

    ~gguf_reader() { if (file != nullptr) std::fclose(file); }

    bool read(void * dst, size_t n) {
        if (ok && std::fread(dst, 1, n, file) != n) ok = false;
        return ok;
    }
    bool skip(uint64_t n) {
        char scratch[4096];
        while (ok && n > 0) {
            const size_t chunk = n < sizeof(scratch) ? static_cast<size_t>(n) : sizeof(scratch);
            read(scratch, chunk);
            n -= chunk;
        }
        return ok;
    }
    bool u8(uint8_t * out) { return read(out, sizeof(*out)); }
    bool u32(uint32_t * out) { return read(out, sizeof(*out)); }
    bool u64(uint64_t * out) { return read(out, sizeof(*out)); }
    bool string(std::string * keep) {
        uint64_t n = 0;
        if (!u64(&n)) return false;
        if (n > (1u << 20)) { ok = false; return false; }
        if (keep == nullptr) return skip(n);
        keep->resize(static_cast<size_t>(n));
        return read(keep->data(), static_cast<size_t>(n));
    }
    bool skip_value(uint32_t type, int depth) {
        switch (type) {
            case 0: case 1: case 7: return skip(1);
            case 2: case 3: return skip(2);
            case 4: case 5: case 6: return skip(4);
            case 10: case 11: case 12: return skip(8);
            case 8: return string(nullptr);
            case 9: {
                uint32_t element = 0;
                uint64_t count = 0;
                if (depth > 1 || !u32(&element) || !u64(&count) || count > (1u << 24)) {
                    ok = false;
                    return false;
                }
                for (uint64_t i = 0; i < count && ok; ++i) skip_value(element, depth + 1);
                return ok;
            }
            default: ok = false; return false;
        }
    }
};

struct mmproj_metadata {
    bool has_vision_encoder = false;
    uint32_t projection_dim = 0;
    std::string projector_type;
};

bool scan_mmproj(const char * path, mmproj_metadata * out, std::string * error) {
    gguf_reader reader;
    reader.file = std::fopen(path, "rb");
    if (reader.file == nullptr) {
        *error = std::string("cannot open projector ") + path;
        return false;
    }
    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!reader.read(magic, sizeof(magic)) || std::memcmp(magic, "GGUF", sizeof(magic)) != 0 ||
        !reader.u32(&version) || !reader.u64(&n_tensors) || !reader.u64(&n_kv)) {
        *error = std::string("projector is not a GGUF file: ") + path;
        return false;
    }
    if (version < 2 || version > 3 || n_kv > (1u << 20)) {
        *error = std::string("unsupported projector header in ") + path;
        return false;
    }
    for (uint64_t i = 0; i < n_kv && reader.ok; ++i) {
        std::string key;
        uint32_t type = 0;
        if (!reader.string(&key) || !reader.u32(&type)) break;
        if (key == "clip.vision.projection_dim" && type == 4) {
            reader.u32(&out->projection_dim);
        } else if (key == "clip.vision.projector_type" && type == 8) {
            reader.string(&out->projector_type);
        } else if (key == "clip.has_vision_encoder" && type == 7) {
            uint8_t value = 0;
            reader.read(&value, sizeof(value));
            out->has_vision_encoder = value != 0;
        } else {
            reader.skip_value(type, 0);
        }
    }
    if (!reader.ok) {
        *error = std::string("corrupt projector metadata in ") + path;
        return false;
    }
    return true;
}

std::string metadata_string(const llama_model * model, const char * key) {
    char buf[256];
    const int len = llama_model_meta_val_str(model, key, buf, sizeof(buf));
    if (len < 0) return std::string();
    return std::string(buf, static_cast<size_t>(len) < sizeof(buf) ? static_cast<size_t>(len) : sizeof(buf) - 1);
}

void configure_logging() {
    llama_log_set(capture_log, nullptr);
    mtmd_helper_log_set(capture_log, nullptr);
}

} // namespace

struct ink_vision {
    llama_model * model = nullptr;
    mtmd_context * mtmd = nullptr;
    size_t width = 0; // projected row width, from the projector metadata
};

extern "C" {

ink_vision * ink_vision_open(const char * target, const char * projector, size_t * out_width,
                             char * err, size_t err_cap) {
    capture_scope scope;
    if (target == nullptr || projector == nullptr || out_width == nullptr) {
        report(err, err_cap, "null path or output", scope.text);
        return nullptr;
    }
    static std::once_flag logging;
    std::call_once(logging, configure_logging);
    llama_backend_init();

    try {
        mmproj_metadata proj;
        std::string error;
        if (!scan_mmproj(projector, &proj, &error)) {
            report(err, err_cap, error, scope.text);
            return nullptr;
        }
        if (!proj.has_vision_encoder) {
            report(err, err_cap, "projector has no vision encoder", scope.text);
            return nullptr;
        }
        if (proj.projector_type != "inkling2v") {
            report(err, err_cap, "projector is '" + proj.projector_type +
                                 "', expected Inkling 2's 'inkling2v'", scope.text);
            return nullptr;
        }
        if (proj.projection_dim == 0 || proj.projection_dim > MAX_WIDTH) {
            report(err, err_cap, "projector reports an impossible row width of " +
                                 std::to_string(proj.projection_dim), scope.text);
            return nullptr;
        }

        llama_model_params model_params = llama_model_default_params();
        model_params.vocab_only = true; // only the tokenizer and the metadata are needed
        llama_model * model = llama_model_load_from_file(target, model_params);
        if (model == nullptr) {
            report(err, err_cap, std::string("could not load the vocabulary of ") + target, scope.text);
            return nullptr;
        }

        const std::string arch = metadata_string(model, "general.architecture");
        if (arch.empty()) {
            llama_model_free(model);
            report(err, err_cap, std::string("target has no architecture: ") + target, scope.text);
            return nullptr;
        }
        const std::string width_key = arch + ".embedding_length";
        const std::string width_text = metadata_string(model, width_key.c_str());
        const unsigned long target_width = width_text.empty() ? 0 : std::strtoul(width_text.c_str(), nullptr, 10);
        if (target_width == 0 || target_width > MAX_WIDTH) {
            llama_model_free(model);
            report(err, err_cap, "target reports no usable " + width_key, scope.text);
            return nullptr;
        }
        if (target_width != proj.projection_dim) {
            const std::string message = "projector writes " + std::to_string(proj.projection_dim) +
                                        "-wide rows but the target embeds " + std::to_string(target_width);
            llama_model_free(model);
            report(err, err_cap, message, scope.text);
            return nullptr;
        }

        mtmd_context_params params = mtmd_context_params_default();
        params.use_gpu = false;
        params.print_timings = false;
        params.warmup = false;
        params.n_threads = 4;

        mtmd_context * ctx = mtmd_init_from_file(projector, model, params);
        if (ctx == nullptr) {
            llama_model_free(model);
            report(err, err_cap, std::string("could not load projector ") + projector, scope.text);
            return nullptr;
        }
        if (!mtmd_support_vision(ctx)) {
            mtmd_free(ctx);
            llama_model_free(model);
            report(err, err_cap, "projector does not support vision input", scope.text);
            return nullptr;
        }

        auto * vision = new ink_vision();
        vision->model = model;
        vision->mtmd = ctx;
        vision->width = proj.projection_dim;
        *out_width = vision->width;
        return vision;
    } catch (const std::exception & error) {
        report(err, err_cap, error.what(), scope.text);
    } catch (...) {
        report(err, err_cap, "unknown failure while loading the projector", scope.text);
    }
    return nullptr;
}

void ink_vision_close(ink_vision * vision) {
    if (vision == nullptr) return;
    if (vision->mtmd != nullptr) mtmd_free(vision->mtmd);
    if (vision->model != nullptr) llama_model_free(vision->model);
    delete vision;
}

// Decodes one compressed PNG/JPEG and projects it. `image_width`/`image_height`
// are the dimensions Rust already read from the header, and are checked against
// what the decoder actually produced.
int ink_vision_encode(ink_vision * vision, const unsigned char * data, size_t len,
                      uint32_t image_width, uint32_t image_height,
                      float ** out, size_t * out_rows, size_t * out_width,
                      char * err, size_t err_cap) {
    capture_scope scope;
    if (vision == nullptr || data == nullptr || len == 0 || out == nullptr || out_rows == nullptr ||
        out_width == nullptr || image_width == 0 || image_height == 0) {
        report(err, err_cap, "invalid encode arguments", scope.text);
        return 1;
    }
    *out = nullptr;
    *out_rows = 0;
    *out_width = 0;

    mtmd_bitmap * bitmap = nullptr;
    mtmd_input_chunks * chunks = nullptr;
    try {
        mtmd_helper_bitmap_wrapper wrapper = mtmd_helper_bitmap_init_from_buf(
            vision->mtmd, data, len, false /*placeholder*/, mtmd_helper_init_opt_default());
        if (wrapper.video_ctx != nullptr) {
            report(err, err_cap, "projector treated the image buffer as a video", scope.text);
            mtmd_helper_video_free(wrapper.video_ctx);
            return 1;
        }
        bitmap = wrapper.bitmap;
        if (bitmap == nullptr) {
            report(err, err_cap, "could not decode the image", scope.text);
            return 1;
        }
        if (mtmd_bitmap_is_audio(bitmap)) {
            report(err, err_cap, "buffer is audio, not an image", scope.text);
            mtmd_bitmap_free(bitmap);
            return 1;
        }
        if (mtmd_bitmap_get_nx(bitmap) != image_width || mtmd_bitmap_get_ny(bitmap) != image_height) {
            report(err, err_cap, "decoded image is " + std::to_string(mtmd_bitmap_get_nx(bitmap)) + "x" +
                                 std::to_string(mtmd_bitmap_get_ny(bitmap)) + ", the header declared " +
                                 std::to_string(image_width) + "x" + std::to_string(image_height),
                   scope.text);
            mtmd_bitmap_free(bitmap);
            return 1;
        }

        chunks = mtmd_input_chunks_init();
        const char * marker = mtmd_default_marker();
        const mtmd_input_text text = {marker, std::strlen(marker), false /*add_special*/, true /*parse_special*/};
        const mtmd_bitmap * bitmaps[1] = {bitmap};
        const int32_t tokenized = mtmd_tokenize(vision->mtmd, chunks, &text, bitmaps, 1);
        if (tokenized != 0) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bitmap);
            report(err, err_cap, "projector could not tokenize the image (mtmd_tokenize returned " +
                                 std::to_string(tokenized) + ")", scope.text);
            return 1;
        }

        const mtmd_input_chunk * image_chunk = nullptr;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
            if (image_chunk != nullptr) {
                mtmd_input_chunks_free(chunks);
                mtmd_bitmap_free(bitmap);
                report(err, err_cap, "projector produced more than one image chunk", scope.text);
                return 1;
            }
            image_chunk = chunk;
        }
        if (image_chunk == nullptr) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bitmap);
            report(err, err_cap, "projector produced no image chunk", scope.text);
            return 1;
        }
        mtmd_bitmap_free(bitmap);
        bitmap = nullptr;

        if (mtmd_encode_chunk(vision->mtmd, image_chunk) != 0) {
            mtmd_input_chunks_free(chunks);
            report(err, err_cap, "projector encode failed", scope.text);
            return 1;
        }
        const float * embd = mtmd_get_output_embd(vision->mtmd);
        const size_t rows = mtmd_input_chunk_get_n_tokens(image_chunk);
        const size_t width = vision->width;
        const bool size_ok = embd != nullptr && rows > 0 && rows <= (1u << 20);
        mtmd_input_chunks_free(chunks);
        if (!size_ok) {
            report(err, err_cap, "projector produced no usable embedding rows", scope.text);
            return 1;
        }

        const size_t len_out = rows * width;
        auto * latents = static_cast<float *>(std::malloc(len_out * sizeof(float)));
        if (latents == nullptr) {
            report(err, err_cap, "could not allocate " + std::to_string(rows) + "x" +
                                 std::to_string(width) + " latents", scope.text);
            return 1;
        }
        std::memcpy(latents, embd, len_out * sizeof(float));
        *out = latents;
        *out_rows = rows;
        *out_width = width;
        return 0;
    } catch (const std::exception & error) {
        if (bitmap != nullptr) mtmd_bitmap_free(bitmap);
        if (chunks != nullptr) mtmd_input_chunks_free(chunks);
        report(err, err_cap, error.what(), scope.text);
    } catch (...) {
        if (bitmap != nullptr) mtmd_bitmap_free(bitmap);
        if (chunks != nullptr) mtmd_input_chunks_free(chunks);
        report(err, err_cap, "unknown failure while encoding the image", scope.text);
    }
    return 1;
}

void ink_vision_release(float * latents) {
    std::free(latents);
}

} // extern "C"
