#include "MtmdTtsBackend.hpp"

#include "Parentheses.hpp"
#include "../helpers/FileTools.hpp"
#include "../llmvoice.h"
#include "../logging/Log.hpp"

#include "chat.h"
#include "llama-cpp.h"
#include "mtmd-helper.h"
#include "mtmd.h"
#include "sampling.h"

#include <atomic>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
// a few minutes of audio for the models so far, plus the voice sample and the text
constexpr uint32_t CONTEXT_SIZE = 4096;
// spoken once to design a voice; every later text is a clone of it, which keeps the voice the same
constexpr const char* DESIGN_TEXT = "The old lighthouse has guided ships along this coast for more than a hundred years.";
constexpr const char* WARMUP_TEXT = "This is a short warmup sentence.";

using Clock = std::chrono::steady_clock;

double secondsSince(const Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

enum class Transcript { Ignored, Optional, Required };

/// @brief What sets a model apart and cannot be read from its files. The defaults suit most models.
struct ModelTraits {
    /// @brief Whether "(description)text" speaks the text with the described voice.
    bool describesVoices = false;
    /// @brief Whether text in parentheses is taken for an instruction instead of being spoken.
    bool hidesParentheses = false;
    /// @brief The use of the transcript of a voice sample.
    Transcript transcript = Transcript::Optional;
    /// @brief Classifier-free guidance. 0 = default of the model.
    float guidance = 0;
};

ModelTraits traitsOf(const mtmd_gen_audio_type type) {
    switch (type) {
        case MTMD_GEN_AUDIO_TYPE_VOXCPM2:
            return {
                .describesVoices = true,
                .hidesParentheses = true,
                .transcript = Transcript::Ignored,
                // less than the model's default of 2.0: fewer artifacts in a listening test, see #9
                .guidance = 1.5f
            };
        case MTMD_GEN_AUDIO_TYPE_REVERB:
            return { .transcript = Transcript::Required };
        default:
            return {};
    }
}

/// @brief The sampling settings that the model recommends in its metadata, otherwise the defaults of llama.cpp.
common_params_sampling samplingOf(const llama_model* model) {
    common_params_sampling params;

    const auto read = [&]<typename T>(const llama_model_meta_key key, T& value) {
        char text[64] = {};
        if (llama_model_meta_val_str(model, llama_model_meta_key_str(key), text, sizeof(text)) > 0) {
            if constexpr (std::integral<T>) {
                value = static_cast<T>(std::strtol(text, nullptr, 10));
            }
            else {
                value = std::strtof(text, nullptr);
            }
        }
    };
    read(LLAMA_MODEL_META_KEY_SAMPLING_TOP_K, params.top_k);
    read(LLAMA_MODEL_META_KEY_SAMPLING_TOP_P, params.top_p);
    read(LLAMA_MODEL_META_KEY_SAMPLING_MIN_P, params.min_p);
    read(LLAMA_MODEL_META_KEY_SAMPLING_TEMP, params.temp);
    read(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N, params.penalty_last_n);
    read(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT, params.penalty_repeat);

    return params;
}

class MtmdTtsBackend : public ITtsBackend {
    /// @brief A voice to clone.
    struct Voice {
        /// @brief nullptr = the only voice of the model.
        mtmd::bitmap_ptr sample;
        /// @brief May be empty.
        std::string transcript;
        /// @brief Name of a predefined voice, otherwise empty.
        std::string name;
        uint32_t seed = UINT32_MAX; // = random
    };

    // declared in this order: each one uses those before it
    llama_model_ptr _model;
    llama_context_ptr _context;
    mtmd::context_ptr _mtmd;
    mtmd_helper::gen_audio _generator;

    common_chat_templates_ptr _templates;
    common_params_sampling _sampling;
    ModelTraits _traits;
    int32_t _sampleRate = 0;

    std::optional<Voice> _voice;

    std::atomic<bool> _cancelled = false;

    /// @brief Receives new audio in the requested format, which can be empty. Returns false to stop the generation.
    using AudioOutput = std::function<bool(std::span<const char>)>;

    /// @brief The text in the format of the model.
    [[nodiscard]] std::string toPrompt(const std::string& text, const std::string& voiceName) const {
        const auto toPhonemes = [&](const std::string& word) {
            char phonemes[512];
            return mtmd_gen_audio_g2p(_mtmd.get(), word.c_str(), phonemes, sizeof(phonemes)) > 0 ? std::string(phonemes) : std::string();
        };
        const std::string prompt = common_chat_get_tts_prompt(_templates.get(), text, "", voiceName, toPhonemes);
        // most models have no template for speech and take the plain text
        return prompt.empty() ? text : prompt;
    }

    /// @param stream true: PCM in small chunks. false: a complete WAV file in one piece.
    void generate(const std::string& text, const Voice& voice, const bool stream, const AudioOutput& output) {
        const std::string prompt = toPrompt(text, voice.name);

        mtmd_helper_gen_audio_inp input = mtmd_helper_gen_audio_inp_default();
        input.prompt = prompt.c_str();
        input.prompt_len = prompt.size();
        input.speaker_ref = voice.sample.get();
        input.speaker_ref_text = voice.transcript.empty() ? nullptr : voice.transcript.c_str();
        input.top_k = _sampling.top_k;
        input.top_p = _sampling.top_p;
        input.seed = voice.seed;
        input.cfg_scale = _traits.guidance;
        input.stream = stream;
        input.out_type = stream ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;

        // most models start at position 0, but do not remove the previous text themselves
        llama_memory_clear(llama_get_memory(_context.get()), true);

        if (_generator.set_input(&input) != 0) {
            throw std::runtime_error("the TTS model rejected the text or the voice");
        }

        int32_t remaining;
        while ((remaining = _generator.step_prompt(static_cast<int32_t>(llama_n_batch(_context.get())))) > 0) {}
        if (remaining < 0) {
            throw std::runtime_error("the TTS model failed to process the text");
        }

        common_params_sampling sampling = _sampling;
        sampling.seed = voice.seed;
        const common_sampler_ptr sampler(common_sampler_init(_model.get(), sampling));
        if (!sampler) {
            throw std::runtime_error("failed to init the sampler of the TTS model");
        }

        // models without audio tokens ignore it and only use the hidden state
        const auto sample = [&] {
            const llama_token token = common_sampler_sample(sampler.get(), _context.get(), -1);
            common_sampler_accept(sampler.get(), token, true);
            return token;
        };

        const auto emit = [&] {
            int32_t sampleRate = 0;
            const char* data = nullptr;
            size_t size = 0;
            if (_generator.get_output(&sampleRate, &data, &size) != 0) {
                throw std::runtime_error("the TTS model failed to return audio");
            }
            return output({ data, size });
        };

        llama_token token = sample();
        const float* hiddenState = llama_get_embeddings_ith(_context.get(), -1);
        bool stop = false;
        const int32_t maxFrames = _generator.max_frames(0);
        for (int32_t frame = 0; !stop && frame < maxFrames; frame++) {
            const float* next = nullptr;
            if (_generator.step_gen(token, hiddenState, &next, &stop) != 0) {
                throw std::runtime_error("the TTS model failed to generate audio");
            }
            if (stream && !emit()) {
                return;
            }
            if (next == nullptr) {
                break; // finished without another frame
            }
            if (!stop) {
                hiddenState = next;
                token = sample();
            }
        }

        if (_generator.flush() != 0) {
            throw std::runtime_error("the TTS model failed to decode audio");
        }
        emit();
    }

    /// @throws std::runtime_error if `wav` is not a supported audio file.
    [[nodiscard]] mtmd::bitmap_ptr toVoice(const std::span<const char> wav) const {
        const auto wrapper = mtmd_helper_bitmap_init_from_buf(_mtmd.get(), reinterpret_cast<const unsigned char*>(wav.data()), wav.size(), false, mtmd_helper_init_opt_default());
        mtmd::bitmap_ptr voice(wrapper.bitmap);
        if (!voice || !mtmd_bitmap_is_audio(voice.get())) {
            throw std::runtime_error("the voice sample is not a supported audio file");
        }
        return voice;
    }

    [[nodiscard]] const Voice& requireVoice() const {
        if (!_voice) {
            throw std::runtime_error("no voice set");
        }
        return *_voice;
    }

public:
    MtmdTtsBackend(const std::string& modelPath, const std::string& mmprojPath) {
        _model.reset(llama_model_load_from_file(modelPath.c_str(), llama_model_default_params()));
        if (!_model) {
            throw std::runtime_error(std::format("failed to load TTS model: {}", modelPath));
        }

        llama_context_params contextParams = llama_context_default_params();
        contextParams.n_ctx = CONTEXT_SIZE;
        // the audio is generated from the hidden states
        contextParams.embeddings = true;
        contextParams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        contextParams.n_batch = contextParams.n_ubatch;
        _context.reset(llama_init_from_model(_model.get(), contextParams));
        if (!_context) {
            throw std::runtime_error(std::format("failed to init context from TTS model: {}", modelPath));
        }

        _mtmd.reset(mtmd_init_from_file(mmprojPath.c_str(), _model.get(), mtmd_context_params_default()));
        if (!_mtmd) {
            throw std::runtime_error(std::format("failed to load TTS mmproj: {}", mmprojPath));
        }

        const mtmd_gen_audio_info info = mtmd_gen_audio_get_info(_mtmd.get());
        // stereo: models for songs. Moshi: translates speech in real time.
        if (info.type == MTMD_GEN_AUDIO_TYPE_NONE || info.type == MTMD_GEN_AUDIO_TYPE_MOSHI || info.n_channels != 1) {
            throw std::runtime_error(std::format("not a text-to-speech model: {}", mmprojPath));
        }

        _generator.init(_context.get(), _mtmd.get());
        if (!_generator.valid()) {
            throw std::runtime_error("failed to init the audio generation");
        }

        _templates = common_chat_templates_init(_model.get(), "");
        _sampling = samplingOf(_model.get());
        _traits = traitsOf(info.type);
        _sampleRate = info.sample_rate;

        if (info.n_voices > 0) {
            const char* name = mtmd_gen_audio_voice_name(_mtmd.get(), 0);
            _voice = Voice { .sample = mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(_mtmd.get(), name)), .name = name };
        }
        else if (!_traits.describesVoices && !mtmd_support_audio(_mtmd.get())) {
            _voice = Voice {}; // the model has a single voice
        }

        logLineToFile(std::format("[llmvoice] TTS model: {}, {} Hz", std::filesystem::path(modelPath).filename().string(), _sampleRate));
    }

    /// @copydoc ITtsBackend::createVoiceDesignContext
    void createVoiceDesignContext(const int64_t seed, const std::string& instruct) override {
        if (!_traits.describesVoices) {
            throw std::runtime_error("the TTS model cannot design a voice from a description, only VoxCPM2 can: use a voice sample instead");
        }

        // the description ends at the first closing parenthesis
        std::string description = instruct;
        std::erase_if(description, [](const char c) { return c == '(' || c == ')'; });
        if (description.find_first_not_of(" \t\r\n") == std::string::npos) {
            throw std::runtime_error("the voice description must not be empty");
        }

        const auto start = Clock::now();
        const Voice none { .seed = seed < 0 ? UINT32_MAX : static_cast<uint32_t>(seed % UINT32_MAX) };
        Voice designed { .seed = none.seed };

        generate(std::format("({}){}", description, DESIGN_TEXT), none, false, [&](const std::span<const char> wav) {
            designed.sample = toVoice(wav);
            return true;
        });
        if (_traits.transcript != Transcript::Ignored) {
            designed.transcript = DESIGN_TEXT;
        }

        _voice = std::move(designed);
        logLineToFile(std::format("[llmvoice] voice designed in {:.2f} s", secondsSince(start)));
    }

    /// @copydoc ITtsBackend::createBaseContext
    void createBaseContext(const std::string& wavPath, const std::string& transcriptPath) override {
        if (!mtmd_support_audio(_mtmd.get())) {
            throw std::runtime_error("the TTS model cannot clone a voice");
        }

        std::ifstream file(wavPath, std::ios::binary);
        if (!file) {
            throw std::runtime_error(std::format("sample WAV does not exist or is not readable: {}", wavPath));
        }
        const std::vector<char> wav { std::istreambuf_iterator(file), {} };

        Voice voice { .sample = toVoice(wav) };
        if (!transcriptPath.empty() && _traits.transcript != Transcript::Ignored) {
            voice.transcript = readFileText(transcriptPath);
        }
        if (voice.transcript.empty() && _traits.transcript == Transcript::Required) {
            throw std::runtime_error("the TTS model needs the transcript of the voice sample");
        }

        _voice = std::move(voice);
    }

    /// @copydoc ITtsBackend::warmup
    void warmup() override {
        generate(WARMUP_TEXT, requireVoice(), true, [](std::span<const char>) { return true; });
    }

    /// @copydoc ITtsBackend::synthesizeToBuffer
    void synthesizeToBuffer(const std::string& text, SpscRingBuffer<float>& buffer) override {
        const Voice& voice = requireVoice();

        const std::string spoken = _traits.hidesParentheses ? replaceParentheses(text) : text;
        if (spoken.empty()) {
            return;
        }

        const auto start = Clock::now();
        double firstAudio = 0;
        double waiting = 0; // for the playback, not part of the generation
        size_t total = 0;

        const mtmd_helper::resampler_ptr resampler(mtmd_helper_resampler_init(_sampleRate, LLMVOICE_PCM_SAMPLE_RATE));
        if (!resampler) {
            throw std::runtime_error(std::format("failed to resample from {} Hz", _sampleRate));
        }

        generate(spoken, voice, true, [&](const std::span<const char> pcm) {
            if (pcm.empty()) {
                return !_cancelled;
            }

            const float* samples = nullptr;
            const int64_t resampled = mtmd_helper_resampler_process(resampler.get(), reinterpret_cast<const float*>(pcm.data()), pcm.size() / sizeof(float), &samples);
            if (resampled < 0) {
                throw std::runtime_error("failed to resample the audio");
            }

            const auto count = static_cast<size_t>(resampled);
            if (total == 0) {
                firstAudio = secondsSince(start);
            }
            total += count;

            size_t done = 0;
            while (!_cancelled) {
                done += buffer.write(samples + done, count - done);
                if (done == count) {
                    return true;
                }
                // TTS doesn't need to run in real-time - sleep while buffer is full
                const auto waitStart = Clock::now();
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                waiting += secondsSince(waitStart);
            }
            return false;
        });

        if (total > 0 && !_cancelled) {
            const double audio = static_cast<double>(total) / LLMVOICE_PCM_SAMPLE_RATE;
            logLineToFile(std::format("[llmvoice] TTS: {:.2f} s of audio, first after {:.2f} s, RTF {:.2f}", audio, firstAudio, (secondsSince(start) - waiting) / audio));
        }
    }

    /// @copydoc ITtsBackend::cancel
    void cancel() override {
        _cancelled = true;
    }

    /// @copydoc ITtsBackend::resetCancel
    void resetCancel() override {
        _cancelled = false;
    }
};
}

std::unique_ptr<ITtsBackend> createMtmdTtsBackend(const std::string& modelPath, const std::string& mmprojPath) {
    return std::make_unique<MtmdTtsBackend>(modelPath, mmprojPath);
}
