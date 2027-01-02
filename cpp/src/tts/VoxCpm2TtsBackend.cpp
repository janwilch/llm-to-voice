#include "VoxCpm2TtsBackend.hpp"

#include "Parentheses.hpp"
#include "../llmvoice.h"
#include "../logging/Log.hpp"

#include "llama-cpp.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
// 6.25 frames per second of audio, plus the voice sample and the text
constexpr uint32_t CONTEXT_SIZE = 4096;
// less than the model's default of 2.0: fewer artifacts in a listening test, see #9
constexpr float GUIDANCE = 1.5f;
// spoken once to design a voice; every later text is a clone of it, which keeps the voice the same
constexpr const char* DESIGN_TEXT = "The old lighthouse has guided ships along this coast for more than a hundred years.";
constexpr const char* WARMUP_TEXT = "This is a short warmup sentence.";

using Clock = std::chrono::steady_clock;

double secondsSince(const Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

class VoxCpm2TtsBackend : public ITtsBackend {
    // declared in this order: each one uses those before it
    llama_model_ptr _model;
    llama_context_ptr _context;
    mtmd::context_ptr _mtmd;
    mtmd_helper::gen_audio _generator;

    mtmd::bitmap_ptr _voice;
    uint32_t _seed = UINT32_MAX;

    std::atomic<bool> _cancelled = false;

    /// @brief Receives new audio in the requested format. Returns false to stop the generation.
    using AudioOutput = std::function<bool(std::span<const char>)>;

    /// @param voice The voice to clone; nullptr = none.
    /// @param stream true: PCM in small chunks. false: a complete WAV file in one piece.
    void generate(const std::string& text, mtmd_bitmap* voice, const uint32_t seed, const bool stream, const AudioOutput& output) {
        mtmd_helper_gen_audio_inp input = mtmd_helper_gen_audio_inp_default();
        input.prompt = text.c_str();
        input.prompt_len = text.size();
        input.speaker_ref = voice;
        input.seed = seed;
        input.cfg_scale = GUIDANCE;
        input.stream = stream;
        input.out_type = stream ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;

        if (_generator.set_input(&input) != 0) {
            throw std::runtime_error("VoxCPM2 rejected the text or the voice");
        }

        int32_t remaining;
        while ((remaining = _generator.step_prompt(static_cast<int32_t>(llama_n_batch(_context.get())))) > 0) {}
        if (remaining < 0) {
            throw std::runtime_error("VoxCPM2 failed to process the text");
        }

        const auto emit = [&] {
            int32_t sampleRate = 0;
            const char* data = nullptr;
            size_t size = 0;
            if (_generator.get_output(&sampleRate, &data, &size) != 0) {
                throw std::runtime_error("VoxCPM2 failed to return audio");
            }
            return size == 0 || output({ data, size });
        };

        bool stop = false;
        while (!stop) {
            // the backbone samples no tokens, and the generator keeps its hidden state itself
            const float* hiddenState = nullptr;
            if (_generator.step_gen(LLAMA_TOKEN_NULL, nullptr, &hiddenState, &stop) != 0) {
                throw std::runtime_error("VoxCPM2 failed to generate audio");
            }
            if (stream && !emit()) {
                return;
            }
        }

        if (_generator.flush() != 0) {
            throw std::runtime_error("VoxCPM2 failed to decode audio");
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

    void requireVoice() const {
        if (!_voice) {
            throw std::runtime_error("no voice set");
        }
    }

public:
    VoxCpm2TtsBackend(const std::string& modelPath, const std::string& mmprojPath) {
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
        if (info.type != MTMD_GEN_AUDIO_TYPE_VOXCPM2) {
            throw std::runtime_error(std::format("not a VoxCPM2 mmproj: {}", mmprojPath));
        }
        if (info.sample_rate != LLMVOICE_PCM_SAMPLE_RATE || info.n_channels != 1) {
            throw std::runtime_error(std::format("unsupported TTS output: {} Hz, {} channels", info.sample_rate, info.n_channels));
        }

        _generator.init(_context.get(), _mtmd.get());
        if (!_generator.valid()) {
            throw std::runtime_error("failed to init the audio generation");
        }
    }

    /// @copydoc ITtsBackend::createVoiceDesignContext
    void createVoiceDesignContext(const int64_t seed, const std::string& instruct) override {
        // the description ends at the first closing parenthesis
        std::string description = instruct;
        std::erase_if(description, [](const char c) { return c == '(' || c == ')'; });
        if (description.find_first_not_of(" \t\r\n") == std::string::npos) {
            throw std::runtime_error("the voice description must not be empty");
        }

        const auto start = Clock::now();
        const uint32_t modelSeed = seed < 0 ? UINT32_MAX : static_cast<uint32_t>(seed % UINT32_MAX);

        mtmd::bitmap_ptr voice;
        generate(std::format("({}){}", description, DESIGN_TEXT), nullptr, modelSeed, false, [&](const std::span<const char> wav) {
            voice = toVoice(wav);
            return true;
        });
        if (!voice) {
            throw std::runtime_error("no audio was generated for the voice");
        }

        _voice = std::move(voice);
        _seed = modelSeed;
        logLineToFile(std::format("[llmvoice] voice designed in {:.2f} s", secondsSince(start)));
    }

    /// @copydoc ITtsBackend::createBaseContext
    void createBaseContext(const std::string& wavPath) override {
        std::ifstream file(wavPath, std::ios::binary);
        if (!file) {
            throw std::runtime_error(std::format("sample WAV does not exist or is not readable: {}", wavPath));
        }
        const std::vector<char> wav { std::istreambuf_iterator(file), {} };

        _voice = toVoice(wav);
        _seed = UINT32_MAX;
    }

    /// @copydoc ITtsBackend::warmup
    void warmup() override {
        requireVoice();
        generate(WARMUP_TEXT, _voice.get(), _seed, true, [](std::span<const char>) { return true; });
    }

    /// @copydoc ITtsBackend::synthesizeToBuffer
    void synthesizeToBuffer(const std::string& text, SpscRingBuffer<float>& buffer) override {
        requireVoice();

        const std::string spoken = replaceParentheses(text);
        if (spoken.empty()) {
            return;
        }

        const auto start = Clock::now();
        double firstAudio = 0;
        double waiting = 0; // for the playback, not part of the generation
        size_t total = 0;

        generate(spoken, _voice.get(), _seed, true, [&](const std::span<const char> pcm) {
            if (total == 0) {
                firstAudio = secondsSince(start);
            }

            const auto* samples = reinterpret_cast<const float*>(pcm.data());
            const size_t count = pcm.size() / sizeof(float);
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

std::unique_ptr<ITtsBackend> createVoxCpm2TtsBackend(const std::string& modelPath, const std::string& mmprojPath) {
    return std::make_unique<VoxCpm2TtsBackend>(modelPath, mmprojPath);
}
