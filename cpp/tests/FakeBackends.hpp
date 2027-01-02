#pragma once

// Model-free stand-ins for the LLM and the TTS, following the contracts of ILlmBackend and ITtsBackend.
// Configure `script` only while no session is running. The atomics may be read at any time.

#include "../src/llm/ILlmBackend.hpp"
#include "../src/tts/ITtsBackend.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <mutex>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

/// @brief What a fake does once it has produced its regular output.
enum class Ending {
    Finish,
    Throw,
    /// @brief Hang like a long computation that only `cancel` can stop.
    WaitForCancel
};

/// @brief The cancel flag shared by both fakes.
class FakeCancel {
    std::atomic<bool> _cancelled = false;

public:
    void set() {
        _cancelled = true;
        _cancelled.notify_all();
    }

    void reset() { _cancelled = false; }
    void wait() const { _cancelled.wait(false); }
    explicit operator bool() const { return _cancelled; }

    void end(const Ending ending, const char* error) const {
        if (ending == Ending::Throw) {
            throw std::runtime_error(error);
        }
        if (ending == Ending::WaitForCancel) {
            wait();
        }
    }
};

/// @brief An LLM that "generates" scripted pieces.
class FakeLlmBackend : public ILlmBackend {
    FakeCancel _cancel;
    std::vector<ChatMessage> _history;

public:
    struct Script {
        std::vector<std::string> pieces;
        /// @brief Generated before the pieces.
        std::vector<std::string> reasoning = {};
        /// @brief Start over after the last piece, until cancelled.
        bool repeat = false;
        Ending ending = Ending::Finish;
    } script;

    /// @brief Answer pieces accepted by the session so far.
    std::atomic<size_t> pushed = 0;

    void warmup() override {}

    void createFreshContext(const std::string&, const std::vector<ChatMessage>& messages) override { _history = messages; }
    void addMessage(ChatMessage message) override { _history.push_back(std::move(message)); }
    [[nodiscard]] std::span<const ChatMessage> messages() const override { return _history; }

    void synthesize(const std::string&, const LlmOutput& output, bool, int32_t) override {
        for (const std::string& piece : script.reasoning) {
            output({ .text = piece, .reasoning = true });
        }

        do {
            for (const std::string& piece : script.pieces) {
                // like the real backend, stops on `cancel` only, not because the queue was closed
                if (_cancel) {
                    return;
                }
                if (output({ .text = piece })) {
                    ++pushed;
                }
            }
        } while (script.repeat);

        _cancel.end(script.ending, "fake LLM error");
    }

    [[nodiscard]] bool isThinking() const override { return false; }
    void cancel() override { _cancel.set(); }
    void resetCancel() override { _cancel.reset(); }
};

/// @brief A TTS that "speaks" every text as a sine tone of fixed length.
class FakeTtsBackend : public ITtsBackend {
    FakeCancel _cancel;
    mutable std::mutex _mutex;
    std::vector<std::string> _spoken; // guarded by _mutex

public:
    struct Script {
        size_t framesPerText = 100;
        /// @brief Applies to the text with this index; all others finish normally.
        size_t endingAt = 0;
        Ending ending = Ending::Finish;
    } script;

    /// @brief Texts whose tone is completely written.
    std::atomic<size_t> finished = 0;
    /// @brief Whether a write ever found the buffer full.
    std::atomic<bool> bufferWasFull = false;

    /// @brief All texts received so far.
    [[nodiscard]] std::vector<std::string> spoken() const {
        std::lock_guard lock(_mutex);
        return _spoken;
    }

    void createVoiceDesignContext(int64_t, const std::string&) override {}
    void createBaseContext(const std::string&, const std::string&) override {}
    void warmup() override {}

    void synthesizeToBuffer(const std::string& text, SpscRingBuffer<float>& buffer) override {
        size_t index;
        {
            std::lock_guard lock(_mutex);
            index = _spoken.size();
            _spoken.push_back(text);
        }

        for (size_t frame = 0; frame < script.framesPerText;) {
            if (_cancel) {
                return;
            }

            // 440 Hz at 48 kHz, offset by one frame so that no tone starts with silence
            const float sample = 0.5f * std::sin(2 * std::numbers::pi_v<float> * 440 * static_cast<float>(frame + 1) / 48000);
            if (buffer.write(&sample, 1) == 1) {
                ++frame;
            }
            else {
                bufferWasFull = true;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        if (index == script.endingAt) {
            _cancel.end(script.ending, "fake TTS error");
        }
        ++finished;
    }

    void cancel() override { _cancel.set(); }
    void resetCancel() override { _cancel.reset(); }
};
