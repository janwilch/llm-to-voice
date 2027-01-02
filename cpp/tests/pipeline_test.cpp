// Pins the pipeline behind the C API (threads, cancellation, errors, text/audio
// sync), with fake backends instead of models.

#include "../src/LlmvoiceInternal.hpp"
#include "FakeBackends.hpp"

#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using Texts = std::vector<std::string>;
using namespace std::chrono_literals;

namespace {
/// @brief Waits for another thread to get somewhere.
/// @return `false` if that did not happen in time.
bool eventually(const std::function<bool()>& condition) {
    const std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::now() + 10s;
    while (!condition()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

/// @brief A handle with fake backends, which splits after every sentence.
struct Fixture {
    FakeLlmBackend* llm;
    FakeTtsBackend* tts;
    std::unique_ptr<LlmvoiceHandle, decltype(&llmvoiceDestroy)> owner { nullptr, llmvoiceDestroy };
    LlmvoiceHandle* handle;

    explicit Fixture(SegmentFunction segment = {}) {
        auto fakeLlm = std::make_unique<FakeLlmBackend>();
        auto fakeTts = std::make_unique<FakeTtsBackend>();
        llm = fakeLlm.get();
        tts = fakeTts.get();
        handle = createHandleWithBackends(std::move(fakeLlm), std::move(fakeTts), std::move(segment));
        owner.reset(handle);
        llmvoiceSetSegmenterConfig(handle, 0, 0);
    }

    [[nodiscard]] bool submitPipeline() const { return llmvoiceSubmitPipeline(handle, "prompt", false, 1024) == 0; }
    [[nodiscard]] bool submitLlm(const bool segment) const { return llmvoiceSubmitLlm(handle, "prompt", segment, false, 1024) == 0; }

    [[nodiscard]] std::string pollText(const size_t maxBytes = 4096) const {
        std::string text(maxBytes, '\0');
        text.resize(llmvoicePollText(handle, text.data(), maxBytes));
        return text;
    }

    [[nodiscard]] std::string pollReasoning(const size_t maxBytes = 4096) const {
        std::string text(maxBytes, '\0');
        text.resize(llmvoicePollReasoning(handle, text.data(), maxBytes));
        return text;
    }

    /// @return Number of frames read.
    [[nodiscard]] size_t pollPcm(const size_t maxFrames = 4096) const {
        std::vector<float> pcm(maxFrames);
        return llmvoicePollPcm(handle, pcm.data(), maxFrames);
    }

    struct Output {
        std::string text;
        size_t frames = 0;
        std::string error;
    };

    /// @brief Polls like a client until the session is done.
    [[nodiscard]] Output drain() const {
        Output output;
        REQUIRE(eventually([&] {
            output.text += pollText();
            output.frames += pollPcm();
            return llmvoiceIsDone(handle);
        }));
        output.error = llmvoiceLastError();
        return output;
    }

    /// @brief Cancels (a hang runs into the ctest timeout) and checks that the handle is still usable.
    void checkCancel() const {
        llmvoiceCancel(handle);
        CHECK(llmvoiceIsDone(handle));
        CHECK(pollText().empty());
        CHECK(pollReasoning().empty());
        CHECK(pollPcm() == 0);

        checkUsable();
    }

    /// @brief Checks that a new session runs normally.
    void checkUsable() const {
        llm->script = { .pieces = { "Again. " } };
        tts->script = { .framesPerText = 10 };
        REQUIRE(submitPipeline());

        const Output output = drain();
        CHECK(output.text == "Again.");
        CHECK(output.frames == 10);
        CHECK(output.error.empty());
    }
};

/// @brief Whether `text` consists of complete UTF-8 characters. Expects `text` to be cut from valid UTF-8.
bool hasOnlyWholeCharacters(const std::string& text) {
    size_t pos = 0;
    while (pos < text.size()) {
        const auto lead = static_cast<unsigned char>(text[pos]);
        if ((lead & 0xC0) == 0x80) {
            return false; // starts in the middle of a character
        }
        pos += lead < 0x80 ? 1 : lead < 0xE0 ? 2 : lead < 0xF0 ? 3 : 4;
    }
    return pos == text.size();
}
}

// ---------------------- normal operation ----------------------

TEST_CASE("the pipeline returns the text and audio of every segment") {
    const Fixture f;
    f.llm->script = { .pieces = { "One", ". T", "wo. ", "Three." } };
    REQUIRE(f.submitPipeline());

    const Fixture::Output output = f.drain();
    CHECK(output.text == "One. Two. Three.");
    CHECK(output.frames == 300);
    CHECK(output.error.empty());
    CHECK(f.tts->spoken() == Texts { "One.", "Two.", "Three." });
}

TEST_CASE("a segment's text is released when its audio starts") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. Two." } };
    REQUIRE(f.submitPipeline());
    REQUIRE(eventually([&] { return f.tts->finished == 2; }));

    CHECK(f.pollText().empty());
    REQUIRE(f.pollPcm(1) == 1);
    CHECK(f.pollText() == "One.");

    // up to the last frame of the first segment
    REQUIRE(f.pollPcm(99) == 99);
    CHECK(f.pollText().empty());

    REQUIRE(f.pollPcm(1) == 1);
    CHECK(f.pollText() == " Two.");
}

TEST_CASE("tags are returned as text but not spoken") {
    const Fixture f;
    f.llm->script = { .pieces = { "Hello {{smile}}. ", "{{wave}}\n", "Bye. ", "{{nod}}" } };
    REQUIRE(f.submitPipeline());

    const Fixture::Output output = f.drain();
    CHECK(output.text == "Hello {{smile}}. {{wave}} Bye. {{nod}}");
    CHECK(output.frames == 200);
    CHECK(f.tts->spoken() == Texts { "Hello.", "Bye." });
}

// ---------------------- llmvoiceIsDone ----------------------

TEST_CASE("a session is not done while text is left") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. ", "{{end}}" } };
    REQUIRE(f.submitPipeline());
    REQUIRE(eventually([&] { return f.tts->finished == 1; }));
    REQUIRE(f.pollPcm() == 100);
    REQUIRE(f.pollText(4) == "One.");

    // the tag has no audio, so getting any of it means that all workers have exited
    REQUIRE(eventually([&] { return !f.pollText(1).empty(); }));
    CHECK_FALSE(llmvoiceIsDone(f.handle));

    CHECK(f.pollText() == "{{end}}");
    CHECK(llmvoiceIsDone(f.handle));
}

TEST_CASE("a session is not done while audio is left") {
    const Fixture f;
    REQUIRE(llmvoiceSubmitTts(f.handle, "One.") == 0);
    REQUIRE(eventually([&] { return f.tts->finished == 1; }));
    REQUIRE(f.pollPcm(99) == 99);

    // gives the worker time to exit, which cannot be observed from here
    std::this_thread::sleep_for(50ms);
    CHECK_FALSE(llmvoiceIsDone(f.handle));
    CHECK(llmvoiceSubmitTts(f.handle, "Two.") != 0);

    REQUIRE(f.pollPcm() == 1);
    CHECK(eventually([&] { return llmvoiceIsDone(f.handle); }));
}

// ---------------------- cancelling ----------------------

TEST_CASE("cancel while the LLM generates") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. " }, .ending = Ending::WaitForCancel };
    REQUIRE(f.submitPipeline());
    REQUIRE(eventually([&] { return f.tts->finished == 1; }));
    CHECK_FALSE(llmvoiceIsDone(f.handle));

    f.checkCancel();
}

TEST_CASE("cancel while the LLM waits for its text to be polled") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. " }, .repeat = true };
    REQUIRE(f.submitLlm(false));
    REQUIRE(eventually([&] { return f.llm->pushed == DEFAULT_QUEUE_CAPA; }));

    f.checkCancel();
}

TEST_CASE("cancel while the segmenter waits for its text to be polled") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. " }, .repeat = true };
    REQUIRE(f.submitLlm(true));
    // everything is full: both queues, plus one segment held by the segmenter
    REQUIRE(eventually([&] { return f.llm->pushed == 2 * DEFAULT_QUEUE_CAPA + 1; }));

    f.checkCancel();
}

TEST_CASE("cancel while the segmenter waits for the TTS") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. " }, .repeat = true };
    f.tts->script = { .ending = Ending::WaitForCancel };
    REQUIRE(f.submitPipeline());
    // everything is full: both queues, plus one segment each held by the segmenter and the TTS
    REQUIRE(eventually([&] { return f.llm->pushed == 2 * DEFAULT_QUEUE_CAPA + 2; }));

    f.checkCancel();
}

TEST_CASE("cancel while the TTS generates") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. " } };
    f.tts->script = { .ending = Ending::WaitForCancel };
    REQUIRE(f.submitPipeline());
    REQUIRE(eventually([&] { return f.pollPcm() > 0; }));

    f.checkCancel();
}

TEST_CASE("cancel while the TTS waits for its audio to be polled") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. " } };
    f.tts->script = { .framesPerText = std::numeric_limits<size_t>::max() };
    REQUIRE(f.submitPipeline());
    REQUIRE(eventually([&] { return f.tts->bufferWasFull.load(); }));

    f.checkCancel();
}

TEST_CASE("cancel while the TTS waits for the text to be polled") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. " }, .repeat = true };
    REQUIRE(f.submitPipeline());
    REQUIRE(eventually([&] { return f.tts->finished == DEFAULT_QUEUE_CAPA; }));

    f.checkCancel();
}

TEST_CASE("destroying a handle stops a running session") {
    Fixture f;
    f.llm->script = { .pieces = { "One. " }, .repeat = true };
    REQUIRE(f.submitPipeline());
    REQUIRE(eventually([&] { return f.tts->finished > 0; }));

    f.owner.reset();
}

// ---------------------- failures ----------------------

TEST_CASE("an LLM failure is reported after the text generated so far") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. ", "Two" }, .ending = Ending::Throw };
    REQUIRE(f.submitPipeline());

    const Fixture::Output output = f.drain();
    CHECK(output.error == "LLM generation failed: fake LLM error");
    CHECK(output.text == "One. Two.");
    CHECK(output.frames == 200);

    f.checkUsable();
}

TEST_CASE("a segmenter failure is reported and stops the LLM") {
    bool fail = true;
    const Fixture f([&fail](BlockingQueue<std::string>& tokens, BlockingQueue<std::string>& segments, const SegmenterConfig& config) {
        if (std::exchange(fail, false)) {
            QueueCloser closer { segments };
            tokens.pop();
            segments.push("One.");
            throw std::runtime_error("fake segmenter error");
        }
        Segmenter().segment(tokens, segments, config);
    });
    f.llm->script = { .pieces = { "One. " }, .repeat = true };

    SECTION("in the pipeline") {
        REQUIRE(f.submitPipeline());
    }
    SECTION("without the TTS") {
        REQUIRE(f.submitLlm(true));
    }

    const Fixture::Output output = f.drain();
    CHECK(output.error == "segmentation failed: fake segmenter error");
    CHECK(output.text == "One.");

    f.checkUsable();
}

TEST_CASE("a TTS failure is reported and stops the stages before it") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. " }, .repeat = true };
    f.tts->script = { .endingAt = 1, .ending = Ending::Throw };
    REQUIRE(f.submitPipeline());

    const Fixture::Output output = f.drain();
    CHECK(output.error == "TTS failed: fake TTS error");
    CHECK(output.text == "One. One.");
    CHECK(output.frames == 200);

    f.checkUsable();
}

// ---------------------- UTF-8 ----------------------

TEST_CASE("polling text never splits a UTF-8 character (#2)") {
    const Fixture f;
    f.llm->script = { .pieces = { "abc\xC3\xA9" } }; // "abcé"
    REQUIRE(f.submitLlm(false));
    REQUIRE(eventually([&] { return f.llm->pushed == 1; }));

    CHECK(f.pollText(4) == "abc");
    CHECK(f.pollText(4) == "\xC3\xA9");
}

TEST_CASE("every poll returns whole characters, for any buffer size") {
    // characters of 1 to 4 bytes: "aé—𝄞b"
    const std::string text = "a\xC3\xA9\xE2\x80\x94\xF0\x9D\x84\x9E" "b";

    for (const bool segment : { false, true }) {
        for (size_t maxBytes = 4; maxBytes <= text.size() + 2; ++maxBytes) {
            CAPTURE(segment, maxBytes);
            const Fixture f;
            // one byte per token
            f.llm->script = {};
            for (const char byte : text) {
                f.llm->script.pieces.emplace_back(1, byte);
            }
            REQUIRE(f.submitLlm(segment));

            std::string polled;
            bool whole = true;
            REQUIRE(eventually([&] {
                const std::string chunk = f.pollText(maxBytes);
                whole = whole && hasOnlyWholeCharacters(chunk);
                polled += chunk;
                return llmvoiceIsDone(f.handle);
            }));
            CHECK(whole);
            CHECK(polled == (segment ? text + "." : text));
        }
    }
}

TEST_CASE("a character that does not fit is kept for a larger buffer") {
    const Fixture f;
    f.llm->script = { .pieces = { "\xE2\x80\x94" } }; // "—"
    REQUIRE(f.submitLlm(false));
    REQUIRE(eventually([&] { return f.llm->pushed == 1; }));

    CHECK(f.pollText(2).empty());
    CHECK_FALSE(llmvoiceIsDone(f.handle));
    CHECK(f.pollText(3) == "\xE2\x80\x94");
}

TEST_CASE("an incomplete character at the end of the output is dropped") {
    const Fixture f;
    f.llm->script = { .pieces = { "abc", "\xE2\x80" } };
    REQUIRE(f.submitLlm(false));

    CHECK(f.drain().text == "abc");
    f.checkUsable();
}

TEST_CASE("malformed bytes do not hold back the text after them") {
    const Fixture f;
    // a lead without its continuation, a stray continuation and an invalid lead
    const Texts pieces = { "a\xE2", "b\x80", "\xFF", "c" };
    f.llm->script = { .pieces = pieces };
    REQUIRE(f.submitLlm(false));

    CHECK(f.drain().text == "a\xE2" "b\x80\xFF" "c");
}

// ---------------------- reasoning ----------------------

TEST_CASE("reasoning is returned separately in every mode with an LLM") {
    const Fixture f;
    f.llm->script = { .pieces = { "One. ", "Two." }, .reasoning = { "Let me ", "think." } };

    SECTION("pipeline") {
        REQUIRE(f.submitPipeline());
        CHECK(f.drain().text == "One. Two.");
        CHECK(f.tts->spoken() == Texts { "One.", "Two." });
    }

    SECTION("segmented text") {
        REQUIRE(f.submitLlm(true));
        CHECK(f.drain().text == "One. Two.");
    }

    SECTION("raw text") {
        REQUIRE(f.submitLlm(false));
        CHECK(f.drain().text == "One. Two.");
    }

    // still there after the session is done
    CHECK(f.pollReasoning() == "Let me think.");
    CHECK(f.pollReasoning().empty());
    CHECK(llmvoiceIsDone(f.handle));
}

TEST_CASE("reasoning is available before any audio is polled") {
    const Fixture f;
    f.llm->script = { .pieces = { "One." }, .reasoning = { "Hmm." } };
    REQUIRE(f.submitPipeline());

    std::string reasoning;
    CHECK(eventually([&] { return (reasoning += f.pollReasoning()) == "Hmm."; }));
}

TEST_CASE("unread reasoning neither blocks the LLM nor delays the end of the session") {
    const Fixture f;
    f.llm->script = { .pieces = { "One." }, .reasoning = Texts(10 * DEFAULT_QUEUE_CAPA, "Hmm. ") };
    REQUIRE(f.submitPipeline());
    CHECK(f.drain().text == "One.");

    // discarded by the next submit
    f.checkUsable();
    CHECK(f.pollReasoning().empty());
}

TEST_CASE("cancelling discards the reasoning") {
    const Fixture f;
    f.llm->script = { .pieces = { "One." }, .reasoning = { "Hmm." }, .ending = Ending::WaitForCancel };
    REQUIRE(f.submitLlm(false));
    REQUIRE(eventually([&] { return f.llm->pushed == 1; }));

    f.checkCancel();
}

TEST_CASE("polling reasoning returns whole characters") {
    const Fixture f;
    f.llm->script = { .pieces = { "One." }, .reasoning = { "abc\xC3", "\xA9", "\xE2\x80" } }; // "abcé" and an incomplete "—"
    REQUIRE(f.submitLlm(false));
    CHECK(f.drain().text == "One.");

    CHECK(f.pollReasoning(4) == "abc");
    CHECK(f.pollReasoning(1).empty());
    CHECK(f.pollReasoning() == "\xC3\xA9");
    CHECK(f.pollReasoning().empty());
}

TEST_CASE("a literal <think> in the answer is returned and spoken") {
    const Fixture f;
    f.llm->script = { .pieces = { "Use <think> here." } };
    REQUIRE(f.submitPipeline());

    CHECK(f.drain().text == "Use <think> here.");
    CHECK(f.tts->spoken() == Texts { "Use <think> here." });
    CHECK(f.pollReasoning().empty());
}
