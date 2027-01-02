// Pins how prompts are built from the chat template of a model, with the
// templates that llama.cpp ships for its own tests.

#include "../src/llm/ChatTemplate.hpp"
#include "../src/llm/ReasoningMarkers.hpp"

#include "llama.h"

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using enum ChatRole;
using History = std::vector<ChatMessage>;

namespace {
std::string readTemplate(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file);
    return { std::istreambuf_iterator(file), {} };
}

ChatTemplate load(const std::string& name) {
    return ChatTemplate::fromSource(readTemplate(std::filesystem::path(CHAT_TEMPLATES_DIR) / (name + ".jinja")));
}

/// @brief llama.cpp's hardcoded formatting, which was used before the real templates.
std::string formatHardcoded(const std::string& source, const History& history) {
    std::vector<llama_chat_message> messages;
    for (const auto& [role, content] : history) {
        messages.push_back({ .role = chatRoleName(role), .content = content.c_str() });
    }
    std::string text(4096, '\0');
    text.resize(llama_chat_apply_template(source.c_str(), messages.data(), messages.size(), true, text.data(), static_cast<int32_t>(text.size())));
    return text;
}

const History regular { { System, "sys" }, { User, "u1" }, { Assistant, "a1" }, { User, "u2" } };

// everything the C API allows: a greeting, messages without a reply, later system messages, a cancelled reply
const History irregular {
    { System, "sys-0" }, { Assistant, "greeting-1" }, { User, "user-2" }, { User, "user-3" }, { Assistant, "reply-4" },
    { System, "info-5" }, { User, "user-6" }, { Assistant, "" }, { System, "info-7" }, { System, "info-8" }, { User, "user-9" }
};
}

// ---------------------- Qwen3 ----------------------

TEST_CASE("Qwen3 prompts are the same as with the hardcoded formatting") {
    const std::string source = readTemplate(std::filesystem::path(CHAT_TEMPLATES_DIR) / "Qwen-Qwen3-0.6B.jinja");
    const ChatTemplate qwen3 = ChatTemplate::fromSource(source);

    const std::vector<History> histories {
        regular,
        irregular,
        { { System, "" }, { User, "" } },
        { { System, " sys\n" }, { User, "\nu1 \n" }, { Assistant, "\n a1\n\n" }, { User, "{{ tag }} {% x %} \"<think>" } },
        // a reply that was cut off in the middle of a character
        { { System, "sys" }, { User, "\xC3\xA9" }, { Assistant, "abc\xE2\x80" }, { User, "u2" } }
    };
    for (size_t i = 0; i < histories.size(); i++) {
        CAPTURE(i);
        const std::string expected = formatHardcoded(source, histories[i]);
        const ChatPrompt thinking = qwen3.formatPrompt(histories[i], false);
        CHECK(thinking.text == expected);
        CHECK_FALSE(thinking.opensThinking);

        const ChatPrompt noThink = qwen3.formatPrompt(histories[i], true);
        CHECK(noThink.text == expected + "<think>\n\n</think>\n\n");
        CHECK_FALSE(noThink.opensThinking);
    }
}

TEST_CASE("Qwen3 omits the reasoning in earlier replies passed in by the client") {
    const ChatTemplate qwen3 = load("Qwen-Qwen3-0.6B");
    const History plain { { System, "sys" }, { User, "u1" }, { Assistant, "a1" }, { User, "u2" } };
    History withReasoning = plain;
    withReasoning[2].content = "<think>\nhmm\n</think>\n\na1";

    CHECK(qwen3.formatPrompt(withReasoning, false).text == qwen3.formatPrompt(plain, false).text);
}

TEST_CASE("the prefix ends where the next user message starts") {
    const ChatTemplate qwen3 = load("Qwen-Qwen3-0.6B");

    CHECK(qwen3.formatPrefix({ { System, "sys" } }, true) == "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\n");
    CHECK(qwen3.formatPrefix({ { System, "sys" }, { User, "u1" }, { Assistant, "a1" } }, true)
        == "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nu1<|im_end|>\n<|im_start|>assistant\na1<|im_end|>\n<|im_start|>user\n");
}

// ---------------------- other models ----------------------

TEST_CASE("every template renders every supported message") {
    int count = 0;
    for (const auto& entry : std::filesystem::directory_iterator(CHAT_TEMPLATES_DIR)) {
        if (entry.path().extension() != ".jinja") {
            continue;
        }
        const std::string name = entry.path().stem().string();
        if (name.ends_with("-tts")) {
            continue; // formats the text to speak for a TTS model, not a chat
        }
        count++;
        CAPTURE(name);
        // llama.cpp's Jinja engine loses what an "if" block printed before a "continue", here the system prompt.
        // Fails once that is fixed: then remove the exception.
        const bool losesSystemPrompt = name == "LGAI-EXAONE-EXAONE-4.0-32B";
        const ChatTemplate chatTemplate = ChatTemplate::fromSource(readTemplate(entry.path()));

        std::vector<History> histories { regular };
        if (chatTemplate.supportsSystemMessages()) {
            histories.push_back(irregular);
        }
        for (const History& history : histories) {
            for (const bool noThink : { false, true }) {
                std::string text;
                REQUIRE_NOTHROW(text = chatTemplate.formatPrompt(history, noThink).text);

                // in order, except for system messages: some templates deliberately move them
                size_t pos = 0;
                for (const ChatMessage& message : history) {
                    CAPTURE(message.content);
                    CHECK(text.contains(message.content) != (losesSystemPrompt && message.role == System));
                    if (message.role != System) {
                        pos = text.find(message.content, pos);
                        CHECK(pos != std::string::npos);
                    }
                }

                // the prefill is of use
                History previous = history;
                previous.pop_back();
                const std::string prefix = chatTemplate.formatPrefix(previous, noThink);
                CHECK(!prefix.empty());
                CHECK(text.starts_with(prefix));
            }
        }

        // right after creating a context
        CHECK_NOTHROW(chatTemplate.formatPrefix({ { System, "sys" } }, true));
    }
    CHECK(count > 0);
}

TEST_CASE("templates without support for later system messages are detected") {
    CHECK(load("Qwen-Qwen3-0.6B").supportsSystemMessages());
    CHECK(load("google-gemma-4-31B-it").supportsSystemMessages());

    // rejects them
    CHECK_FALSE(load("Qwen3.5-4B").supportsSystemMessages());
    CHECK_FALSE(load("google-gemma-2-2b-it").supportsSystemMessages());
    // silently omits them
    CHECK_FALSE(load("MiniMax-M2").supportsSystemMessages());
}

TEST_CASE("a reasoning block opened by the prompt is detected") {
    CHECK(load("Qwen3.5-4B").formatPrompt(regular, false).opensThinking);
    CHECK_FALSE(load("Qwen3.5-4B").formatPrompt(regular, true).opensThinking);
    CHECK(load("Qwen-QwQ-32B").formatPrompt(regular, false).opensThinking);
    CHECK_FALSE(load("Qwen-QwQ-32B").formatPrompt(regular, true).opensThinking);
}

TEST_CASE("Gemma 4 has its own reasoning markers") {
    const ChatPrompt prompt = load("google-gemma-4-31B-it").formatPrompt(regular, false);
    CHECK(prompt.thinkStart == "<|channel>thought");
    CHECK(prompt.thinkEnd == "<channel|>");
    CHECK_FALSE(prompt.opensThinking);
}

TEST_CASE("an invalid template is an error") {
    CHECK_THROWS(ChatTemplate::fromSource("{% if %}"));
}

// ---------------------- reasoning markers ----------------------

/// @brief Feeds tokens 0-9 with their digit as text, except for 0, which has none.
/// @return The output, with the reasoning in brackets.
static std::string feedAll(ReasoningMarkers& markers, const std::vector<int32_t>& tokens) {
    std::string out;
    bool reasoning = false;
    const auto append = [&](const LlmPiece& piece) {
        if (piece.text.empty()) {
            return;
        }
        if (piece.reasoning != reasoning) {
            out += piece.reasoning ? "[" : "]";
            reasoning = piece.reasoning;
        }
        out += piece.text;
    };

    for (const int32_t token : tokens) {
        append(markers.feed(token, token == 0 ? "" : std::to_string(token)));
    }
    append(markers.finish());
    return out;
}

TEST_CASE("reasoning is flagged and its markers are removed") {
    ReasoningMarkers markers({ 0, 1 }, { 2 }, false);
    CHECK(feedAll(markers, { 5, 0, 1, 6, 0, 1, 2, 7, 2 }) == "5[61]72");
    CHECK_FALSE(markers.thinking());
}

TEST_CASE("an incomplete reasoning marker stays text") {
    ReasoningMarkers markers({ 3, 1 }, { 2 }, false);
    CHECK(feedAll(markers, { 3, 5, 3, 3, 1, 6 }) == "353[6");
    CHECK(markers.thinking());

    ReasoningMarkers atEnd({ 3, 1 }, { 2 }, false);
    CHECK(feedAll(atEnd, { 5, 3 }) == "53");

    ReasoningMarkers endMarker({ 1 }, { 3, 2 }, false);
    CHECK(feedAll(endMarker, { 1, 5, 3, 6, 3 }) == "[5363");
}

TEST_CASE("a reasoning block opened by the prompt only has an end") {
    ReasoningMarkers markers({ 1 }, { 2 }, true);
    CHECK(feedAll(markers, { 5, 2, 6 }) == "[5]6");
}

TEST_CASE("the text of a marker in other tokens is not a marker") {
    ReasoningMarkers markers({ 1 }, { 2 }, false);
    const LlmPiece piece = markers.feed(5, "<think>");
    CHECK(piece.text == "<think>");
    CHECK_FALSE(piece.reasoning);
    CHECK_FALSE(markers.thinking());
}

TEST_CASE("whitespace before the answer is removed, however it is split") {
    const auto answer = [](const bool reasons, const std::vector<std::string>& pieces) {
        ReasoningMarkers markers({ 1 }, { 2 }, false);
        std::string out;
        if (reasons) {
            markers.feed(1, "<think>");
            CHECK(markers.feed(5, "\nhmm\n").text == "\nhmm\n");
            markers.feed(2, "</think>");
        }
        for (const std::string& piece : pieces) {
            out += markers.feed(5, piece).text;
        }
        return out + markers.finish().text;
    };

    for (const bool reasons : { true, false }) {
        CAPTURE(reasons);
        CHECK(answer(reasons, { "Hi.", "\n\n", " Bye.\n" }) == "Hi.\n\n Bye.\n");
        CHECK(answer(reasons, { "\nHi." }) == "Hi.");
        CHECK(answer(reasons, { "\n\n", "\r\n", " \t", " Hi.", "\nBye." }) == "Hi.\nBye.");
        CHECK(answer(reasons, { "\n\n" }).empty());
    }
}

TEST_CASE("whitespace around reasoning in the middle of an answer is kept") {
    ReasoningMarkers markers({ 1 }, { 2 }, false);
    std::string answer = markers.feed(5, "Start ").text;
    markers.feed(1, "<think>");
    markers.feed(2, "</think>");
    answer += markers.feed(5, " end.").text;
    CHECK(answer == "Start  end.");
}
