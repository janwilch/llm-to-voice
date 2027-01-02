// Pins how the chat history is kept: replies and dropping old exchanges.

#include "../src/llm/ChatHistory.hpp"

#include <catch2/catch_test_macros.hpp>

#include <string>
#include <vector>

using enum ChatRole;

/// @brief The contents of the history, to compare against.
static std::vector<std::string> contents(const std::vector<ChatMessage>& history) {
    std::vector<std::string> result;
    for (const ChatMessage& message : history) {
        result.push_back(message.content);
    }
    return result;
}

TEST_CASE("blank lines between the reasoning and the answer are not kept") {
    std::vector<ChatMessage> history;
    appendReply(history, "\n\nHello.\n", true);
    appendReply(history, "\n\n", true);
    appendReply(history, "", true);

    CHECK(contents(history) == std::vector<std::string> { "Hello.\n", "", "" });
}

TEST_CASE("a reply without reasoning stays as it is") {
    std::vector<ChatMessage> history;
    appendReply(history, "\nThe <think> tag marks reasoning.", false);

    CHECK(contents(history) == std::vector<std::string> { "\nThe <think> tag marks reasoning." });
    CHECK(history[0].role == Assistant);
}

TEST_CASE("the oldest exchange is dropped, keeping the system prompt") {
    std::vector<ChatMessage> history {
        { System, "prompt" }, { User, "u1" }, { Assistant, "a1" }, { User, "u2" }
    };

    CHECK(dropOldestExchange(history));
    CHECK(contents(history) == std::vector<std::string> { "prompt", "u2" });
}

TEST_CASE("the latest exchange is never dropped") {
    std::vector<ChatMessage> history { { System, "prompt" }, { User, "u1" }, { Assistant, "a1" } };

    CHECK_FALSE(dropOldestExchange(history));
    CHECK(history.size() == 3);
}

TEST_CASE("a greeting before the first user message is an exchange of its own") {
    std::vector<ChatMessage> history { { System, "prompt" }, { Assistant, "greeting" }, { User, "u1" }, { Assistant, "a1" } };

    CHECK(dropOldestExchange(history));
    CHECK(contents(history) == std::vector<std::string> { "prompt", "u1", "a1" });
}

TEST_CASE("system messages are dropped with the exchange they lead into") {
    std::vector<ChatMessage> history {
        { System, "prompt" }, { System, "info1" }, { User, "u1" }, { Assistant, "a1" }, { System, "info2" }, { User, "u2" }
    };

    CHECK(dropOldestExchange(history));
    CHECK(contents(history) == std::vector<std::string> { "prompt", "info2", "u2" });
}

TEST_CASE("an empty history has nothing to drop") {
    std::vector<ChatMessage> history;

    CHECK_FALSE(dropOldestExchange(history));
}
