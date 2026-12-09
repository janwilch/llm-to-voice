// Pins how the chat history is kept: reasoning removal and dropping old exchanges.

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

TEST_CASE("the reasoning block is removed from a reply") {
    CHECK(stripThinking("<think>\nhmm\n</think>\n\nHello.") == "Hello.");
    CHECK(stripThinking("<think>\n\n</think>\n\nHello.") == "Hello.");
}

TEST_CASE("a reply without reasoning stays as it is") {
    CHECK(stripThinking("Hello.") == "Hello.");
    CHECK(stripThinking("\nHello.") == "\nHello.");
}

TEST_CASE("an opening tag in the text starts a block, as in the segmenter") {
    CHECK(stripThinking("The <think> tag marks reasoning.") == "The ");
}

TEST_CASE("an unfinished reasoning block leaves nothing") {
    CHECK(stripThinking("<think>\nLet me consider") == "");
}

TEST_CASE("text around a reasoning block is kept") {
    CHECK(stripThinking("Start <think>x</think> end.") == "Start  end.");
    CHECK(stripThinking("Hi. <think>x") == "Hi. ");
}

TEST_CASE("a closing tag without an opening one is kept") {
    CHECK(stripThinking("The </think> tag closes it.") == "The </think> tag closes it.");
}

TEST_CASE("only assistant messages are stripped when appended") {
    std::vector<ChatMessage> history;
    appendMessage(history, { User, "<think>a</think>b" });
    appendMessage(history, { Assistant, "<think>a</think>b" });

    CHECK(contents(history) == std::vector<std::string> { "<think>a</think>b", "b" });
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
