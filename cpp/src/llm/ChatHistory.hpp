#pragma once

#include "../segmenter/ThinkFilter.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

enum class ChatRole {
    System,
    User,
    Assistant
};

struct ChatMessage {
    ChatRole role;
    std::string content;
};

/// @brief The role as named in chat templates.
[[nodiscard]] constexpr const char* chatRoleName(const ChatRole role) {
    switch (role) {
        case ChatRole::System:
            return "system";
        case ChatRole::User:
            return "user";
        case ChatRole::Assistant:
            return "assistant";
    }
    return "user";
}

/// @brief Removes the reasoning blocks of an assistant reply, the same way the segmenter does: Qwen expects only the final answers in earlier turns.
[[nodiscard]] inline std::string stripThinking(const std::string& content) {
    std::string visible;
    ThinkFilter filter;
    filter.feed(content, visible);
    filter.finish(visible);

    if (visible.size() == content.size()) {
        return visible; // nothing removed
    }

    // a leading block is followed by blank lines before the answer
    visible.erase(0, std::min(visible.find_first_not_of('\n'), visible.size()));
    return visible;
}

/// @brief Appends a message as it is meant to be kept in the history.
inline void appendMessage(std::vector<ChatMessage>& history, ChatMessage message) {
    if (message.role == ChatRole::Assistant) {
        message.content = stripThinking(message.content);
    }
    history.push_back(std::move(message));
}

/// @brief Removes the oldest exchange, i.e. everything between the system prompt at [0] and the next exchange.
/// An exchange starts with a user message, including any system messages right before it.
/// @return `false` if there is no later exchange, so nothing was removed.
inline bool dropOldestExchange(std::vector<ChatMessage>& history) {
    // the oldest exchange has at least one non-system message
    size_t first = 1;
    while (first < history.size() && history[first].role == ChatRole::System) {
        first++;
    }

    for (size_t next = first + 1; next < history.size(); next++) {
        if (history[next].role != ChatRole::User) {
            continue;
        }

        while (history[next - 1].role == ChatRole::System) {
            next--;
        }

        history.erase(history.begin() + 1, history.begin() + static_cast<std::ptrdiff_t>(next));
        return true;
    }

    return false;
}
