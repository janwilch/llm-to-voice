#pragma once

#include "ChatHistory.hpp"

#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct common_chat_templates;

/// @brief A formatted prompt, along with how the model marks its reasoning.
struct ChatPrompt {
    std::string text;
    std::string thinkStart = "<think>";
    std::string thinkEnd = "</think>";
    /// @brief Whether the prompt already opens the reasoning block, so that the model only generates the end of it.
    bool opensThinking = false;
};

/// @brief Formats the chat history with the Jinja template of the model.
class ChatTemplate {
    struct Deleter {
        void operator()(common_chat_templates* templates) const;
    };
    std::unique_ptr<common_chat_templates, Deleter> _templates;

    bool _supportsSystemMessages = false;

    explicit ChatTemplate(common_chat_templates* templates);

    [[nodiscard]] ChatPrompt render(const std::vector<ChatMessage>& history, bool addAssistant, bool noThink) const;

public:
    /// @throws std::runtime_error if the template cannot be parsed.
    static ChatTemplate fromModel(const llama_model* model);

    /// @brief For tests: a template without a model.
    static ChatTemplate fromSource(const std::string& source);

    /// @brief Whether the history may contain system messages besides the system prompt at [0].
    [[nodiscard]] bool supportsSystemMessages() const { return _supportsSystemMessages; }

    /// @brief The prompt for the next reply.
    /// @param history Must end with a user message.
    /// @param noThink Suppresses reasoning, if the template supports that.
    /// @throws std::runtime_error if the template rejects the history.
    [[nodiscard]] ChatPrompt formatPrompt(const std::vector<ChatMessage>& history, bool noThink) const;

    /// @brief The part of the next prompt that does not depend on the next user message, to process it ahead of time.
    /// @throws std::runtime_error if the template rejects the history.
    [[nodiscard]] std::string formatPrefix(std::vector<ChatMessage> history, bool noThink) const;
};
