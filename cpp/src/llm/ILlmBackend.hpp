#pragma once

#include <span>
#include <string>
#include <vector>
#include "ChatHistory.hpp"
#include "../threading/BlockingQueue.hpp"

class ILlmBackend {
public:
    virtual ~ILlmBackend() = default;

    /// @brief Runs a synthesis without returning anything. An existing context stays ready for the next prompt.
    virtual void warmup() = 0;

    /// @brief Clears existing context & memory. Creates a new chat template from the system prompt.
    /// @param systemPrompt System prompt for chat template.
    /// @param messages Earlier conversation following the system prompt.
    virtual void createFreshContext(const std::string& systemPrompt, const std::vector<ChatMessage>& messages) = 0;

    /// @brief Appends a message to the history without generating anything.
    virtual void addMessage(ChatMessage message) = 0;

    /// @brief The history without the system prompt. Invalidated by any change of the history.
    /// Call only while nothing is generating.
    [[nodiscard]] virtual std::span<const ChatMessage> messages() const = 0;

    /// @brief Runs a streaming LLM call, writing response tokens to the queue.
    /// @param prompt The LLM prompt.
    /// @param queue Receives generated LLM tokens, with reasoning between `<think>` and `</think>`. NOTE: Closed after synthesis!
    /// @param noThink Suppresses the model's reasoning block, if its chat template supports that.
    /// @param maxTokens The maximum number of generated response tokens.
    virtual void synthesizeToQueue(const std::string& prompt, BlockingQueue<std::string>& queue, bool noThink, int32_t maxTokens) = 0;
    
    /// @brief Whether a running synthesis is currently generating its reasoning block. Callable from any thread.
    [[nodiscard]] virtual bool isThinking() const = 0;

    /// @brief Cancels a running synthesis. Stays in effect until `resetCancel`.
    virtual void cancel() = 0;

    /// @brief Clears a previous `cancel`. Call once per session, before any synthesis of that session starts.
    virtual void resetCancel() = 0;
};
