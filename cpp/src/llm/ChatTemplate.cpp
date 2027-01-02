#include "ChatTemplate.hpp"

#include "chat.h"
#include "log.h"

#include <algorithm>
#include <exception>
#include <format>
#include <stdexcept>
#include <string_view>

namespace {
common_chat_templates* parse(const llama_model* model, const std::string& source) {
    // llama-common has its own logger, which would start a thread and bypass llmvoiceSetLogFile. Errors are thrown as well.
    common_log_set_verbosity_thold(-1);

    try {
        return common_chat_templates_init(model, source).release();
    }
    catch (const std::exception& e) {
        throw std::runtime_error(std::format("failed to parse the chat template of the model: {}", e.what()));
    }
}
}

void ChatTemplate::Deleter::operator()(common_chat_templates* templates) const {
    common_chat_templates_free(templates);
}

ChatTemplate::ChatTemplate(common_chat_templates* templates) : _templates(templates) {
    // some templates reject further system messages, others silently omit them
    const std::vector<ChatMessage> probe {
        { ChatRole::System, "probe-0" },
        { ChatRole::System, "probe-1" },
        { ChatRole::User, "probe-2" },
        { ChatRole::Assistant, "probe-3" },
        { ChatRole::System, "probe-4" },
        { ChatRole::User, "probe-5" }
    };

    try {
        const std::string text = render(probe, true, true).text;
        _supportsSystemMessages = std::ranges::all_of(probe, [&](const ChatMessage& message) { return text.contains(message.content); });
    }
    catch (const std::exception&) {
        _supportsSystemMessages = false;
    }
}

ChatTemplate ChatTemplate::fromModel(const llama_model* model) {
    return ChatTemplate(parse(model, ""));
}

ChatTemplate ChatTemplate::fromSource(const std::string& source) {
    return ChatTemplate(parse(nullptr, source));
}

ChatPrompt ChatTemplate::render(const std::vector<ChatMessage>& history, const bool addAssistant, const bool noThink) const {
    common_chat_templates_inputs inputs;
    inputs.add_generation_prompt = addAssistant;
    inputs.enable_thinking = !noThink;

    for (const auto& [role, content] : history) {
        common_chat_msg message;
        message.role = chatRoleName(role);
        message.content = content;
        inputs.messages.push_back(std::move(message));
    }

    common_chat_params params;
    try {
        params = common_chat_templates_apply(_templates.get(), inputs);
    }
    catch (const std::exception& e) {
        throw std::runtime_error(std::format("failed to format chat history: {}", e.what()));
    }

    ChatPrompt prompt { .text = std::move(params.prompt) };
    if (!params.thinking_start_tag.empty() && !params.thinking_end_tags.empty()) {
        prompt.thinkStart = params.thinking_start_tag;
        prompt.thinkEnd = params.thinking_end_tags.front();
    }

    // only the very end counts: the messages could contain the marker too
    std::string_view end = prompt.text;
    end = end.substr(0, end.find_last_not_of(" \r\n") + 1);
    prompt.opensThinking = addAssistant && end.ends_with(prompt.thinkStart);
    return prompt;
}

ChatPrompt ChatTemplate::formatPrompt(const std::vector<ChatMessage>& history, const bool noThink) const {
    return render(history, true, noThink);
}

std::string ChatTemplate::formatPrefix(std::vector<ChatMessage> history, const bool noThink) const {
    // rendered with two different user messages: some templates require one, and some render the last reply differently if none follows
    history.push_back({ .role = ChatRole::User, .content = "a" });
    std::string first = render(history, false, noThink).text;
    history.back().content = "b";
    const std::string second = render(history, false, noThink).text;

    first.erase(std::ranges::mismatch(first, second).in1, first.end());
    return first;
}
