#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

/// @brief Replaces the markers around the model's reasoning with `<think>` and `</think>`, which everything after the LLM expects.
/// Compares tokens, as markers can consist of several, and those that are control tokens have no text.
class ReasoningMarkers {
    std::vector<int32_t> _start;
    std::vector<int32_t> _end;
    bool _thinking;

    /// @brief The beginning of a marker, held back until the next token decides.
    std::vector<int32_t> _heldTokens;
    std::string _heldText;

public:
    /// @param thinking Whether the prompt already opened the reasoning block.
    ReasoningMarkers(std::vector<int32_t> start, std::vector<int32_t> end, const bool thinking)
        : _start(std::move(start)), _end(std::move(end)), _thinking(thinking) {}

    [[nodiscard]] bool thinking() const { return _thinking; }

    /// @brief Adds a generated token.
    /// @return The text to output now, can be empty.
    std::string feed(const int32_t token, const std::string& text) {
        const std::vector<int32_t>& marker = _thinking ? _end : _start;
        const auto continues = [&] { return _heldTokens.size() < marker.size() && marker[_heldTokens.size()] == token; };

        std::string out;
        if (!continues()) {
            // not a marker after all, but the token can start another one
            out = finish();
            if (!continues()) {
                return out + text;
            }
        }

        _heldTokens.push_back(token);
        _heldText += text;
        if (_heldTokens.size() == marker.size()) {
            _heldTokens.clear();
            _heldText.clear();
            _thinking = !_thinking;
            out += _thinking ? "<think>" : "</think>";
        }
        return out;
    }

    /// @brief End of output.
    /// @return The text that was held back.
    std::string finish() {
        _heldTokens.clear();
        return std::exchange(_heldText, {});
    }
};
