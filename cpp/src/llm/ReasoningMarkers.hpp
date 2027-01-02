#pragma once

#include "LlmPiece.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

/// @brief Separates the model's reasoning from its answer and removes the markers around it.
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
    /// @return The piece to output now. Its text can be empty.
    LlmPiece feed(const int32_t token, const std::string& text) {
        const std::vector<int32_t>& marker = _thinking ? _end : _start;
        const auto continues = [&] { return _heldTokens.size() < marker.size() && marker[_heldTokens.size()] == token; };

        // a marker only completes without any text to output, so one flag is enough
        LlmPiece out { .text = "", .reasoning = _thinking };
        if (!continues()) {
            // not a marker after all, but the token can start another one
            out = finish();
            if (!continues()) {
                out.text += text;
                return out;
            }
        }

        _heldTokens.push_back(token);
        _heldText += text;
        if (_heldTokens.size() == marker.size()) {
            _heldTokens.clear();
            _heldText.clear();
            _thinking = !_thinking;
        }
        return out;
    }

    /// @brief End of output.
    /// @return The text that was held back, can be empty.
    LlmPiece finish() {
        _heldTokens.clear();
        return { .text = std::exchange(_heldText, {}), .reasoning = _thinking };
    }
};
