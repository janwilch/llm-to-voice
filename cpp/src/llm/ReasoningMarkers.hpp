#pragma once

#include "LlmPiece.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

/// @brief Separates the model's reasoning from its answer. Removes the markers around the reasoning and any whitespace before the answer, e.g. the blank lines that usually follow the reasoning.
/// Compares tokens, as markers can consist of several, and those that are control tokens have no text.
class ReasoningMarkers {
    std::vector<int32_t> _start;
    std::vector<int32_t> _end;
    bool _thinking;

    /// @brief The beginning of a marker, held back until the next token decides.
    std::vector<int32_t> _heldTokens;
    std::string _heldText;

    bool _answerStarted = false;

    /// @brief Takes the text that was held back.
    LlmPiece release() {
        _heldTokens.clear();
        return { .text = std::exchange(_heldText, {}), .reasoning = _thinking };
    }

    /// @brief Removes whitespace before the answer, which can span several pieces.
    LlmPiece trimmed(LlmPiece piece) {
        if (!piece.reasoning && !_answerStarted) {
            piece.text.erase(0, std::min(piece.text.find_first_not_of(" \t\r\n"), piece.text.size()));
            _answerStarted = !piece.text.empty();
        }
        return piece;
    }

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
            out = release();
            if (!continues()) {
                out.text += text;
                return trimmed(std::move(out));
            }
        }

        _heldTokens.push_back(token);
        _heldText += text;
        if (_heldTokens.size() == marker.size()) {
            _heldTokens.clear();
            _heldText.clear();
            _thinking = !_thinking;
        }
        return trimmed(std::move(out));
    }

    /// @brief End of output.
    /// @return The text that was held back, can be empty.
    LlmPiece finish() {
        return trimmed(release());
    }
};
