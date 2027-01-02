#pragma once

#include <string>

/// @brief A part of the LLM output. Can start or end in the middle of a UTF-8 character.
struct LlmPiece {
    std::string text;
    /// @brief Whether it belongs to the model's reasoning instead of its answer.
    bool reasoning = false;
};
