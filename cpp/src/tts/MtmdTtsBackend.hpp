#pragma once

#include "ITtsBackend.hpp"

#include <memory>
#include <string>

/// @brief Any speech model that llama.cpp's libmtmd supports, detected from its files. Model-specific settings: see `traitsOf`.
/// @param modelPath The backbone GGUF.
/// @param mmprojPath The matching mmproj GGUF, which turns the output of the backbone into audio.
/// @throws std::runtime_error if the models cannot be loaded or do not generate speech.
std::unique_ptr<ITtsBackend> createMtmdTtsBackend(const std::string& modelPath, const std::string& mmprojPath);
