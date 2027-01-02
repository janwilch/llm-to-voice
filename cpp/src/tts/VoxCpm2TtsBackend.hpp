#pragma once

#include "ITtsBackend.hpp"

#include <memory>
#include <string>

/// @brief VoxCPM2 through llama.cpp's libmtmd.
/// @param modelPath The backbone GGUF.
/// @param mmprojPath The matching mmproj GGUF, which turns the output of the backbone into audio.
/// @throws std::runtime_error if the models cannot be loaded or are not VoxCPM2.
std::unique_ptr<ITtsBackend> createVoxCpm2TtsBackend(const std::string& modelPath, const std::string& mmprojPath);
