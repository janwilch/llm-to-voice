#pragma once

#include <string_view>

/// @brief Redirects the log output of llama.cpp, ggml and llmvoice itself to a file, which is truncated.
/// An empty path restores the default output (stderr).
/// @throws std::runtime_error if the file cannot be opened; the previous target stays in place.
void setLogFile(std::string_view pathUtf8);

/// @brief Writes one line to the log file, or to stderr if none is set.
void logLine(std::string_view message);

/// @brief Writes one line to the log file. Does nothing if none is set.
void logLineToFile(std::string_view message);
