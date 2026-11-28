#include "Log.hpp"

#include "llama.h"
#include "qwen.h"

#include <cstdio>
#include <filesystem>
#include <format>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
std::mutex logMutex;
std::FILE* logFile = nullptr; // guarded by logMutex

void write(const std::string_view text, const std::string_view suffix, const bool fallBackToStderr) {
    std::lock_guard lock(logMutex);

    std::FILE* out = logFile;
    if (out == nullptr && fallBackToStderr) {
        out = stderr;
    }
    if (out == nullptr) {
        return;
    }

    std::fwrite(text.data(), 1, text.size(), out);
    std::fwrite(suffix.data(), 1, suffix.size(), out);
    // flushed every time: the last lines before a native crash matter most
    std::fflush(out);
}

// llama.cpp and ggml: messages bring their own newlines
void onGgmlLog(const ggml_log_level level, const char* text, void*) {
    // CONT continues the previous message, so it shares that message's fate
    thread_local bool dropped = false;
    if (level != GGML_LOG_LEVEL_CONT) {
        dropped = level == GGML_LOG_LEVEL_DEBUG;
    }

    if (!dropped) {
        write(text, "", true);
    }
}

// qwentts.cpp: messages come without a trailing newline
void onQtLog(const qt_log_level level, const char* message, void*) {
    if (level != QT_LOG_DEBUG) {
        write(message, "\n", true);
    }
}

void installCallbacks(const bool toFile) {
    // also sets ggml's callback
    llama_log_set(toFile ? onGgmlLog : nullptr, nullptr);
    qt_log_set(toFile ? onQtLog : nullptr, nullptr);
}

std::FILE* openForWriting(const std::string_view pathUtf8) {
    const std::filesystem::path path(std::u8string(pathUtf8.begin(), pathUtf8.end()));

#ifdef _WIN32
    // fopen would read the path in the ANSI code page
    return _wfopen(path.c_str(), L"w");
#else
    return std::fopen(path.c_str(), "w");
#endif
}
}

void setLogFile(const std::string_view pathUtf8) {
    std::FILE* next = nullptr;
    if (!pathUtf8.empty()) {
        next = openForWriting(pathUtf8);
        if (next == nullptr) {
            throw std::runtime_error(std::format("cannot open log file: {}", pathUtf8));
        }
    }

    {
        std::lock_guard lock(logMutex);
        if (logFile != nullptr) {
            std::fclose(logFile);
        }
        logFile = next;
    }

    installCallbacks(next != nullptr);
}

void reinstallLogCallbacks() {
    {
        std::lock_guard lock(logMutex);
        if (logFile == nullptr) {
            return;
        }
    }

    installCallbacks(true);
}

void logLine(const std::string_view message) {
    write(message, "\n", true);
}

void logLineToFile(const std::string_view message) {
    write(message, "\n", false);
}
