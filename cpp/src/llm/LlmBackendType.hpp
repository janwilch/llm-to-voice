#pragma once

#include <string>

enum class LlmBackendType {
    None,
    LlamaCpp,
    Fake
};

inline std::string to_string(const LlmBackendType backend) {
    switch (backend) {
        case LlmBackendType::None:
            return "none";

        case LlmBackendType::LlamaCpp:
            return "llama.cpp";

        case LlmBackendType::Fake:
            return "fake";
    }

    return "unknown";
}
