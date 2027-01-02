#pragma once

#include <string>
#include <string_view>
#include <utility>

/// @brief Replaces (parentheses) in `text` with commas, for models that take them for instructions and do not speak them.
/// Includes the full-width ones of Chinese and Japanese. Attached ones are only removed: "dog(s)" -> "dogs".
inline std::string replaceParentheses(std::string text) {
    static constexpr std::string_view whitespace = " \t\r\n";
    static constexpr std::string_view punctuation = ".!?,;:";

    for (const auto& [wide, ascii] : { std::pair { "\uFF08", " (" }, std::pair { "\uFF09", ")" } }) {
        for (size_t at = 0; (at = text.find(wide, at)) != std::string::npos;) {
            text.replace(at, std::string_view(wide).size(), ascii);
        }
    }

    std::string replaced;
    bool comma = false; // due before the next word
    bool attached = false;

    const auto trimEnd = [&] {
        while (!replaced.empty() && whitespace.contains(replaced.back())) {
            replaced.pop_back();
        }
    };

    for (const char c : text) {
        if (c == '(') {
            attached = !replaced.empty() && !whitespace.contains(replaced.back()) && !punctuation.contains(replaced.back());
            comma = !attached;
        }
        else if (c == ')') {
            comma = !attached;
            attached = false;
        }
        else if (comma && !whitespace.contains(c)) {
            trimEnd();
            if (!replaced.empty() && !punctuation.contains(c)) {
                replaced += punctuation.contains(replaced.back()) ? " " : ", ";
            }
            replaced += c;
            comma = false;
        }
        else {
            replaced += c;
        }
    }

    trimEnd();
    return replaced;
}
