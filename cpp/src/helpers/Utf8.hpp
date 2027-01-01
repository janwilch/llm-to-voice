#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <string_view>

/// @brief The number of leading ones in a UTF8 byte signals how many subsequent bytes are needed for the full character (i.e. `0xxxxxxx` = 1 byte, `110xxxxx` = 2 bytes, `1110xxxx` = 3, `11110xxx` = 4).
/// @return 0 if `lead` cannot start a character at all.
inline size_t utf8LeadLength(const unsigned char lead) {
    const int ones = std::countl_one(lead);
    if (ones == 0) {
        return 1;
    }

    if (ones >= 2 && ones <= 4) {
        // 0xF5..0xF7 look like 4-byte leads but encode code points past U+10FFFF
        return lead >= 0xF5 ? 0 : static_cast<size_t>(ones);
    }

    // this is either a continuation or invalid
    return 0;
}

/// @brief Whether `byte` is a UTF8 continuation byte (`10xxxxxx`).
inline bool isUtf8Continuation(const unsigned char byte) {
    return (byte & 0xC0) == 0x80;
}

/// @brief Length of the longest prefix of `text` that has at most `maxBytes` bytes and does not end inside a character.
/// Malformed bytes count as characters of their own, so they are never mistaken for a character that is still incomplete.
inline size_t utf8PrefixLength(const std::string_view text, const size_t maxBytes) {
    const size_t size = std::min(text.size(), maxBytes);

    if (size < text.size() && !isUtf8Continuation(text[size])) {
        return size; // a new character starts right after the cut
    }

    // an incomplete character has at most 3 of its 4 bytes before the cut
    for (size_t back = 1; back <= std::min<size_t>(size, 3); ++back) {
        const unsigned char byte = text[size - back];
        if (!isUtf8Continuation(byte)) {
            return utf8LeadLength(byte) > back ? size - back : size;
        }
    }

    return size;
}
