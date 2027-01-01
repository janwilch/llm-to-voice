#pragma once

#include <algorithm>
#include <string>
#include <string_view>

/// @brief Removes `<think>...</think>` blocks from text that arrives in pieces. The LLM backend marks reasoning this way for every model, and it should not make it into the final output.
/// A block that is never closed (e.g. cancelled while reasoning) is dropped as well.
class ThinkFilter {
    static constexpr std::string_view thinkStart = "<think>";
    static constexpr std::string_view thinkEnd = "</think>";

    /// @brief Text that could still turn out to be (part of) a marker.
    std::string _held;
    bool _inThink = false;

    /// @brief The current generation string may *end* like "... <thi", i.e. the "nk>" has not been generated yet. This returns the length of the longest suffix of `text` that is still a proper prefix of `marker`, which is the tail that cannot be emitted yet.
    static size_t heldPrefixLength(const std::string_view text, const std::string_view marker) {
        for (size_t size = std::min(text.size(), marker.size() - 1); size > 0; --size) {
            if (marker.starts_with(text.substr(text.size() - size))) {
                return size;
            }
        }

        return 0;
    }

public:
    void reset() {
        _held.clear();
        _inThink = false;
    }

    /// @brief Appends the part of `piece` outside think blocks to `out`. A possible marker at the end is held back until the next piece.
    void feed(const std::string_view piece, std::string& out) {
        _held += piece;

        while (!_held.empty()) {
            const std::string_view marker = _inThink ? thinkEnd : thinkStart;
            const size_t markerIdx = _held.find(marker);

            if (markerIdx == std::string::npos) {
                // hold back what could still become the marker
                const size_t held = heldPrefixLength(_held, marker);
                if (!_inThink) {
                    out.append(_held, 0, _held.size() - held);
                }

                _held.erase(0, _held.size() - held);
                return;
            }

            if (!_inThink) {
                out.append(_held, 0, markerIdx);
            }

            _held.erase(0, markerIdx + marker.size());
            _inThink = !_inThink;
        }
    }

    /// @brief End of input: appends any held text to `out`, unless it belongs to an unclosed think block.
    void finish(std::string& out) {
        if (!_inThink) {
            out += _held;
        }

        reset();
    }
};
