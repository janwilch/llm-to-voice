#include "../src/tts/Parentheses.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <string>
#include <utility>

TEST_CASE("parentheses become commas") {
    const auto [text, expected] = GENERATE(table<std::string, std::string>({
        { "No parentheses, here.", "No parentheses, here." },
        { "(By the way, I like it.)", "By the way, I like it." },
        { "I like it (by the way).", "I like it, by the way." },
        { "My dog (a beagle) barks.", "My dog, a beagle, barks." },
        { "It works. (Really!) Trust me.", "It works. Really! Trust me." },
        { "It ( a ) b", "It, a, b" },
        { "(laughs) Hello", "laughs, Hello" },
        { "Bring the dog(s) in.", "Bring the dogs in." },
        { "one (two (three) four) five", "one, two, three, four, five" },
        { "Nice :)", "Nice :" },
        { "never (closed", "never, closed" },
        { "\u6211\uFF08\u4F60\uFF09\u4ED6", "\u6211, \u4F60, \u4ED6" },
        { "()", "" },
        { "", "" },
    }));
    CAPTURE(text);

    CHECK(replaceParentheses(text) == expected);
}
