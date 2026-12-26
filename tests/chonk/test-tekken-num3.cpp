#include "../../src/unicode.h"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

static const std::vector<std::string> tekken_num3_exprs = {
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
};

static const std::vector<std::string> tekken_exprs = {
    "[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))*((?=[\\p{L}\\p{M}])([^A-Z]))+|[^\\r\\n\\p{L}\\p{N}]?((?=[\\p{L}\\p{M}])([^a-z]))+((?=[\\p{L}\\p{M}])([^A-Z]))*| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    "\\p{N}",
};

int main() {
    try {
        const std::string sample = "aBCd don't 1234567 !\r\n/  z";
        const std::vector<std::string> expected_num3 = { "a", "BCd", " don", "'t", " ", "1", "234", "567", " !\r\n/", " ", " z" };
        if (unicode_regex_split(sample, tekken_num3_exprs, false) != expected_num3) {
            return 1;
        }

        const std::vector<std::string> expected_tekken = { "a", "BCd", " don", "'t", " ", "1", "2", "3", "4", "5", "6", "7", " !\r\n/", " ", " z" };
        if (unicode_regex_split(sample, tekken_exprs, false) != expected_tekken) {
            return 2;
        }

        const std::string run(100000, 'A');
        if (unicode_regex_split(run, tekken_num3_exprs, false) != std::vector<std::string>{run}) {
            return 3;
        }
        if (unicode_regex_split(run, tekken_exprs, false) != std::vector<std::string>{run}) {
            return 4;
        }

        const std::string spaces(100000, ' ');
        if (unicode_regex_split(spaces, tekken_num3_exprs, false) != std::vector<std::string>{spaces}) {
            return 5;
        }

        std::string text;
        text.reserve(100000);
        for (int i = 0; i < 25000; ++i) {
            text += " abc";
        }
        if (unicode_regex_split(text, tekken_num3_exprs, false) != std::vector<std::string>(25000, " abc")) {
            return 6;
        }
        if (unicode_regex_split(text, tekken_exprs, false) != std::vector<std::string>(25000, " abc")) {
            return 7;
        }

        const auto digits = unicode_regex_split(std::string(100000, '9'), tekken_num3_exprs, false);
        if (digits.size() != 33334 || digits.front() != "9" || digits.back() != "999") {
            return 8;
        }

        // Non-ASCII digits and combining marks / trailing slash punctuation parity
        const std::string non_ascii_digits = "\xd9\xa1\xd9\xa2\xd9\xa3\xd9\xa4";
        const std::vector<std::string> expected_nad = { "\xd9\xa1", "\xd9\xa2\xd9\xa3\xd9\xa4" };
        if (unicode_regex_split(non_ascii_digits, tekken_num3_exprs, false) != expected_nad) {
            return 9;
        }
        const std::vector<std::string> expected_slash = { "!\r/", "!" };
        if (unicode_regex_split("!\r/!", tekken_num3_exprs, false) != expected_slash) {
            return 10;
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "%s\n", e.what());
        return 11;
    }
    return 0;
}
