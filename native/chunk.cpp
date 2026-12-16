// One synthetic document per line, with tab-separated paragraphs.
// Retain paragraph offsets so the original text can be checked before use.
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

std::string chunk(const std::string &line) {
    std::string result;
    bool space = true;
    for (unsigned char c : line) {
        if (c == '\t') {
            result += '\t';
            space = true;
        } else if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                   (c >= '0' && c <= '9')) {
            result += (c >= 'A' && c <= 'Z') ? c + ('a' - 'A') : c;
            space = false;
        } else if (!space) {
            result += ' ';
            space = true;
        }
    }
    return result;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::vector<std::string> lines;
    for (std::string line; std::getline(std::cin, line);)
        lines.push_back(line);

    #pragma omp parallel for schedule(static)
    for (long i = 0; i < static_cast<long>(lines.size()); ++i)
        lines[i] = chunk(lines[i]);

    for (const auto &line : lines)
        std::cout << line << '\n';
}
