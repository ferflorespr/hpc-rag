// Bounded batches of text on stdin, one normalized lexical vector per line on stdout.
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

constexpr size_t width = 1024;
constexpr size_t batch = 2048;

void encode(const std::string& text, float* out) {
    uint32_t hash = 2166136261u;
    size_t length = 0;
    // Signed feature hashing keeps unrelated collisions centered near zero.
    for (size_t i = 0; i <= text.size(); ++i) {
        unsigned char c = text[i];
        if ('A' <= c && c <= 'Z') c += 'a' - 'A';
        if (('a' <= c && c <= 'z') || ('0' <= c && c <= '9')) {
            hash = (hash ^ c) * 16777619u;
            ++length;
        } else {
            if (length >= 4) {
                const float weight = length >= 7 ? 1.0f : 0.5f;
                out[hash % width] += (hash >> 31) ? weight : -weight;
            }
            hash = 2166136261u;
            length = 0;
        }
    }
    float norm = 0;
    for (size_t i = 0; i < width; ++i) {
        norm += std::abs(out[i]);
        out[i] = std::copysign(std::sqrt(std::abs(out[i])), out[i]);
    }
    if (norm > 0) {
        const float scale = 1.0f / std::sqrt(norm);
        for (size_t i = 0; i < width; ++i) out[i] *= scale;
    }
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::vector<std::string> lines(batch);
    while (std::cin) {
        int n = 0;
        while (n < static_cast<int>(batch) && std::getline(std::cin, lines[n])) ++n;
        if (n == 0) break;
        std::vector<float> vectors(n * width);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) encode(lines[i], vectors.data() + i * width);
        std::cout.write(reinterpret_cast<const char*>(vectors.data()), vectors.size() * sizeof(float));
    }
    return std::cout ? 0 : 1;
}
