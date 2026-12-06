/**
 * @file V0-hamming-distance.cpp
 * @brief 256-bit Hamming distance computation using bitwise XOR and SWAR popcount.
 * @authors Hoàng Ngọc (23120146)
 * @date 2026-10-24
 */

#include "V0-mactching.hpp"

int V0__matching_hamming_distance(
    const BriefDescriptor& descriptor_a,
    const BriefDescriptor& descriptor_b
) {
    int distance = 0;
    // XOR exposes differing bits; popcount sums the set bits across all 8 descriptor words.
    for (std::size_t i = 0; i < BriefDescriptor::kWordCount; ++i) {
        distance += __builtin_popcount(descriptor_a.words[i] ^ descriptor_b.words[i]);
    }
    return distance;
}
