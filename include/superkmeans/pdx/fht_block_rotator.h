#pragma once

#include "superkmeans/common.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace skmeans {

/**
 * @brief Random orthonormal rotation in O(d log d) per vector.
 *
 * Splits d into power-of-two blocks (768 = 512 + 256). Each of FHT_BLOCK_ROUNDS rounds flips signs
 * and applies a normalized Walsh-Hadamard transform to every block; a stride permutation between
 * rounds mixes the blocks. Same rotation as RaBitQ-Library's FhtBlockRotator for the same seed.
 * Reference: https://github.com/VectorDB-NTU/RaBitQ-Library/blob/main/docs/formats.md#fht-rotations
 *
 * Rotate and Unrotate keep no state, so they can run concurrently on disjoint rows.
 */
class FhtBlockRotator {
    static_assert(
        FHT_BLOCK_ROUNDS % 2 == 1,
        "An odd number of rounds leaves the result in the output row"
    );

  public:
    /**
     * @brief Constructor
     *
     * @param num_dimensions_ A multiple of FHT_BLOCK_DIM_MULTIPLE in [FHT_BLOCK_MIN_DIMS,
     * FHT_BLOCK_MAX_DIMS]
     * @param seed Random seed for the signs
     */
    explicit FhtBlockRotator(uint32_t num_dimensions_, uint32_t seed = 42)
        : num_dimensions(num_dimensions_) {
        if (num_dimensions < FHT_BLOCK_MIN_DIMS || num_dimensions > FHT_BLOCK_MAX_DIMS ||
            num_dimensions % FHT_BLOCK_DIM_MULTIPLE != 0) {
            throw std::invalid_argument(
                "FhtBlockRotator requires dimensionality to be a multiple of " +
                std::to_string(FHT_BLOCK_DIM_MULTIPLE) + " in [" +
                std::to_string(FHT_BLOCK_MIN_DIMS) + ", " + std::to_string(FHT_BLOCK_MAX_DIMS) +
                "] (got " + std::to_string(num_dimensions) + ")"
            );
        }
        for (uint32_t block = FHT_BLOCK_MAX_DIMS; block >= FHT_BLOCK_DIM_MULTIPLE; block /= 2) {
            if ((num_dimensions & block) != 0) {
                block_sizes.push_back(block);
                block_scales.push_back(1.0f / std::sqrt(static_cast<float>(block)));
            }
        }

        uint64_t stride =
            (num_dimensions * FHT_BLOCK_STRIDE_NUMERATOR / FHT_BLOCK_STRIDE_DENOMINATOR) | 1u;
        while (std::gcd(stride, uint64_t{num_dimensions}) != 1) {
            stride += 2;
        }
        gather_index.resize(num_dimensions);
        scatter_index.resize(num_dimensions);
        for (uint32_t i = 0; i < num_dimensions; ++i) {
            gather_index[i] = static_cast<uint32_t>((i * stride) % num_dimensions);
            scatter_index[gather_index[i]] = i;
        }

        // RaBitQ-Library's signs: bit i % 8 of the top byte of mt19937 output (r * d + i) / 8
        std::mt19937 gen(seed);
        flip_masks.resize(FHT_BLOCK_ROUNDS * num_dimensions);
        for (size_t k = 0; k < flip_masks.size(); k += 8) {
            const uint32_t byte = static_cast<uint32_t>(gen() >> 24u);
            for (size_t bit = 0; bit < 8; ++bit) {
                flip_masks[k + bit] = ((byte >> bit) & 1u) != 0 ? 0x80000000u : 0u;
            }
        }
    }

    /**
     * @brief Rotates vectors. vectors and out_buffer are the same buffer or do not overlap.
     *
     * @param vectors Input vectors (row-major, n × d)
     * @param out_buffer Output vectors (row-major, n × d)
     * @param n Number of vectors
     */
    void Rotate(const float* vectors, float* out_buffer, const size_t n) const {
        std::vector<float> scratch(num_dimensions);
        for (size_t i = 0; i < n; ++i) {
            float* current = out_buffer + i * num_dimensions;
            float* other = scratch.data();
            const float* in = vectors + i * num_dimensions;
            const uint32_t* first_masks = FlipMasks(0);
            for (uint32_t j = 0; j < num_dimensions; ++j) {
                current[j] = FlipBits(in[j], first_masks[j]);
            }
            for (size_t round = 0; round < FHT_BLOCK_ROUNDS; ++round) {
                TransformBlocks(current);
                if (round + 1 < FHT_BLOCK_ROUNDS) {
                    // Gather with the next round's sign flip
                    const uint32_t* masks = FlipMasks(round + 1);
                    for (uint32_t j = 0; j < num_dimensions; ++j) {
                        other[j] = FlipBits(current[gather_index[j]], masks[j]);
                    }
                    std::swap(current, other);
                }
            }
        }
    }

    /**
     * @brief Inverse of Rotate: the rounds in reverse order, with the inverse permutation.
     * rotated_vectors and out_buffer are the same buffer or do not overlap.
     *
     * @param rotated_vectors Rotated vectors (row-major, n × d)
     * @param out_buffer Output vectors (row-major, n × d)
     * @param n Number of vectors
     */
    void Unrotate(const float* rotated_vectors, float* out_buffer, const size_t n) const {
        std::vector<float> scratch(num_dimensions);
        for (size_t i = 0; i < n; ++i) {
            float* current = out_buffer + i * num_dimensions;
            float* other = scratch.data();
            if (current != rotated_vectors + i * num_dimensions) {
                std::memcpy(
                    current, rotated_vectors + i * num_dimensions, num_dimensions * sizeof(float)
                );
            }
            for (size_t round = FHT_BLOCK_ROUNDS; round-- > 0;) {
                TransformBlocks(current);
                if (round > 0) {
                    // Undo the round's sign flip, then the gather before it
                    const uint32_t* masks = FlipMasks(round);
                    for (uint32_t j = 0; j < num_dimensions; ++j) {
                        const uint32_t source = scatter_index[j];
                        other[j] = FlipBits(current[source], masks[source]);
                    }
                    std::swap(current, other);
                }
            }
            const uint32_t* first_masks = FlipMasks(0);
            for (uint32_t j = 0; j < num_dimensions; ++j) {
                current[j] = FlipBits(current[j], first_masks[j]);
            }
        }
    }

  private:
    uint32_t num_dimensions;
    std::vector<uint32_t> block_sizes;   // Power-of-two blocks of num_dimensions, largest first
    std::vector<float> block_scales;     // 1 / sqrt(block size)
    std::vector<uint32_t> gather_index;  // (i * stride) mod num_dimensions
    std::vector<uint32_t> scatter_index; // Inverse of gather_index
    std::vector<uint32_t> flip_masks;    // FHT_BLOCK_ROUNDS × num_dimensions sign masks

    const uint32_t* FlipMasks(const size_t round) const {
        return flip_masks.data() + round * num_dimensions;
    }

    // memcpy rather than UtilsComputer::FlipSign, whose scalar version type-puns through uint32_t*
    static float FlipBits(const float value, const uint32_t mask) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        bits ^= mask;
        float flipped;
        std::memcpy(&flipped, &bits, sizeof(flipped));
        return flipped;
    }

    /**
     * @brief Normalized fast Walsh-Hadamard transform of every block, in place.
     */
    void TransformBlocks(float* x) const {
        size_t offset = 0;
        for (size_t b = 0; b < block_sizes.size(); ++b) {
            Hadamard(x + offset, block_sizes[b], block_scales[b]);
            offset += block_sizes[b];
        }
    }

    /**
     * @brief Walsh-Hadamard transform of a block of at least 32, scaled by scale. The first three
     * stages run as an 8-point network and the last applies the scale, so the compiler vectorizes.
     */
    static void Hadamard(float* block, const size_t length, const float scale) {
        for (size_t i = 0; i < length; i += 8) {
            float* v = block + i;
            const float a0 = v[0] + v[1], a1 = v[0] - v[1];
            const float a2 = v[2] + v[3], a3 = v[2] - v[3];
            const float a4 = v[4] + v[5], a5 = v[4] - v[5];
            const float a6 = v[6] + v[7], a7 = v[6] - v[7];
            const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
            const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
            v[0] = b0 + b4;
            v[4] = b0 - b4;
            v[1] = b1 + b5;
            v[5] = b1 - b5;
            v[2] = b2 + b6;
            v[6] = b2 - b6;
            v[3] = b3 + b7;
            v[7] = b3 - b7;
        }
        size_t half = 8;
        for (; half * 2 < length; half *= 2) {
            for (size_t i = 0; i < length; i += 2 * half) {
                float* SKM_RESTRICT lo = block + i;
                float* SKM_RESTRICT hi = block + i + half;
                SKM_VECTORIZE_LOOP
                for (size_t j = 0; j < half; ++j) {
                    const float a = lo[j];
                    const float c = hi[j];
                    lo[j] = a + c;
                    hi[j] = a - c;
                }
            }
        }
        float* SKM_RESTRICT lo = block;
        float* SKM_RESTRICT hi = block + half;
        SKM_VECTORIZE_LOOP
        for (size_t j = 0; j < half; ++j) {
            const float a = lo[j];
            const float c = hi[j];
            lo[j] = (a + c) * scale;
            hi[j] = (a - c) * scale;
        }
    }
};

} // namespace skmeans
