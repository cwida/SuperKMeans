#pragma once

#include "superkmeans/common.h"
#include "superkmeans/distance_computers/base_computers.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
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
        : FhtBlockRotator(num_dimensions_, DrawPackedSigns(num_dimensions_, seed)) {}

    FhtBlockRotator(uint32_t num_dimensions_, std::vector<uint8_t> packed_signs_)
        : num_dimensions(num_dimensions_), packed_signs(std::move(packed_signs_)) {
        CheckDimensions(num_dimensions);
        if (packed_signs.size() != PackedSignsSize(num_dimensions)) {
            throw std::invalid_argument(
                "FhtBlockRotator requires " + std::to_string(PackedSignsSize(num_dimensions)) +
                " bytes of packed signs (got " + std::to_string(packed_signs.size()) + ")"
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

        flip_masks.resize(FHT_BLOCK_ROUNDS * num_dimensions);
        for (size_t i = 0; i < flip_masks.size(); ++i) {
            flip_masks[i] = ((packed_signs[i / 8] >> (i % 8)) & 1u) != 0 ? 0x80000000u : 0u;
        }
        unrotate_masks.resize(flip_masks.size());
        for (size_t round = 0; round < FHT_BLOCK_ROUNDS; ++round) {
            for (uint32_t j = 0; j < num_dimensions; ++j) {
                unrotate_masks[round * num_dimensions + j] = FlipMasks(round)[scatter_index[j]];
            }
        }
    }

    static size_t PackedSignsSize(const uint32_t num_dimensions_) {
        return FHT_BLOCK_ROUNDS * static_cast<size_t>(num_dimensions_) / 8;
    }

    const std::vector<uint8_t>& GetPackedSigns() const { return packed_signs; }

    size_t GetInMemorySizeInBytes() const {
        return sizeof(*this) + packed_signs.capacity() * sizeof(uint8_t) +
               block_sizes.capacity() * sizeof(uint32_t) + block_scales.capacity() * sizeof(float) +
               (gather_index.capacity() + scatter_index.capacity() + flip_masks.capacity() +
                unrotate_masks.capacity()) *
                   sizeof(uint32_t);
    }

    /**
     * @brief Rotates vectors. vectors and out_buffer are the same buffer or do not overlap.
     *
     * @param vectors Input vectors (row-major, n × d)
     * @param out_buffer Output vectors (row-major, n × d)
     * @param n Number of vectors
     */
    void Rotate(const float* vectors, float* out_buffer, const size_t n) const {
        std::unique_ptr<float[]> scratch(new float[num_dimensions]);
        for (size_t i = 0; i < n; ++i) {
            float* current = out_buffer + i * num_dimensions;
            float* other = scratch.get();
            UtilsComputer<Quantization::f32>::FlipSign(
                vectors + i * num_dimensions, current, FlipMasks(0), num_dimensions
            );
            for (size_t round = 0; round < FHT_BLOCK_ROUNDS; ++round) {
                TransformBlocks(current);
                if (round + 1 < FHT_BLOCK_ROUNDS) {
                    FhtComputer::GatherFlip(
                        current, other, gather_index.data(), FlipMasks(round + 1), num_dimensions
                    );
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
        std::unique_ptr<float[]> scratch(new float[num_dimensions]);
        for (size_t i = 0; i < n; ++i) {
            float* current = out_buffer + i * num_dimensions;
            float* other = scratch.get();
            if (current != rotated_vectors + i * num_dimensions) {
                std::memcpy(
                    current, rotated_vectors + i * num_dimensions, num_dimensions * sizeof(float)
                );
            }
            for (size_t round = FHT_BLOCK_ROUNDS; round-- > 0;) {
                TransformBlocks(current);
                if (round > 0) {
                    FhtComputer::GatherFlip(
                        current, other, scatter_index.data(), UnrotateMasks(round), num_dimensions
                    );
                    std::swap(current, other);
                }
            }
            UtilsComputer<Quantization::f32>::FlipSign(
                current, current, FlipMasks(0), num_dimensions
            );
        }
    }

  private:
    uint32_t num_dimensions;
    std::vector<uint8_t> packed_signs;   // FHT_BLOCK_ROUNDS × num_dimensions signs, 8 per byte
    std::vector<uint32_t> block_sizes;   // Power-of-two blocks of num_dimensions, largest first
    std::vector<float> block_scales;     // 1 / sqrt(block size)
    std::vector<uint32_t> gather_index;  // (i * stride) mod num_dimensions
    std::vector<uint32_t> scatter_index; // Inverse of gather_index
    std::vector<uint32_t> flip_masks;    // FHT_BLOCK_ROUNDS × num_dimensions sign masks
    std::vector<uint32_t> unrotate_masks;

    static void CheckDimensions(const uint32_t num_dimensions_) {
        if (num_dimensions_ < FHT_BLOCK_MIN_DIMS || num_dimensions_ > FHT_BLOCK_MAX_DIMS ||
            num_dimensions_ % FHT_BLOCK_DIM_MULTIPLE != 0) {
            throw std::invalid_argument(
                "FhtBlockRotator requires dimensionality to be a multiple of " +
                std::to_string(FHT_BLOCK_DIM_MULTIPLE) + " in [" +
                std::to_string(FHT_BLOCK_MIN_DIMS) + ", " + std::to_string(FHT_BLOCK_MAX_DIMS) +
                "] (got " + std::to_string(num_dimensions_) + ")"
            );
        }
    }

    // RaBitQ-Library's signs: bit i % 8 of the top byte of mt19937 output (r * d + i) / 8
    static std::vector<uint8_t> DrawPackedSigns(
        const uint32_t num_dimensions_,
        const uint32_t seed
    ) {
        CheckDimensions(num_dimensions_);
        std::mt19937 gen(seed);
        std::vector<uint8_t> signs(PackedSignsSize(num_dimensions_));
        for (uint8_t& byte : signs) {
            byte = static_cast<uint8_t>(gen() >> 24u);
        }
        return signs;
    }

    const uint32_t* FlipMasks(const size_t round) const {
        return flip_masks.data() + round * num_dimensions;
    }

    const uint32_t* UnrotateMasks(const size_t round) const {
        return unrotate_masks.data() + round * num_dimensions;
    }

    /**
     * @brief Normalized fast Walsh-Hadamard transform of every block, in place.
     */
    void TransformBlocks(float* x) const {
        size_t offset = 0;
        for (size_t b = 0; b < block_sizes.size(); ++b) {
            FhtComputer::Hadamard(x + offset, block_sizes[b], block_scales[b]);
            offset += block_sizes[b];
        }
    }
};

} // namespace skmeans
