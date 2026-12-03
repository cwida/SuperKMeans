#pragma once

#include "superkmeans/allocator.h"
#include "superkmeans/distance_computers/base_computers.h"
#include "superkmeans/executor.h"
#include "superkmeans/pdx/fht_block_rotator.h"
#include "superkmeans/pdx/utils.h"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>

#include <Eigen/Dense>

namespace skmeans {

/**
 * @brief Compute the ADSampling ratio on the fly.
 *
 * @param visited_dimensions Number of dimensions already visited
 * @param num_dimensions Total number of dimensions
 * @param epsilon0 Pruning threshold parameter
 * @return The computed sampling ratio
 */
inline float ComputeADSamplingRatio(
    size_t visited_dimensions,
    size_t num_dimensions,
    float epsilon0
) {
    if (visited_dimensions == 0 || visited_dimensions >= num_dimensions)
        return 1.0f;
    const double eps0 = static_cast<double>(epsilon0);
    const double ratio = static_cast<double>(visited_dimensions) /
                         static_cast<double>(num_dimensions) *
                         (1.0 + eps0 / std::sqrt(static_cast<double>(visited_dimensions))) *
                         (1.0 + eps0 / std::sqrt(static_cast<double>(visited_dimensions)));
    return static_cast<float>(ratio);
}

inline bool UsesFhtRotation(const size_t num_dimensions) {
    return num_dimensions >= D_THRESHOLD_FOR_FHT_ROTATION && num_dimensions <= FHT_BLOCK_MAX_DIMS &&
           num_dimensions % FHT_BLOCK_DIM_MULTIPLE == 0;
}

/**
 * @brief ADSampling pruner
 *
 * Implements Adaptive Dimension Sampling (ADSampling) which enables early termination
 * during distance computations by predicting whether a candidate can be pruned based
 * on partial distance calculations. Uses a random rotation matrix to ensure dimensions
 * contribute equally to the distance.
 * Reference: https://dl.acm.org/doi/abs/10.1145/3589282
 *
 * When UsesFhtRotation(d), uses an FhtBlockRotator (O(d log d) per vector) instead of a dense
 * orthonormal matrix.
 *
 * Rotations run on the bound executor (SetExecutor), serially when unbound. Rotate and Unrotate
 * release its threads when they return. Their scratch comes from the bound allocator.
 */
class ADSamplingPruner : public ExecutorHolder, public AllocatorHolder {
    using MatrixR = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

  public:
    uint32_t num_dimensions;
    std::vector<float> ratios; // Precomputed pruning threshold ratios

    /**
     * @brief Constructor
     *
     * @param num_dimensions_
     * @param epsilon0 Pruning threshold parameter (higher = more aggressive pruning, less accuracy)
     * @param seed Random seed for reproducible rotation matrix generation
     * @param data_already_rotated The caller rotates the data itself: no rotation is built, and
     * Rotate/Unrotate warn and copy the vectors unchanged
     * @param allocator Allocates the rotation and the scratch (not owned); nullptr: the heap
     */
    ADSamplingPruner(
        uint32_t num_dimensions_,
        float epsilon0,
        uint32_t seed = 42,
        bool data_already_rotated = false,
        MemoryAllocator* allocator = nullptr
    )
        : num_dimensions(num_dimensions_), epsilon0(epsilon0) {
        SetAllocator(allocator);
        InitializeRatios();
        if (data_already_rotated) {
            return;
        }
        if (UsesFhtRotation(num_dimensions)) {
            fht_rotator = std::make_unique<FhtBlockRotator>(num_dimensions, seed);
            return;
        }
        std::mt19937 gen(seed); // NOLINT(bugprone-narrowing-conversions)
        matrix = AllocateBuffer<float>(
            GetAllocator(), static_cast<size_t>(num_dimensions) * num_dimensions
        );
        Eigen::Map<MatrixR> rotation(matrix.get(), num_dimensions, num_dimensions);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        for (uint32_t i = 0; i < num_dimensions; ++i) {
            for (uint32_t j = 0; j < num_dimensions; ++j) {
                rotation(i, j) = dist(gen);
            }
        }
        const Eigen::HouseholderQR<MatrixR> qr(rotation);
        rotation = qr.householderQ() * MatrixR::Identity(num_dimensions, num_dimensions);
    }

    /**
     * @brief Pre-computes pruning threshold ratios for all dimension indices.
     *
     * Called during construction and when epsilon0 changes.
     */
    void InitializeRatios() {
        // + 1 to be able to map n_dims to 1.0f, avoiding a branch in GetPruningThreshold
        ratios.resize(num_dimensions + 1);
        for (size_t i = 0; i < num_dimensions + 1; ++i) {
            ratios[i] = GetRatio(i);
        }
    }

    /**
     * @brief Updates the pruning threshold parameter and recalculates ratios.
     * @param eps0 New epsilon0 value
     */
    void SetEpsilon0(float eps0) {
        epsilon0 = eps0;
        InitializeRatios();
    }

    /**
     * @brief Computes the pruning threshold for a given number of visited dimensions.
     *
     * @param best_candidate Current best candidate (threshold)
     * @param current_dimension_idx Number of dimensions visited so far
     * @return Pruning threshold - vectors with partial distance above this can be pruned
     */
    skmeans_distance_t GetPruningThreshold(
        const KNNCandidate& best_candidate,
        const uint32_t current_dimension_idx
    ) const {
        return best_candidate.distance * ratios[current_dimension_idx];
    }

    /**
     * @brief Rotates vectors
     *
     * Transforms vectors to a rotated space where dimensions contribute more equally
     * to the total distance, enabling effective early termination.
     *
     * For FHT path: runs the FhtBlockRotator on every row, in parallel.
     * For matrix path: computes out = vectors * matrix^T.
     *
     * With IN_PLACE, callers pass the same pointer for vectors and out_buffer. The FHT path
     * already transforms rows in place. The matrix path cannot alias its GEMM operands,
     * so it walks ROTATION_BLOCK_SIZE rows per worker at a time through a scratch buffer.
     *
     * @tparam IN_PLACE Whether vectors and out_buffer are the same buffer
     * @param vectors Input vectors (row-major, n × num_dimensions)
     * @param out_buffer Output buffer for rotated vectors (n × num_dimensions)
     * @param n Number of vectors to rotate
     */
    template <bool IN_PLACE = false>
    void Rotate(const float* vectors, float* out_buffer, const uint32_t n) const {
        ParallelSection parallel_section(GetExecutor());
        if (WarnIfNoRotation(vectors, out_buffer, n)) {
            return;
        }
        if (fht_rotator) {
            GetExecutor().ParallelFor(n, [&](size_t begin, size_t end, size_t) {
                fht_rotator->Rotate(
                    vectors + begin * num_dimensions,
                    out_buffer + begin * num_dimensions,
                    end - begin
                );
            });
            return;
        }
        if constexpr (IN_PLACE) {
            const size_t n_block_rows =
                std::min<size_t>(ROTATION_BLOCK_SIZE * GetExecutor().NumWorkers(), n);
            auto tmp_block = AllocateBuffer<float>(GetAllocator(), n_block_rows * num_dimensions);
            for (size_t i = 0; i < n; i += n_block_rows) {
                const size_t n_rows = std::min(n_block_rows, static_cast<size_t>(n) - i);
                float* dst = out_buffer + i * num_dimensions;
                std::memcpy(tmp_block.get(), dst, n_rows * num_dimensions * sizeof(float));
                RotateImpl(tmp_block.get(), dst, static_cast<uint32_t>(n_rows));
            }
        } else {
            RotateImpl(vectors, out_buffer, n);
        }
    }

    /**
     * @brief Computes out = vectors * matrix^T. Operands must not alias.
     *
     * Single-threaded GEMMs over blocks of ROTATION_BLOCK_SIZE rows, run in parallel.
     *
     * @param vectors Input vectors (row-major, n × num_dimensions)
     * @param out_buffer Output buffer for rotated vectors (n × num_dimensions)
     * @param n Number of vectors to rotate
     */
    void RotateImpl(
        const float* SKM_RESTRICT vectors,
        float* SKM_RESTRICT out_buffer,
        const uint32_t n
    ) const {
        const char trans_a = 'T';
        const char trans_b = 'N';
        int m = static_cast<int>(num_dimensions);
        int k = static_cast<int>(num_dimensions);
        float alpha = 1.0f;
        float beta = 0.0f;
        int lda = static_cast<int>(num_dimensions);
        int ldb = static_cast<int>(num_dimensions);
        int ldc = static_cast<int>(num_dimensions);
        const size_t n_blocks =
            (static_cast<size_t>(n) + ROTATION_BLOCK_SIZE - 1) / ROTATION_BLOCK_SIZE;
        GetExecutor().ParallelFor(n_blocks, [&](size_t block_begin, size_t block_end, size_t) {
            for (size_t block = block_begin; block < block_end; ++block) {
                const size_t row = block * ROTATION_BLOCK_SIZE;
                int n_rows =
                    static_cast<int>(std::min(ROTATION_BLOCK_SIZE, static_cast<size_t>(n) - row));
                Sgemm(
                    trans_a,
                    trans_b,
                    m,
                    n_rows,
                    k,
                    alpha,
                    matrix.get(),
                    lda,
                    vectors + row * num_dimensions,
                    ldb,
                    beta,
                    out_buffer + row * num_dimensions,
                    ldc
                );
            }
        });
    }

    /**
     * @brief Unrotate vectors (inverse of Rotate).
     * For orthonormal matrix Q: Rotate does out = vectors * Q^T, so Unrotate does out = vectors * Q
     * For FHT: runs the FhtBlockRotator's inverse on every row
     * Like Rotate, it runs in parallel over rows.
     */
    void Unrotate(
        const float* SKM_RESTRICT rotated_vectors,
        float* SKM_RESTRICT out_buffer,
        const uint32_t n
    ) const {
        ParallelSection parallel_section(GetExecutor());
        if (WarnIfNoRotation(rotated_vectors, out_buffer, n)) {
            return;
        }
        if (fht_rotator) {
            GetExecutor().ParallelFor(n, [&](size_t begin, size_t end, size_t) {
                fht_rotator->Unrotate(
                    rotated_vectors + begin * num_dimensions,
                    out_buffer + begin * num_dimensions,
                    end - begin
                );
            });
            return;
        }
        // For orthonormal matrix: Q^{-1} = Q^T, and Rotate does v * Q^T, so Unrotate does v * Q
        const char trans_a = 'N';
        const char trans_b = 'N';
        int m = static_cast<int>(num_dimensions);
        int k = static_cast<int>(num_dimensions);
        float alpha = 1.0f;
        float beta = 0.0f;
        int lda = static_cast<int>(num_dimensions);
        int ldb = static_cast<int>(num_dimensions);
        int ldc = static_cast<int>(num_dimensions);
        const size_t n_blocks =
            (static_cast<size_t>(n) + ROTATION_BLOCK_SIZE - 1) / ROTATION_BLOCK_SIZE;
        GetExecutor().ParallelFor(n_blocks, [&](size_t block_begin, size_t block_end, size_t) {
            for (size_t block = block_begin; block < block_end; ++block) {
                const size_t row = block * ROTATION_BLOCK_SIZE;
                int n_rows =
                    static_cast<int>(std::min(ROTATION_BLOCK_SIZE, static_cast<size_t>(n) - row));
                Sgemm(
                    trans_a,
                    trans_b,
                    m,
                    n_rows,
                    k,
                    alpha,
                    matrix.get(),
                    lda,
                    rotated_vectors + row * num_dimensions,
                    ldb,
                    beta,
                    out_buffer + row * num_dimensions,
                    ldc
                );
            }
        });
    }

  private:
    float epsilon0 = 1.5f;                        // Pruning aggressiveness parameter
    AllocatedBuffer<float> matrix;                // Rotation matrix, row-major (matrix path)
    std::unique_ptr<FhtBlockRotator> fht_rotator; // FHT path

    /**
     * @brief Computes the pruning ratio for a given number of visited dimensions.
     *
     * Based on the ADSampling paper, the ratio accounts for the expected contribution
     * of remaining dimensions to the total distance.
     *
     * @param visited_dimensions Number of dimensions visited so far
     * @return Ratio to multiply with best distance to get pruning threshold
     */
    float GetRatio(const size_t visited_dimensions) {
        return ComputeADSamplingRatio(visited_dimensions, num_dimensions, epsilon0);
    }

    /**
     * @brief Warns when the pruner was built without a rotation (data_already_rotated), and
     * copies the vectors unchanged.
     *
     * @return Whether there is no rotation (the Rotate/Unrotate call is then done)
     */
    bool WarnIfNoRotation(const float* vectors, float* out_buffer, const uint32_t n) const {
        if (matrix || fht_rotator) {
            return false;
        }
        std::cout << "WARNING: the ADSampling pruner was built for already rotated data and has no "
                     "rotation, the vectors are copied unchanged"
                  << std::endl;
        if (vectors != out_buffer) {
            std::memcpy(
                out_buffer, vectors, static_cast<size_t>(n) * num_dimensions * sizeof(float)
            );
        }
        return true;
    }
};

} // namespace skmeans
