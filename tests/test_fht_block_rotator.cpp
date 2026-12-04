#include <algorithm>
#include <cmath>
#include <cstring>
#include <gtest/gtest.h>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "superkmeans/pdx/fht_block_rotator.h"
#include "superkmeans/pdx/utils.h"

namespace {

// FhtBlockRotator written from its specification, independently of the class: the same float
// operations in the same order, so the class must match it bit for bit.
std::vector<float> ReferenceRotation(const float* x, uint32_t d, uint32_t seed) {
    // Byte k is the top byte of the k-th mt19937 output; bit i % 8 of byte (r * d + i) / 8 set
    // negates coordinate i in round r.
    std::mt19937 gen(seed);
    std::vector<uint8_t> bytes(3 * static_cast<size_t>(d) / 8);
    for (auto& byte : bytes) {
        byte = static_cast<uint8_t>(gen() >> 24u);
    }
    std::vector<float> signs(3 * static_cast<size_t>(d));
    for (size_t k = 0; k < signs.size(); ++k) {
        signs[k] = ((static_cast<uint32_t>(bytes[k / 8]) >> (k % 8)) & 1u) != 0 ? -1.0f : 1.0f;
    }
    uint64_t stride = (d * uint64_t{618034} / 1000000) | 1u;
    while (std::gcd(stride, uint64_t{d}) != 1) {
        stride += 2;
    }
    std::vector<float> y(x, x + d), z(d);
    for (size_t round = 0; round < 3; ++round) {
        for (uint32_t i = 0; i < d; ++i) {
            y[i] *= signs[round * d + i];
        }
        size_t offset = 0;
        for (uint32_t bit = 31; bit >= 1; --bit) {
            const size_t length = size_t{1} << bit;
            if ((d & length) == 0) {
                continue;
            }
            for (size_t half = 1; half < length; half *= 2) {
                for (size_t start = 0; start < length; start += 2 * half) {
                    for (size_t j = 0; j < half; ++j) {
                        const float a = y[offset + start + j];
                        const float c = y[offset + start + j + half];
                        y[offset + start + j] = a + c;
                        y[offset + start + j + half] = a - c;
                    }
                }
            }
            const float scale = 1.0f / std::sqrt(static_cast<float>(length));
            for (size_t j = 0; j < length; ++j) {
                y[offset + j] *= scale;
            }
            offset += length;
        }
        if (round < 2) {
            for (uint32_t i = 0; i < d; ++i) {
                z[i] = y[(i * stride) % d];
            }
            y.swap(z);
        }
    }
    return y;
}

// Rotates the d × d identity: row i is the image of the i-th basis vector.
std::vector<float> RotateIdentity(const skmeans::FhtBlockRotator& rotator, size_t d) {
    std::vector<float> rows(d * d, 0.0f);
    for (size_t i = 0; i < d; ++i) {
        rows[i * d + i] = 1.0f;
    }
    rotator.Rotate(rows.data(), rows.data(), d);
    return rows;
}

double MaxAbsDifference(const std::vector<float>& a, const std::vector<float>& b) {
    double max_diff = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(static_cast<double>(a[i]) - b[i]));
    }
    return max_diff;
}

// Single blocks (powers of two), several blocks down to 32 (416 = 256 + 128 + 32, 480, 992 with
// five blocks, 1056 = 1024 + 32) and common embedding sizes.
class FhtBlockRotatorDimTest : public ::testing::TestWithParam<uint32_t> {};

// The class matches the reference bit for bit.
TEST_P(FhtBlockRotatorDimTest, MatchesReferenceBitwise) {
    const uint32_t d = GetParam();
    const size_t n = 3;
    const auto x = skmeans::GenerateRandomVectors(n, d, -1.0f, 1.0f, 7);
    for (uint32_t seed : {1u, 42u}) {
        SCOPED_TRACE("Testing seed=" + std::to_string(seed));
        const skmeans::FhtBlockRotator rotator(d, seed);
        std::vector<float> rotated(n * d);
        rotator.Rotate(x.data(), rotated.data(), n);
        for (size_t i = 0; i < n; ++i) {
            const auto expected = ReferenceRotation(&x[i * d], d, seed);
            EXPECT_EQ(std::memcmp(expected.data(), &rotated[i * d], d * sizeof(float)), 0);
        }
    }
}

// The rotated identity has orthonormal rows.
TEST_P(FhtBlockRotatorDimTest, IsOrthonormal) {
    const uint32_t d = GetParam();
    if (d > 1056) {
        GTEST_SKIP() << "covered at smaller sizes";
    }
    const auto rows = RotateIdentity(skmeans::FhtBlockRotator(d), d);
    double max_error = 0.0;
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = i; j < d; ++j) {
            double dot = 0.0;
            for (size_t k = 0; k < d; ++k) {
                dot += static_cast<double>(rows[i * d + k]) * rows[j * d + k];
            }
            max_error = std::max(max_error, std::abs(dot - (i == j ? 1.0 : 0.0)));
        }
    }
    EXPECT_LT(max_error, 1e-5);
}

// Unrotate inverts Rotate; in-place and out-of-place calls agree.
TEST_P(FhtBlockRotatorDimTest, RotateUnrotateInverse_InAndOutOfPlace) {
    const uint32_t d = GetParam();
    const size_t n = 33;
    const skmeans::FhtBlockRotator rotator(d);
    const auto original = skmeans::GenerateRandomVectors(n, d, -1.0f, 1.0f, 7);

    std::vector<float> rotated(n * d);
    rotator.Rotate(original.data(), rotated.data(), n);
    auto rotated_in_place = original;
    rotator.Rotate(rotated_in_place.data(), rotated_in_place.data(), n);
    EXPECT_EQ(rotated, rotated_in_place);
    EXPECT_GT(MaxAbsDifference(original, rotated), 0.1);

    std::vector<float> recovered(n * d);
    rotator.Unrotate(rotated.data(), recovered.data(), n);
    rotator.Unrotate(rotated_in_place.data(), rotated_in_place.data(), n);
    EXPECT_EQ(recovered, rotated_in_place);
    EXPECT_LT(MaxAbsDifference(original, recovered), 1e-5);
}

TEST_P(FhtBlockRotatorDimTest, RebuiltFromPackedSignsMatchesBitwise) {
    const uint32_t d = GetParam();
    const size_t n = 5;
    const skmeans::FhtBlockRotator rotator(d, 11);
    ASSERT_EQ(rotator.GetPackedSigns().size(), skmeans::FhtBlockRotator::PackedSignsSize(d));
    const skmeans::FhtBlockRotator rebuilt(d, rotator.GetPackedSigns());
    const auto x = skmeans::GenerateRandomVectors(n, d, -1.0f, 1.0f, 7);

    std::vector<float> expected(n * d);
    std::vector<float> actual(n * d);
    rotator.Rotate(x.data(), expected.data(), n);
    rebuilt.Rotate(x.data(), actual.data(), n);
    EXPECT_EQ(std::memcmp(expected.data(), actual.data(), n * d * sizeof(float)), 0);

    rotator.Unrotate(x.data(), expected.data(), n);
    rebuilt.Unrotate(x.data(), actual.data(), n);
    EXPECT_EQ(std::memcmp(expected.data(), actual.data(), n * d * sizeof(float)), 0);
}

INSTANTIATE_TEST_SUITE_P(
    Dimensions,
    FhtBlockRotatorDimTest,
    ::testing::Values(64u, 96u, 128u, 416u, 480u, 768u, 992u, 1024u, 1056u, 1536u),
    [](const ::testing::TestParamInfo<uint32_t>& info) { return "d" + std::to_string(info.param); }
);

// Output hashes frozen in RaBitQ-Library's tests from an independent NumPy implementation: the
// same rotation on every platform, and the same as RaBitQ-Library's for these seeds.
TEST(FhtBlockRotatorTest, MatchesRaBitQLibraryFrozenRotations) {
    const std::pair<uint32_t, uint64_t> goldens[] = {
        {64u, 0x488ec0290379df2bULL},
        {768u, 0x607b52d7846081a8ULL},
    };
    for (const auto& [d, expected] : goldens) {
        SCOPED_TRACE("Testing d=" + std::to_string(d));
        std::vector<float> input(d), output(d);
        for (uint32_t i = 0; i < d; ++i) {
            input[i] = static_cast<float>(static_cast<int>((i * 37) % 101) - 50) / 16.0f;
        }
        skmeans::FhtBlockRotator(d, 42).Rotate(input.data(), output.data(), 1);
        uint64_t hash = 14695981039346656037ULL;
        for (const float value : output) {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            for (size_t byte = 0; byte < sizeof(bits); ++byte) {
                hash ^= (bits >> (8 * byte)) & 0xFFu;
                hash *= 1099511628211ULL;
            }
        }
        EXPECT_EQ(hash, expected);
    }
}

// The same seed gives the same rotation, a different seed a different one.
TEST(FhtBlockRotatorTest, SeedDeterminesTheRotation) {
    const uint32_t d = 768;
    const auto vector = skmeans::GenerateRandomVectors(1, d, -1.0f, 1.0f, 7);
    std::vector<float> a(d);
    std::vector<float> b(d);
    std::vector<float> c(d);
    skmeans::FhtBlockRotator(d, 3).Rotate(vector.data(), a.data(), 1);
    skmeans::FhtBlockRotator(d, 3).Rotate(vector.data(), b.data(), 1);
    skmeans::FhtBlockRotator(d, 4).Rotate(vector.data(), c.data(), 1);
    EXPECT_EQ(a, b);
    EXPECT_GT(MaxAbsDifference(a, c), 0.1);
}

// Dimensions that are not multiples of 32 in [64, 65536] throw.
TEST(FhtBlockRotatorTest, UnsupportedDimensionsThrow) {
    for (const uint32_t d : {0u, 32u, 63u, 65u, 100u, 770u, 1000u, 65568u}) {
        SCOPED_TRACE("Testing d=" + std::to_string(d));
        EXPECT_THROW(skmeans::FhtBlockRotator rotator(d), std::invalid_argument);
    }
}

TEST(FhtBlockRotatorTest, WrongPackedSignsThrow) {
    const uint32_t d = 768;
    const size_t size = skmeans::FhtBlockRotator::PackedSignsSize(d);
    for (const size_t wrong_size : {size - 1, size + 1}) {
        SCOPED_TRACE("Testing size=" + std::to_string(wrong_size));
        EXPECT_THROW(
            skmeans::FhtBlockRotator rotator(d, std::vector<uint8_t>(wrong_size)),
            std::invalid_argument
        );
    }
    EXPECT_THROW(
        skmeans::FhtBlockRotator rotator(100, std::vector<uint8_t>(size)), std::invalid_argument
    );
}

TEST(FhtBlockRotatorTest, InMemorySizeCountsItsArrays) {
    for (const uint32_t d : {768u, 1536u}) {
        SCOPED_TRACE("Testing d=" + std::to_string(d));
        const skmeans::FhtBlockRotator rotator(d);
        const size_t arrays = skmeans::FhtBlockRotator::PackedSignsSize(d) +
                              2 * sizeof(uint32_t) * d +
                              2 * skmeans::FHT_BLOCK_ROUNDS * d * sizeof(uint32_t);
        const size_t expected = sizeof(skmeans::FhtBlockRotator) + arrays;
        EXPECT_GE(rotator.GetInMemorySizeInBytes(), expected);
        EXPECT_LE(rotator.GetInMemorySizeInBytes(), expected + 1024);
    }
}

// With variances decaying as 1/(k+1) (as after PCA), every 64-dim output block gets close to its
// 64/d share of the expected energy, as for a dense random rotation; ADSampling's partial
// distances rely on it. Without the permutation between rounds, inputs stay in their own block.
TEST(FhtBlockRotatorTest, SpreadsDecayingVarianceEvenly) {
    const size_t block_d = 64;
    const uint32_t n_seeds = 8;
    for (const uint32_t d : {768u, 1024u, 1536u}) {
        SCOPED_TRACE("Testing d=" + std::to_string(d));
        double mean_max_deviation = 0.0;
        for (uint32_t seed = 0; seed < n_seeds; ++seed) {
            const auto rows = RotateIdentity(skmeans::FhtBlockRotator(d, seed), d);
            std::vector<double> block_energy(d / block_d, 0.0);
            double total_variance = 0.0;
            for (size_t k = 0; k < d; ++k) {
                const double variance = 1.0 / static_cast<double>(k + 1);
                total_variance += variance;
                for (size_t j = 0; j < d; ++j) {
                    const double entry = rows[k * d + j];
                    block_energy[j / block_d] += variance * entry * entry;
                }
            }
            const double ideal = total_variance * block_d / d;
            double max_deviation = 0.0;
            for (const double energy : block_energy) {
                max_deviation = std::max(max_deviation, std::abs(energy / ideal - 1.0));
            }
            mean_max_deviation += max_deviation / n_seeds;
        }
        EXPECT_LT(mean_max_deviation, 0.09);
    }
}

// No basis vector leaves a large spike: the largest d * R_ij^2 stays near a dense random
// rotation's, including in dimensions with 32-blocks.
TEST(FhtBlockRotatorTest, LeavesNoSpikes) {
    for (const uint32_t d : {416u, 480u, 768u, 992u}) {
        for (uint32_t seed : {1u, 2u}) {
            SCOPED_TRACE("Testing d=" + std::to_string(d) + " seed=" + std::to_string(seed));
            const auto rows = RotateIdentity(skmeans::FhtBlockRotator(d, seed), d);
            double max_entry = 0.0;
            for (const float value : rows) {
                max_entry = std::max(max_entry, static_cast<double>(value) * value * d);
            }
            EXPECT_LT(max_entry, 45.0);
        }
    }
}

} // namespace
