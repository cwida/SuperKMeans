#include "superkmeans/hierarchical_superkmeans.h"
#include "superkmeans/pdx/adsampling.h"
#include "superkmeans/pdx/utils.h"
#include "superkmeans/superemeans.h"
#include "superkmeans/superkmeans.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using skmeans::Quantization;

constexpr uint32_t ITERS = 10;
constexpr uint32_t ITERS_MESOCLUSTERING = 3;
constexpr uint32_t ITERS_FINECLUSTERING = 5;
constexpr uint32_t ITERS_REFINEMENT = 0;
constexpr uint32_t EMEANS_EPOCHS = 2;
constexpr uint32_t BLOBS_SEED = 42;
constexpr size_t ROTATION_N = 100000;
constexpr size_t ROTATION_TILE_ROWS = 1024;
constexpr uint32_t ROTATION_SEED = 42;

constexpr const char* END_TO_END = "end-to-end";
constexpr const char* PRIMITIVES = "primitives";

struct Dataset {
    const char* name;
    size_t n;
    size_t d;
    size_t n_centers;
};

constexpr Dataset DATASETS[] = {
    {"mxbai_100k", 100000, 1024, 0},
    {"blobs_d128", 200000, 128, 1000},
    {"blobs_d768", 50000, 768, 1000},
    {"blobs_d1536", 50000, 1536, 1000},
};

struct Data {
    std::vector<float> values;
    size_t n = 0;
    size_t d = 0;
};

struct Result {
    double seconds = 0.0;
    double check = 0.0;
};

using Clock = std::chrono::steady_clock;

double SecondsSince(const Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string DatasetPath(const std::string& data_dir, const Dataset& dataset) {
    return data_dir + "/" + dataset.name + ".bin";
}

const Dataset& FindDataset(const std::string& name) {
    for (const Dataset& dataset : DATASETS) {
        if (name == dataset.name) {
            return dataset;
        }
    }
    throw std::runtime_error("Unknown dataset " + name);
}

void GenerateDataset(const std::string& data_dir, const Dataset& dataset) {
    skmeans::SerialExecutor serial;
    const std::vector<float> values = skmeans::MakeBlobs(
        dataset.n, dataset.d, dataset.n_centers, true, 1.0f, 10.0f, BLOBS_SEED, &serial
    );
    std::ofstream file(DatasetPath(data_dir, dataset), std::ios::binary);
    file.write(
        reinterpret_cast<const char*>(values.data()),
        static_cast<std::streamsize>(values.size() * sizeof(float))
    );
    if (!file) {
        throw std::runtime_error("Failed to write " + DatasetPath(data_dir, dataset));
    }
}

Data LoadDataset(const std::string& data_dir, const Dataset& dataset) {
    const std::string path = DatasetPath(data_dir, dataset);
    const auto n_bytes = static_cast<std::streamsize>(dataset.n * dataset.d * sizeof(float));
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != n_bytes) {
        throw std::runtime_error(
            path + " is missing or is not " + std::to_string(dataset.n) + "x" +
            std::to_string(dataset.d) + " float32"
        );
    }
    Data data{std::vector<float>(dataset.n * dataset.d), dataset.n, dataset.d};
    file.seekg(0);
    file.read(reinterpret_cast<char*>(data.values.data()), n_bytes);
    if (!file) {
        throw std::runtime_error("Failed to read " + path);
    }
    return data;
}

double Wcss(const Data& data, const float* centroids, const std::vector<uint32_t>& assignments) {
    return skmeans::SuperKMeans<>::ComputeWCSS(
        data.values.data(), centroids, assignments.data(), data.n, data.d
    );
}

template <typename Config>
Config MakeConfig(const size_t n_threads, const bool pruning) {
    Config config;
    config.sampling_fraction = 1.0f;
    config.early_termination = false;
    config.pruning = pruning;
    config.n_threads = static_cast<uint32_t>(n_threads);
    return config;
}

// ── Benchmarks ──

template <typename Engine, typename Config>
Result Train(const Data& data, const size_t k, const Config& config) {
    Engine kmeans(k, data.d, config);
    const auto start = Clock::now();
    const std::vector<float> centroids = kmeans.Train(data.values.data(), data.n);
    const double seconds = SecondsSince(start);
    const std::vector<uint32_t> assignments =
        kmeans.AssignTrainingPoints(data.values.data(), centroids.data(), data.n, k);
    return {seconds, Wcss(data, centroids.data(), assignments)};
}

template <Quantization q>
Result FlatTrain(const Data& data, const size_t k, const size_t n_threads, const bool pruning) {
    auto config = MakeConfig<skmeans::SuperKMeansConfig>(n_threads, pruning);
    config.iters = ITERS;
    return Train<skmeans::SuperKMeans<q>>(data, k, config);
}

template <Quantization q>
Result HierarchicalTrain(const Data& data, const size_t k, const size_t n_threads) {
    auto config = MakeConfig<skmeans::HierarchicalSuperKMeansConfig>(n_threads, true);
    config.iters_mesoclustering = ITERS_MESOCLUSTERING;
    config.iters_fineclustering = ITERS_FINECLUSTERING;
    config.iters_refinement = ITERS_REFINEMENT;
    return Train<skmeans::HierarchicalSuperKMeans<q>>(data, k, config);
}

Result EMeansTrain(const Data& data, const size_t k, const size_t n_threads) {
    auto config = MakeConfig<skmeans::SuperEMeansConfig>(n_threads, true);
    config.iters = EMEANS_EPOCHS;
    return Train<skmeans::SuperEMeans<>>(data, k, config);
}

Result AssignTrainingPoints(const Data& data, const size_t k, const size_t n_threads) {
    auto config = MakeConfig<skmeans::SuperKMeansConfig>(n_threads, true);
    config.iters = ITERS;
    skmeans::SuperKMeans<> kmeans(k, data.d, config);
    const std::vector<float> centroids = kmeans.Train(data.values.data(), data.n);
    const auto start = Clock::now();
    const std::vector<uint32_t> assignments =
        kmeans.AssignTrainingPoints(data.values.data(), centroids.data(), data.n, k);
    const double seconds = SecondsSince(start);
    return {seconds, Wcss(data, centroids.data(), assignments)};
}

Result AssignExact(const Data& data, const size_t k, const size_t n_threads) {
    std::vector<float> centroids(k * data.d);
    const size_t stride = data.n / k;
    for (size_t i = 0; i < k; ++i) {
        std::memcpy(
            &centroids[i * data.d], &data.values[i * stride * data.d], data.d * sizeof(float)
        );
    }
    skmeans::SuperKMeans<> kmeans(
        k, data.d, MakeConfig<skmeans::SuperKMeansConfig>(n_threads, true)
    );
    const auto start = Clock::now();
    const std::vector<uint32_t> assignments =
        kmeans.Assign(data.values.data(), centroids.data(), data.n, k);
    const double seconds = SecondsSince(start);
    return {seconds, Wcss(data, centroids.data(), assignments)};
}

Result Rotation(const size_t d, const size_t n_repeats, const size_t n_threads) {
    const std::vector<float> tile = skmeans::GenerateRandomVectors(ROTATION_TILE_ROWS, d);
    std::vector<float> vectors(ROTATION_N * d);
    for (size_t row = 0; row < ROTATION_N; row += ROTATION_TILE_ROWS) {
        const size_t n_rows = std::min(ROTATION_TILE_ROWS, ROTATION_N - row);
        std::copy_n(tile.data(), n_rows * d, vectors.data() + row * d);
    }
    std::vector<float> rotated(ROTATION_N * d);
    const auto executor = skmeans::MakeDefaultExecutor(n_threads);
    skmeans::ADSamplingPruner pruner(
        static_cast<uint32_t>(d), skmeans::PRUNER_INITIAL_THRESHOLD, ROTATION_SEED
    );
    pruner.SetExecutor(executor.get());
    const auto start = Clock::now();
    for (size_t i = 0; i < n_repeats; ++i) {
        pruner.Rotate(vectors.data(), rotated.data(), static_cast<uint32_t>(ROTATION_N));
    }
    const double seconds = SecondsSince(start);
    double norm_sq = 0.0;
    for (const float value : rotated) {
        norm_sq += static_cast<double>(value) * value;
    }
    return {seconds, norm_sq};
}

struct Benchmark {
    const char* name;
    const char* group;
    const char* dataset;
    Result (*run)(const Data& data, size_t n_threads);
};

constexpr Benchmark BENCHMARKS[] = {
    {"mxbai_100k/flat_f32",
     END_TO_END,
     "mxbai_100k",
     [](const Data& data, size_t n_threads) {
         return FlatTrain<Quantization::f32>(data, 1000, n_threads, true);
     }},
    {"mxbai_100k/flat_sq8",
     END_TO_END,
     "mxbai_100k",
     [](const Data& data, size_t n_threads) {
         return FlatTrain<Quantization::sq8>(data, 1000, n_threads, true);
     }},
    {"mxbai_100k/flat_lvq4",
     END_TO_END,
     "mxbai_100k",
     [](const Data& data, size_t n_threads) {
         return FlatTrain<Quantization::lvq4>(data, 1000, n_threads, true);
     }},
    {"mxbai_100k/flat_rabitq",
     END_TO_END,
     "mxbai_100k",
     [](const Data& data, size_t n_threads) {
         return FlatTrain<Quantization::rabitq>(data, 1000, n_threads, true);
     }},
    {"mxbai_100k/hierarchical_f32",
     END_TO_END,
     "mxbai_100k",
     [](const Data& data, size_t n_threads) {
         return HierarchicalTrain<Quantization::f32>(data, 1000, n_threads);
     }},
    {"mxbai_100k/hierarchical_sq8",
     END_TO_END,
     "mxbai_100k",
     [](const Data& data, size_t n_threads) {
         return HierarchicalTrain<Quantization::sq8>(data, 1000, n_threads);
     }},
    {"mxbai_100k/emeans_f32",
     END_TO_END,
     "mxbai_100k",
     [](const Data& data, size_t n_threads) { return EMeansTrain(data, 1000, n_threads); }},
    {"mxbai_100k/assign_training_points_f32",
     END_TO_END,
     "mxbai_100k",
     [](const Data& data, size_t n_threads) { return AssignTrainingPoints(data, 1000, n_threads); }
    },
    {"blobs_d128/flat_f32",
     END_TO_END,
     "blobs_d128",
     [](const Data& data, size_t n_threads) {
         return FlatTrain<Quantization::f32>(data, 1000, n_threads, true);
     }},
    {"blobs_d1536/flat_f32",
     END_TO_END,
     "blobs_d1536",
     [](const Data& data, size_t n_threads) {
         return FlatTrain<Quantization::f32>(data, 1000, n_threads, true);
     }},
    {"blobs_d768/flat_f32_no_pruning",
     END_TO_END,
     "blobs_d768",
     [](const Data& data, size_t n_threads) {
         return FlatTrain<Quantization::f32>(data, 500, n_threads, false);
     }},
    {"blobs_d768/assign_exact",
     END_TO_END,
     "blobs_d768",
     [](const Data& data, size_t n_threads) { return AssignExact(data, 2000, n_threads); }},
    {"rotation/d64",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(64, 128, n_threads); }},
    {"rotation/d96",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(96, 64, n_threads); }},
    {"rotation/d128",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(128, 32, n_threads); }},
    {"rotation/d256",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(256, 8, n_threads); }},
    {"rotation/d512",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(512, 2, n_threads); }},
    {"rotation/d600",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(600, 2, n_threads); }},
    {"rotation/d768",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(768, 1, n_threads); }},
    {"rotation/d1024",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(1024, 1, n_threads); }},
    {"rotation/d1536",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(1536, 1, n_threads); }},
    {"rotation/d2048",
     PRIMITIVES,
     nullptr,
     [](const Data&, size_t n_threads) { return Rotation(2048, 1, n_threads); }},
};

const Benchmark* FindBenchmark(const std::string& name) {
    for (const Benchmark& benchmark : BENCHMARKS) {
        if (name == benchmark.name) {
            return &benchmark;
        }
    }
    return nullptr;
}

void PrintUsage(const char* program_name) {
    std::cerr << "Usage:\n"
              << "  " << program_name << " list\n"
              << "  " << program_name << " generate <data_dir>\n"
              << "  " << program_name << " run <benchmark> <data_dir> [n_threads=0 (all)]\n";
}

} // namespace

int main(int argc, char* argv[]) {
    const std::string command = argc > 1 ? argv[1] : "";
    try {
        if (command == "list" && argc == 2) {
            for (const Benchmark& benchmark : BENCHMARKS) {
                std::cout << benchmark.name << " " << benchmark.group << "\n";
            }
            return 0;
        }
        if (command == "generate" && argc == 3) {
            std::filesystem::create_directories(argv[2]);
            for (const Dataset& dataset : DATASETS) {
                if (dataset.n_centers > 0) {
                    GenerateDataset(argv[2], dataset);
                }
            }
            return 0;
        }
        if (command == "run" && (argc == 4 || argc == 5)) {
            const Benchmark* benchmark = FindBenchmark(argv[2]);
            if (benchmark == nullptr) {
                std::cerr << "Unknown benchmark " << argv[2] << "\n";
                return 2;
            }
            const size_t n_threads = argc == 5 ? std::strtoull(argv[4], nullptr, 10) : 0;
            const Data data = benchmark->dataset != nullptr
                                  ? LoadDataset(argv[3], FindDataset(benchmark->dataset))
                                  : Data{};
            const Result result = benchmark->run(data, n_threads);
            std::printf(
                "{\"name\":\"%s\",\"seconds\":%.6f,\"check\":%.10g}\n",
                benchmark->name,
                result.seconds,
                result.check
            );
            return 0;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    PrintUsage(argv[0]);
    return 2;
}
