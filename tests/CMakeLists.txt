# Test suite for SuperKMeans

# Wasm: the tests catch exceptions, read tests/test_data.bin from the host and need more memory
if(EMSCRIPTEN)
    add_compile_options(-fexceptions)
    add_link_options(-fexceptions -sALLOW_MEMORY_GROWTH=1 -sNODERAWFS=1)
endif()

# Fetch GoogleTest
include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

set(TEST_COMMON_LIBS
    superkmeans
    gtest
    gtest_main
)

add_executable(test_rotation.out test_rotation.cpp)
target_link_libraries(test_rotation.out PRIVATE ${TEST_COMMON_LIBS})

add_executable(test_fht_block_rotator.out test_fht_block_rotator.cpp)
target_link_libraries(test_fht_block_rotator.out PRIVATE ${TEST_COMMON_LIBS})

add_executable(test_assign.out test_assign.cpp)
target_link_libraries(test_assign.out PRIVATE ${TEST_COMMON_LIBS})

add_executable(test_superkmeans.out test_superkmeans.cpp)
target_link_libraries(test_superkmeans.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_superkmeans.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(test_superkmeans.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(test_wcss.out test_wcss.cpp)
target_link_libraries(test_wcss.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_wcss.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(test_wcss.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(generate_wcss_ground_truth.out generate_wcss_ground_truth.cpp)
target_link_libraries(generate_wcss_ground_truth.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(generate_wcss_ground_truth.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(generate_wcss_ground_truth.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(generate_recall_ground_truth.out generate_recall_ground_truth.cpp)
target_link_libraries(generate_recall_ground_truth.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(generate_recall_ground_truth.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(generate_recall_ground_truth.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(test_distance_computers.out test_distance_computers.cpp)
target_link_libraries(test_distance_computers.out PRIVATE ${TEST_COMMON_LIBS})

add_executable(test_pdx_layout.out test_pdx_layout.cpp)
target_link_libraries(test_pdx_layout.out PRIVATE ${TEST_COMMON_LIBS})

add_executable(test_hierarchical_superkmeans.out test_hierarchical_superkmeans.cpp)
target_link_libraries(test_hierarchical_superkmeans.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_hierarchical_superkmeans.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(test_hierarchical_superkmeans.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(test_quantized_sq8.out test_quantized_sq8.cpp)
target_link_libraries(test_quantized_sq8.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_quantized_sq8.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(test_quantized_sq8.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(test_quantized_lvq4.out test_quantized_lvq4.cpp)
target_link_libraries(test_quantized_lvq4.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_quantized_lvq4.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(test_quantized_lvq4.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(test_quantized_rabitq.out test_quantized_rabitq.cpp)
target_link_libraries(test_quantized_rabitq.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_quantized_rabitq.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(test_quantized_rabitq.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(test_quantized.out test_quantized.cpp)
target_link_libraries(test_quantized.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_quantized.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(test_quantized.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(test_executor.out test_executor.cpp)
target_link_libraries(test_executor.out PRIVATE ${TEST_COMMON_LIBS})

add_executable(test_two_means.out test_two_means.cpp)
target_link_libraries(test_two_means.out PRIVATE ${TEST_COMMON_LIBS})

add_executable(test_superemeans.out test_superemeans.cpp)
target_link_libraries(test_superemeans.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_superemeans.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(test_superemeans.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_executable(test_hierarchical_superemeans.out test_hierarchical_superemeans.cpp)
target_link_libraries(test_hierarchical_superemeans.out PRIVATE ${TEST_COMMON_LIBS})
target_include_directories(test_hierarchical_superemeans.out PRIVATE ${CMAKE_SOURCE_DIR}/benchmarks)
target_compile_definitions(
    test_hierarchical_superemeans.out PRIVATE CMAKE_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)
include(GoogleTest)
gtest_discover_tests(test_rotation.out)
gtest_discover_tests(test_fht_block_rotator.out)
gtest_discover_tests(test_assign.out)
gtest_discover_tests(test_superkmeans.out)
gtest_discover_tests(test_wcss.out)
gtest_discover_tests(test_distance_computers.out)
gtest_discover_tests(test_pdx_layout.out)
gtest_discover_tests(test_hierarchical_superkmeans.out)
gtest_discover_tests(test_quantized_sq8.out)
gtest_discover_tests(test_quantized_lvq4.out)
gtest_discover_tests(test_quantized_rabitq.out)
gtest_discover_tests(test_quantized.out)
gtest_discover_tests(test_executor.out)
gtest_discover_tests(test_two_means.out)
gtest_discover_tests(test_superemeans.out)
gtest_discover_tests(test_hierarchical_superemeans.out)

add_custom_target(tests
    DEPENDS
        test_rotation.out
        test_fht_block_rotator.out
        test_assign.out
        test_superkmeans.out
        test_wcss.out
        test_distance_computers.out
        test_pdx_layout.out
        test_hierarchical_superkmeans.out
        test_quantized_sq8.out
        test_quantized_lvq4.out
        test_quantized_rabitq.out
        test_quantized.out
        test_executor.out
        test_two_means.out
        test_superemeans.out
        test_hierarchical_superemeans.out
)
