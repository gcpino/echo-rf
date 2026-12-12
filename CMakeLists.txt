cmake_minimum_required(VERSION 3.20)
project(echo_rf VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ECHO_RF_USE_FFTW "Use system FFTW3F if available (otherwise built-in radix-2 FFT)" ON)
option(ECHO_RF_ENABLE_NATIVE "Enable -march=native (AVX2/FMA) on Release builds" ON)
option(ECHO_RF_USE_OPENMP "Enable OpenMP parallelization for SAR Backprojection if available" ON)

find_package(Threads REQUIRED)
find_package(PkgConfig QUIET)
if(ECHO_RF_USE_OPENMP)
    find_package(OpenMP QUIET)
endif()
if(ECHO_RF_USE_FFTW AND PkgConfig_FOUND)
    pkg_check_modules(FFTW3F QUIET fftw3f)
endif()

add_library(echo_rf STATIC
    src/geometry.cpp
    src/bvh.cpp
    src/rf_physics.cpp
    src/dsp.cpp
    src/fmcw.cpp
    src/tracker.cpp
    src/sar.cpp
    src/image.cpp
)

target_include_directories(echo_rf PUBLIC include)
target_link_libraries(echo_rf PUBLIC Threads::Threads)
if(OpenMP_CXX_FOUND)
    message(STATUS "echo-rf: OpenMP enabled for SAR Backprojection")
    target_compile_definitions(echo_rf PRIVATE ECHO_RF_HAS_OPENMP=1)
    target_link_libraries(echo_rf PUBLIC OpenMP::OpenMP_CXX)
endif()

if(FFTW3F_FOUND)
    message(STATUS "echo-rf: using system FFTW3F (${FFTW3F_VERSION})")
    target_compile_definitions(echo_rf PRIVATE ECHO_RF_HAS_FFTW3F=1)
    target_include_directories(echo_rf PRIVATE ${FFTW3F_INCLUDE_DIRS})
    target_link_libraries(echo_rf PUBLIC ${FFTW3F_LIBRARIES})
else()
    message(STATUS "echo-rf: using built-in C++20 radix-2 FFT backend")
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(echo_rf PRIVATE
        -Wall -Wextra -Werror -Wpedantic -Wshadow
        $<$<AND:$<CONFIG:Release>,$<BOOL:${ECHO_RF_ENABLE_NATIVE}>>:-march=native>
    )
endif()

# Analytical physics & BVH verification suite
enable_testing()
add_executable(test_physics tests/test_physics.cpp)
target_link_libraries(test_physics PRIVATE echo_rf)
add_test(NAME physics_validation COMMAND test_physics)

# MRays/s + FMCW + SAR benchmark
add_executable(bench_echo_rf bench/bench_echo_rf.cpp)
target_link_libraries(bench_echo_rf PRIVATE echo_rf)

# Demos generating Range-Doppler and SAR heatmaps
add_executable(fmcw_demo examples/fmcw_demo.cpp)
target_link_libraries(fmcw_demo PRIVATE echo_rf)

add_executable(sar_demo examples/sar_demo.cpp)
target_link_libraries(sar_demo PRIVATE echo_rf)

add_executable(sar3d_demo examples/sar3d_demo.cpp)
target_link_libraries(sar3d_demo PRIVATE echo_rf)

add_executable(airfield_sar_demo examples/airfield_sar_demo.cpp)
target_link_libraries(airfield_sar_demo PRIVATE echo_rf)

add_executable(polsar_microdoppler_demo examples/polsar_microdoppler_demo.cpp)
target_link_libraries(polsar_microdoppler_demo PRIVATE echo_rf)

add_executable(obj_sar_demo examples/obj_sar_demo.cpp)
target_link_libraries(obj_sar_demo PRIVATE echo_rf)

add_executable(tracking_demo examples/tracking_demo.cpp)
target_link_libraries(tracking_demo PRIVATE echo_rf)
