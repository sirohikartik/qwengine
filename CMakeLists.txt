cmake_minimum_required(VERSION 3.16)
project(qwengine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Threads REQUIRED)

# Default to Release (-O3) if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(test_cpu tests/test_ops_cpu.cpp)
target_include_directories(test_cpu PRIVATE engine)
target_link_libraries(test_cpu PRIVATE Threads::Threads)

# Note: using targeted flags instead of -ffast-math so std::isinf/std::isnan stay intact
target_compile_options(test_cpu PRIVATE
    -O3
    -fassociative-math
    -fno-signed-zeros
    -fno-trapping-math
    -Wall
    -Wextra
)
