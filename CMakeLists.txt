cmake_minimum_required(VERSION 3.16)
project(qwengine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Threads REQUIRED)

# Shared compile flags: targeted associative math keeps std::isinf/std::isnan intact
set(QWENGINE_FLAGS
    -O3
    -fassociative-math
    -fno-signed-zeros
    -fno-trapping-math
    -Wall
    -Wextra
)

function(add_qwengine_target target src)
    add_executable(${target} ${src})
    target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine)
    target_link_libraries(${target} PRIVATE Threads::Threads)
    target_compile_options(${target} PRIVATE ${QWENGINE_FLAGS})
endfunction()

add_qwengine_target(qwengine engine/run.cpp)
add_qwengine_target(exp      engine/exp.cpp)
add_qwengine_target(test_cpu tests/test_ops_cpu.cpp)
# Keep assert() active in test_cpu even in Release mode
target_compile_options(test_cpu PRIVATE -UNDEBUG)
