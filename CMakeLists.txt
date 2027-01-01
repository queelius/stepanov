cmake_minimum_required(VERSION 3.21)
project(stepanov LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(mutatio INTERFACE)
target_include_directories(mutatio INTERFACE lib/mutatio/include)

enable_testing()
include(FetchContent)
FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0)
set(BUILD_GMOCK OFF)
FetchContent_MakeAvailable(googletest)

# The tests and example programs live beside the post they belong to.
file(GLOB_RECURSE tests CONFIGURE_DEPENDS post/*.cpp lib/*.cpp)
foreach(test ${tests})
    cmake_path(GET test STEM name)
    cmake_path(GET test PARENT_PATH folder)
    add_executable(${name} ${test})
    target_link_libraries(${name} PRIVATE mutatio GTest::gtest_main)
    target_include_directories(${name} PRIVATE
        ${folder} post/2021-03-elementa-stepanov post/2021-09-dual-stepanov
        post/2023-01-autodiff-stepanov)
    add_test(NAME ${name} COMMAND ${name})
endforeach()
