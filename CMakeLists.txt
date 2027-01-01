cmake_minimum_required(VERSION 3.21)
project(stepanov LANGUAGES CXX)

add_library(stepanov INTERFACE)
add_library(stepanov::stepanov ALIAS stepanov)
target_compile_features(stepanov INTERFACE cxx_std_20)
target_include_directories(stepanov INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)

install(DIRECTORY include/stepanov DESTINATION include)
install(TARGETS stepanov EXPORT stepanov)
install(EXPORT stepanov NAMESPACE stepanov::
    FILE stepanovConfig.cmake DESTINATION lib/cmake/stepanov)

# A small separate library: metafunctor.com/post/2025-11-30-cbt
add_library(mutatio INTERFACE)
target_include_directories(mutatio INTERFACE lib/mutatio/include)

# On when this is the main project, off when another project uses it.
option(STEPANOV_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
if(NOT STEPANOV_TESTS)
    return()
endif()

enable_testing()
include(FetchContent)
FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.14.0)
set(BUILD_GMOCK OFF)
set(INSTALL_GTEST OFF)
FetchContent_MakeAvailable(googletest)

# The tests and example programs live beside the post they belong to.
file(GLOB_RECURSE tests CONFIGURE_DEPENDS post/*.cpp lib/*.cpp)
foreach(test ${tests})
    cmake_path(GET test STEM name)
    add_executable(${name} ${test})
    target_link_libraries(${name} PRIVATE stepanov mutatio GTest::gtest_main)
    add_test(NAME ${name} COMMAND ${name})
endforeach()

# The complete programs printed in the README and the posts must work too.
add_test(NAME programs_in_posts
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_programs.py ${CMAKE_CXX_COMPILER})
