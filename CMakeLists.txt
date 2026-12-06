cmake_minimum_required(VERSION 3.16)
include(CheckCXXCompilerFlag)
project(quantum_stormsynth VERSION 0 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(QSTORM_WARNINGS -Wall -Wextra -Wpedantic)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FLAC REQUIRED IMPORTED_TARGET flac)
find_package(GTest REQUIRED)
set(QSTORM_QUERY_RUNNER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/qr")
add_subdirectory(${QSTORM_QUERY_RUNNER_DIR} ${CMAKE_BINARY_DIR}/query_runner)
file(GLOB_RECURSE CORE_SOURCES CONFIGURE_DEPENDS
  src/atom/*.cpp
  src/io/*.cpp
  src/cli/*.cpp
  src/ui/*.cpp
  src/*.cpp
  )

list(FILTER CORE_SOURCES EXCLUDE REGEX "src/main\\.cpp$")
add_library(qstorm_core STATIC ${CORE_SOURCES})
target_include_directories(qstorm_core PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_options(qstorm_core PRIVATE ${QSTORM_WARNINGS})
target_link_libraries(qstorm_core PUBLIC
  PkgConfig::FLAC
  query_runner
)
target_compile_definitions(qstorm_core PUBLIC
  QSTORM_HAS_FLAC
  QSTORM_HAS_PQXX
)

add_executable(qstorm src/main.cpp)
target_link_libraries(qstorm PRIVATE qstorm_core)
target_compile_options(qstorm PRIVATE ${QSTORM_WARNINGS} -march=native)

enable_testing()
include(GoogleTest)
