
cmake_minimum_required(VERSION 3.22)

project(FireEngineFBXImporter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(FIREENGINE_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")

set(UFBX_DIR "${FIREENGINE_ROOT}/external/ufbx")
set(MESHOPTIMIZER_DIR "${FIREENGINE_ROOT}/external/meshoptimizer")

set(MESHOPT_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MESHOPT_BUILD_GLTFPACK OFF CACHE BOOL "" FORCE)
set(MESHOPT_INSTALL OFF CACHE BOOL "" FORCE)

foreach(required_file
    "${UFBX_DIR}/ufbx.h"
    "${UFBX_DIR}/ufbx.c"
    "${MESHOPTIMIZER_DIR}/CMakeLists.txt"
    "${MESHOPTIMIZER_DIR}/src/meshoptimizer.h"
    "${CMAKE_CURRENT_LIST_DIR}/gmesh.h"
)
    if(NOT EXISTS "${required_file}")
        message(FATAL_ERROR "Required dependency not found: ${required_file}")
    endif()
endforeach()

add_subdirectory(
    "${MESHOPTIMIZER_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}/meshoptimizer"
    EXCLUDE_FROM_ALL
)

set_source_files_properties(
    "${UFBX_DIR}/ufbx.c"
    PROPERTIES LANGUAGE CXX
)

add_executable(fbx_import
    fbx_import.cpp
    "${UFBX_DIR}/ufbx.c"
)

target_include_directories(fbx_import PRIVATE
    "${UFBX_DIR}"
    "${MESHOPTIMIZER_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}"
)

target_link_libraries(fbx_import PRIVATE meshoptimizer)
