cmake_minimum_required(VERSION 3.18)
project(kernelforge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(KERNELFORGE_NATIVE_ARCH "Enable -march=native on GCC/Clang for host SIMD tuning" ON)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)

pybind11_add_module(_core cpp/src/bindings.cpp)

target_include_directories(_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)

if(MSVC)
    target_compile_options(_core PRIVATE /O2 /arch:AVX2)
    set(KF_CXX_FLAGS "/O2 /arch:AVX2")
else()
    target_compile_options(_core PRIVATE -O3 -fno-math-errno -fno-trapping-math)
    set(KF_CXX_FLAGS "-O3 -fno-math-errno -fno-trapping-math")
    if(KERNELFORGE_NATIVE_ARCH)
        target_compile_options(_core PRIVATE -march=native)
        string(APPEND KF_CXX_FLAGS " -march=native")
    endif()
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(_core PRIVATE KERNELFORGE_HAS_OPENMP=1)
    string(APPEND KF_CXX_FLAGS " -fopenmp")
else()
    message(WARNING "OpenMP not found; building kernelforge without multi-threading.")
    target_compile_definitions(_core PRIVATE KERNELFORGE_HAS_OPENMP=0)
endif()

target_compile_definitions(_core PRIVATE
    KERNELFORGE_COMPILER="${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}"
    KERNELFORGE_CXX_FLAGS="${KF_CXX_FLAGS}"
    KERNELFORGE_BUILD_TYPE="${CMAKE_BUILD_TYPE}"
)

install(TARGETS _core DESTINATION kernelforge)
