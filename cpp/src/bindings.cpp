#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <sstream>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernelforge/matmul.hpp"

namespace py = pybind11;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;

namespace {

void validate_matmul_inputs(
    const py::buffer_info& a_info,
    const py::buffer_info& b_info,
    int64_t block_size = 1
) {
    if (a_info.ndim != 2 || b_info.ndim != 2) {
        std::ostringstream oss;
        oss << "matmul expects 2D float32 arrays, got ndim=" << a_info.ndim
            << " and ndim=" << b_info.ndim;
        throw py::value_error(oss.str());
    }
    if (a_info.shape[1] != b_info.shape[0]) {
        std::ostringstream oss;
        oss << "matmul inner dimensions must match: A is (" << a_info.shape[0] << ", "
            << a_info.shape[1] << "), B is (" << b_info.shape[0] << ", " << b_info.shape[1]
            << ")";
        throw py::value_error(oss.str());
    }
    if (block_size <= 0) {
        std::ostringstream oss;
        oss << "block_size must be positive, got " << block_size;
        throw py::value_error(oss.str());
    }
}

py::array_t<float> py_matmul_naive(const FloatArray& a, const FloatArray& b) {
    const auto a_info = a.request();
    const auto b_info = b.request();
    validate_matmul_inputs(a_info, b_info);

    const int64_t M = a_info.shape[0];
    const int64_t K = a_info.shape[1];
    const int64_t N = b_info.shape[1];

    py::array_t<float> out({M, N});
    const auto* a_ptr = static_cast<const float*>(a_info.ptr);
    const auto* b_ptr = static_cast<const float*>(b_info.ptr);
    auto* c_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::matmul_naive(a_ptr, b_ptr, c_ptr, M, K, N);
    }
    return out;
}

py::array_t<float> py_matmul_ikj(const FloatArray& a, const FloatArray& b) {
    const auto a_info = a.request();
    const auto b_info = b.request();
    validate_matmul_inputs(a_info, b_info);

    const int64_t M = a_info.shape[0];
    const int64_t K = a_info.shape[1];
    const int64_t N = b_info.shape[1];

    py::array_t<float> out({M, N});
    const auto* a_ptr = static_cast<const float*>(a_info.ptr);
    const auto* b_ptr = static_cast<const float*>(b_info.ptr);
    auto* c_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::matmul_ikj(a_ptr, b_ptr, c_ptr, M, K, N);
    }
    return out;
}

py::array_t<float> py_matmul_tiled(const FloatArray& a, const FloatArray& b, int64_t block_size) {
    const auto a_info = a.request();
    const auto b_info = b.request();
    validate_matmul_inputs(a_info, b_info, block_size);

    const int64_t M = a_info.shape[0];
    const int64_t K = a_info.shape[1];
    const int64_t N = b_info.shape[1];

    py::array_t<float> out({M, N});
    const auto* a_ptr = static_cast<const float*>(a_info.ptr);
    const auto* b_ptr = static_cast<const float*>(b_info.ptr);
    auto* c_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::matmul_tiled(a_ptr, b_ptr, c_ptr, M, K, N, block_size);
    }
    return out;
}

py::array_t<float> py_matmul_tiled_omp(
    const FloatArray& a,
    const FloatArray& b,
    int64_t block_size
) {
    const auto a_info = a.request();
    const auto b_info = b.request();
    validate_matmul_inputs(a_info, b_info, block_size);

    const int64_t M = a_info.shape[0];
    const int64_t K = a_info.shape[1];
    const int64_t N = b_info.shape[1];

    py::array_t<float> out({M, N});
    const auto* a_ptr = static_cast<const float*>(a_info.ptr);
    const auto* b_ptr = static_cast<const float*>(b_info.ptr);
    auto* c_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::matmul_tiled_omp(a_ptr, b_ptr, c_ptr, M, K, N, block_size);
    }
    return out;
}

py::dict py_build_info() {
    py::dict info;
#ifdef _OPENMP
    info["openmp_enabled"] = true;
    info["max_threads"] = omp_get_max_threads();
#else
    info["openmp_enabled"] = false;
    info["max_threads"] = 1;
#endif
    info["compiler"] = std::string(KERNELFORGE_COMPILER);
    info["cxx_flags"] = std::string(KERNELFORGE_CXX_FLAGS);
    info["build_type"] = std::string(KERNELFORGE_BUILD_TYPE);
    info["cxx_standard"] = "C++20";
    return info;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "kernelforge C++20 + OpenMP CPU ML kernels";

    m.def(
        "matmul_naive",
        &py_matmul_naive,
        py::arg("a"),
        py::arg("b"),
        "Naive i-j-k C++ matrix multiplication for 2D float32 arrays."
    );
    m.def(
        "matmul_ikj",
        &py_matmul_ikj,
        py::arg("a"),
        py::arg("b"),
        "Loop-reordered i-k-j C++ matrix multiplication for spatial locality."
    );
    m.def(
        "matmul_tiled",
        &py_matmul_tiled,
        py::arg("a"),
        py::arg("b"),
        py::arg("block_size") = 64,
        "Cache-tiled (blocked) C++ matrix multiplication."
    );
    m.def(
        "matmul_tiled_omp",
        &py_matmul_tiled_omp,
        py::arg("a"),
        py::arg("b"),
        py::arg("block_size") = 64,
        "Cache-tiled + OpenMP multi-threaded + SIMD-friendly matrix multiplication."
    );
    m.def(
        "build_info",
        &py_build_info,
        "Return compile-time flags, compiler version, and OpenMP thread metadata."
    );
}
