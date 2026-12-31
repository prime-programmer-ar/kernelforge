#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "kernelforge/conv2d.hpp"
#include "kernelforge/fused_ops.hpp"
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

void validate_2d_nonempty(const py::buffer_info& x_info, const char* op_name) {
    if (x_info.ndim != 2) {
        std::ostringstream oss;
        oss << op_name << " expects a 2D float32 array, got ndim=" << x_info.ndim;
        throw py::value_error(oss.str());
    }
    if (x_info.shape[0] <= 0 || x_info.shape[1] <= 0) {
        std::ostringstream oss;
        oss << op_name << " expects non-empty 2D input, got shape=(" << x_info.shape[0] << ", "
            << x_info.shape[1] << ")";
        throw py::value_error(oss.str());
    }
}

void validate_layernorm_inputs(
    const py::buffer_info& x_info,
    const py::buffer_info& g_info,
    const py::buffer_info& b_info,
    float eps,
    const char* op_name
) {
    validate_2d_nonempty(x_info, op_name);
    if (g_info.ndim != 1 || b_info.ndim != 1) {
        std::ostringstream oss;
        oss << op_name << " expects 1D gamma and beta, got ndim=" << g_info.ndim
            << " and ndim=" << b_info.ndim;
        throw py::value_error(oss.str());
    }
    const int64_t N = x_info.shape[1];
    if (g_info.shape[0] != N || b_info.shape[0] != N) {
        std::ostringstream oss;
        oss << op_name << " gamma/beta length must match feature dim " << N << ", got "
            << g_info.shape[0] << " and " << b_info.shape[0];
        throw py::value_error(oss.str());
    }
    if (eps <= 0.0f) {
        std::ostringstream oss;
        oss << op_name << " eps must be positive, got " << eps;
        throw py::value_error(oss.str());
    }
}

struct Conv2dDims {
    int64_t N, C_in, H, W_in, C_out, KH, KW, H_out, W_out;
};

Conv2dDims validate_conv2d_inputs(
    const py::buffer_info& x_info,
    const py::buffer_info& w_info,
    const std::optional<py::buffer_info>& b_info,
    int64_t stride,
    int64_t padding,
    int64_t block_size,
    const char* op_name
) {
    if (x_info.ndim != 4 || w_info.ndim != 4) {
        std::ostringstream oss;
        oss << op_name << " expects 4D NCHW input and weight, got ndim=" << x_info.ndim
            << " and ndim=" << w_info.ndim;
        throw py::value_error(oss.str());
    }
    if (stride <= 0) {
        throw py::value_error(std::string(op_name) + " stride must be >= 1");
    }
    if (padding < 0) {
        throw py::value_error(std::string(op_name) + " padding must be >= 0");
    }
    if (block_size <= 0) {
        throw py::value_error(std::string(op_name) + " block_size must be >= 1");
    }

    const int64_t N = x_info.shape[0];
    const int64_t C_in = x_info.shape[1];
    const int64_t H = x_info.shape[2];
    const int64_t W_in = x_info.shape[3];

    const int64_t C_out = w_info.shape[0];
    const int64_t W_cin = w_info.shape[1];
    const int64_t KH = w_info.shape[2];
    const int64_t KW = w_info.shape[3];

    if (C_in != W_cin) {
        std::ostringstream oss;
        oss << op_name << " input channels (" << C_in << ") must match weight channels (" << W_cin
            << ")";
        throw py::value_error(oss.str());
    }
    if (b_info.has_value()) {
        if (b_info->ndim != 1 || b_info->shape[0] != C_out) {
            std::ostringstream oss;
            oss << op_name << " bias must be 1D of length " << C_out;
            throw py::value_error(oss.str());
        }
    }

    const int64_t num_h = H + 2 * padding - KH;
    const int64_t num_w = W_in + 2 * padding - KW;
    if (num_h < 0 || num_w < 0) {
        std::ostringstream oss;
        oss << op_name << " kernel (" << KH << "x" << KW << ") is larger than padded input ("
            << (H + 2 * padding) << "x" << (W_in + 2 * padding) << ")";
        throw py::value_error(oss.str());
    }

    return Conv2dDims{
        N,
        C_in,
        H,
        W_in,
        C_out,
        KH,
        KW,
        num_h / stride + 1,
        num_w / stride + 1,
    };
}

// ---- MatMul ----

py::array_t<float> py_matmul_naive(const FloatArray& a, const FloatArray& b) {
    const auto a_info = a.request();
    const auto b_info = b.request();
    validate_matmul_inputs(a_info, b_info);

    const int64_t M = a_info.shape[0], K = a_info.shape[1], N = b_info.shape[1];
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

    const int64_t M = a_info.shape[0], K = a_info.shape[1], N = b_info.shape[1];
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

    const int64_t M = a_info.shape[0], K = a_info.shape[1], N = b_info.shape[1];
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

    const int64_t M = a_info.shape[0], K = a_info.shape[1], N = b_info.shape[1];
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

// ---- Fused Ops (Softmax & LayerNorm) ----

py::array_t<float> py_softmax_unfused(const FloatArray& x) {
    const auto x_info = x.request();
    validate_2d_nonempty(x_info, "softmax_unfused");
    const int64_t M = x_info.shape[0], N = x_info.shape[1];

    py::array_t<float> out({M, N});
    const auto* x_ptr = static_cast<const float*>(x_info.ptr);
    auto* y_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::softmax_unfused(x_ptr, y_ptr, M, N);
    }
    return out;
}

py::array_t<float> py_softmax_fused_omp(const FloatArray& x) {
    const auto x_info = x.request();
    validate_2d_nonempty(x_info, "softmax_fused_omp");
    const int64_t M = x_info.shape[0], N = x_info.shape[1];

    py::array_t<float> out({M, N});
    const auto* x_ptr = static_cast<const float*>(x_info.ptr);
    auto* y_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::softmax_fused_omp(x_ptr, y_ptr, M, N);
    }
    return out;
}

py::array_t<float> py_layernorm_unfused(
    const FloatArray& x,
    const FloatArray& gamma,
    const FloatArray& beta,
    float eps
) {
    const auto x_info = x.request();
    const auto g_info = gamma.request();
    const auto b_info = beta.request();
    validate_layernorm_inputs(x_info, g_info, b_info, eps, "layernorm_unfused");

    const int64_t M = x_info.shape[0], N = x_info.shape[1];
    py::array_t<float> out({M, N});
    const auto* x_ptr = static_cast<const float*>(x_info.ptr);
    const auto* g_ptr = static_cast<const float*>(g_info.ptr);
    const auto* b_ptr = static_cast<const float*>(b_info.ptr);
    auto* y_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::layernorm_unfused(x_ptr, g_ptr, b_ptr, y_ptr, M, N, eps);
    }
    return out;
}

py::array_t<float> py_layernorm_fused_omp(
    const FloatArray& x,
    const FloatArray& gamma,
    const FloatArray& beta,
    float eps
) {
    const auto x_info = x.request();
    const auto g_info = gamma.request();
    const auto b_info = beta.request();
    validate_layernorm_inputs(x_info, g_info, b_info, eps, "layernorm_fused_omp");

    const int64_t M = x_info.shape[0], N = x_info.shape[1];
    py::array_t<float> out({M, N});
    const auto* x_ptr = static_cast<const float*>(x_info.ptr);
    const auto* g_ptr = static_cast<const float*>(g_info.ptr);
    const auto* b_ptr = static_cast<const float*>(b_info.ptr);
    auto* y_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::layernorm_fused_omp(x_ptr, g_ptr, b_ptr, y_ptr, M, N, eps);
    }
    return out;
}

// ---- Conv2D ----

py::array_t<float> py_conv2d_direct(
    const FloatArray& x,
    const FloatArray& weight,
    const std::optional<FloatArray>& bias,
    int64_t stride,
    int64_t padding
) {
    const auto x_info = x.request();
    const auto w_info = weight.request();
    std::optional<py::buffer_info> b_info;
    if (bias.has_value()) {
        b_info = bias->request();
    }
    const auto dims =
        validate_conv2d_inputs(x_info, w_info, b_info, stride, padding, 1, "conv2d_direct");

    py::array_t<float> out({dims.N, dims.C_out, dims.H_out, dims.W_out});
    const auto* x_ptr = static_cast<const float*>(x_info.ptr);
    const auto* w_ptr = static_cast<const float*>(w_info.ptr);
    const float* b_ptr = b_info.has_value() ? static_cast<const float*>(b_info->ptr) : nullptr;
    auto* y_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::conv2d_direct(
            x_ptr, w_ptr, b_ptr, y_ptr, dims.N, dims.C_in, dims.H, dims.W_in, dims.C_out, dims.KH,
            dims.KW, stride, padding
        );
    }
    return out;
}

py::array_t<float> py_conv2d_im2col_omp(
    const FloatArray& x,
    const FloatArray& weight,
    const std::optional<FloatArray>& bias,
    int64_t stride,
    int64_t padding,
    int64_t block_size
) {
    const auto x_info = x.request();
    const auto w_info = weight.request();
    std::optional<py::buffer_info> b_info;
    if (bias.has_value()) {
        b_info = bias->request();
    }
    const auto dims = validate_conv2d_inputs(
        x_info, w_info, b_info, stride, padding, block_size, "conv2d_im2col_omp"
    );

    py::array_t<float> out({dims.N, dims.C_out, dims.H_out, dims.W_out});
    const auto* x_ptr = static_cast<const float*>(x_info.ptr);
    const auto* w_ptr = static_cast<const float*>(w_info.ptr);
    const float* b_ptr = b_info.has_value() ? static_cast<const float*>(b_info->ptr) : nullptr;
    auto* y_ptr = static_cast<float*>(out.request().ptr);

    {
        py::gil_scoped_release release;
        kernelforge::conv2d_im2col_omp(
            x_ptr, w_ptr, b_ptr, y_ptr, dims.N, dims.C_in, dims.H, dims.W_in, dims.C_out, dims.KH,
            dims.KW, stride, padding, block_size
        );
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

    m.def("matmul_naive", &py_matmul_naive, py::arg("a"), py::arg("b"));
    m.def("matmul_ikj", &py_matmul_ikj, py::arg("a"), py::arg("b"));
    m.def(
        "matmul_tiled",
        &py_matmul_tiled,
        py::arg("a"),
        py::arg("b"),
        py::arg("block_size") = 64
    );
    m.def(
        "matmul_tiled_omp",
        &py_matmul_tiled_omp,
        py::arg("a"),
        py::arg("b"),
        py::arg("block_size") = 64
    );

    m.def("softmax_unfused", &py_softmax_unfused, py::arg("x"));
    m.def("softmax_fused_omp", &py_softmax_fused_omp, py::arg("x"));
    m.def(
        "layernorm_unfused",
        &py_layernorm_unfused,
        py::arg("x"),
        py::arg("gamma"),
        py::arg("beta"),
        py::arg("eps") = 1e-5f
    );
    m.def(
        "layernorm_fused_omp",
        &py_layernorm_fused_omp,
        py::arg("x"),
        py::arg("gamma"),
        py::arg("beta"),
        py::arg("eps") = 1e-5f
    );

    m.def(
        "conv2d_direct",
        &py_conv2d_direct,
        py::arg("x"),
        py::arg("weight"),
        py::arg("bias") = py::none(),
        py::arg("stride") = 1,
        py::arg("padding") = 0
    );
    m.def(
        "conv2d_im2col_omp",
        &py_conv2d_im2col_omp,
        py::arg("x"),
        py::arg("weight"),
        py::arg("bias") = py::none(),
        py::arg("stride") = 1,
        py::arg("padding") = 0,
        py::arg("block_size") = 64
    );

    m.def("build_info", &py_build_info);
}
