#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <array>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }
    const std::size_t mid = values.size() / 2;
    std::nth_element(values.begin(), values.begin() + mid, values.end());
    double m = values[mid];
    if (values.size() % 2 == 0) {
        std::nth_element(values.begin(), values.begin() + mid - 1, values.end());
        m = 0.5 * (m + values[mid - 1]);
    }
    return m;
}

std::pair<std::array<double, 2>, std::vector<int>> estimate_foe_impl(
    py::array_t<double, py::array::c_style | py::array::forcecast> flow_vectors,
    double inlier_threshold,
    int num_iterations
) {
    auto buf = flow_vectors.request();
    if (buf.ndim != 2 || buf.shape[1] != 2) {
        throw std::runtime_error("flow_vectors must have shape (N, 2)");
    }

    const auto* data = static_cast<const double*>(buf.ptr);
    const int n = static_cast<int>(buf.shape[0]);

    std::array<double, 2> best_foe = {0.0, 0.0};
    int best_inliers = 0;
    std::vector<int> best_k = {0, 0};

    if (n < 2 || num_iterations <= 0) {
        return {best_foe, best_k};
    }

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<int> dist(0, n - 1);

    for (int it = 0; it < num_iterations; ++it) {
        int i1 = dist(gen);
        int i2 = dist(gen);
        while (i2 == i1) {
            i2 = dist(gen);
        }

        const double x1 = data[i1 * 2 + 0];
        const double y1 = data[i1 * 2 + 1];
        const double x2 = data[i2 * 2 + 0];
        const double y2 = data[i2 * 2 + 1];

        const double a = y1 - y2;
        const double b = x2 - x1;
        const double c = x1 * y2 - x2 * y1;

        int inliers = 0;
        std::vector<int> k;
        k.reserve(n);

        for (int i = 0; i < n; ++i) {
            const double x = data[i * 2 + 0];
            const double y = data[i * 2 + 1];
            const double e = std::abs(a * x + b * y + c);
            if (e < inlier_threshold) {
                ++inliers;
                k.push_back(i);
            }
        }

        if (inliers > best_inliers) {
            best_foe = {-c / (1e-10 + a), -c / (1e-10 + b)};
            best_inliers = inliers;
            best_k = std::move(k);
        }

        if (best_inliers > static_cast<int>(0.9 * n)) {
            break;
        }
    }

    return {best_foe, best_k};
}

py::tuple inlier_static_impl(
    py::array_t<double, py::array::c_style | py::array::forcecast> q2,
    py::array_t<double, py::array::c_style | py::array::forcecast> d,
    py::sequence S,
    double inlier_threshold
) {
    auto q_buf = q2.request();
    auto d_buf = d.request();

    if (q_buf.ndim != 2 || q_buf.shape[1] != 2) {
        throw std::runtime_error("q2 must have shape (N, 2)");
    }
    if (d_buf.ndim != 2 || d_buf.shape[1] != 2) {
        throw std::runtime_error("d must have shape (N, 2)");
    }

    if (d_buf.shape[0] != q_buf.shape[0]) {
        throw std::runtime_error("q2 and d must have same first dimension");
    }

    const int h = py::cast<int>(S[0]);
    const int w = py::cast<int>(S[1]);

    auto [foe, inliers] = estimate_foe_impl(d, inlier_threshold, 100);

    const auto* q_ptr = static_cast<const double*>(q_buf.ptr);
    const auto* d_ptr = static_cast<const double*>(d_buf.ptr);

    std::vector<double> mags;
    mags.reserve(inliers.size());
    for (int idx : inliers) {
        const double dx = d_ptr[idx * 2 + 0];
        const double dy = d_ptr[idx * 2 + 1];
        mags.push_back(std::sqrt(dx * dx + dy * dy));
    }

    const double dm = std::abs(median(mags));

    std::vector<std::array<double, 2>> qr_vec;
    std::vector<std::array<double, 2>> dr_vec;
    qr_vec.reserve(inliers.size());
    dr_vec.reserve(inliers.size());

    for (int idx : inliers) {
        const double dx = d_ptr[idx * 2 + 0];
        const double dy = d_ptr[idx * 2 + 1];
        const double m = std::sqrt(dx * dx + dy * dy);

        if (m < 2.0 * dm || dm == 0.0) {
            qr_vec.push_back({q_ptr[idx * 2 + 0], q_ptr[idx * 2 + 1]});
            dr_vec.push_back({dx, dy});
        }
    }

    py::array_t<double> qr(py::array::ShapeContainer{
        static_cast<py::ssize_t>(qr_vec.size()),
        static_cast<py::ssize_t>(2),
    });
    py::array_t<double> dr(py::array::ShapeContainer{
        static_cast<py::ssize_t>(dr_vec.size()),
        static_cast<py::ssize_t>(2),
    });
    auto qr_m = qr.mutable_unchecked<2>();
    auto dr_m = dr.mutable_unchecked<2>();

    for (py::ssize_t i = 0; i < static_cast<py::ssize_t>(qr_vec.size()); ++i) {
        qr_m(i, 0) = qr_vec[static_cast<std::size_t>(i)][0];
        qr_m(i, 1) = qr_vec[static_cast<std::size_t>(i)][1];
        dr_m(i, 0) = dr_vec[static_cast<std::size_t>(i)][0];
        dr_m(i, 1) = dr_vec[static_cast<std::size_t>(i)][1];
    }

    py::array_t<double> foe_abs(py::array::ShapeContainer{
        static_cast<py::ssize_t>(2),
    });
    auto foe_m = foe_abs.mutable_unchecked<1>();
    foe_m(0) = foe[0] + static_cast<double>(w) / 2.0;
    foe_m(1) = foe[1] + static_cast<double>(h) / 2.0;

    return py::make_tuple(qr, dr, foe_abs);
}

}  // namespace

PYBIND11_MODULE(vo_core_cpp, m) {
    m.doc() = "C++ core for visual odometry primitives";

    m.def(
        "estimate_foe",
        &estimate_foe_impl,
        py::arg("flow_vectors"),
        py::arg("inlier_threshold") = 3.0,
        py::arg("num_iterations") = 100
    );

    m.def(
        "inlier_static",
        &inlier_static_impl,
        py::arg("q2"),
        py::arg("d"),
        py::arg("S"),
        py::arg("inlier_threshold") = 3.0
    );
}
