/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <AMReX_Gpu.H>

#include "GEMPIC_BandedMatrix.H"
#include "GEMPIC_NumTools.H"
#include "TestUtils/GEMPIC_TestVectors.H"

namespace
{
using namespace Gempic::BrokenFEEC;
using namespace Gempic::Test::Utils;

//! Non-symmetric random band, strictly diagonally dominant (stable LU without pivoting)
BandedMatrix random_band (int n, int halfBandwidth, unsigned seed)
{
    BandedMatrix a{n, halfBandwidth};
    std::vector<amrex::Real> const values{random_vector(n * (2 * halfBandwidth + 1), seed)};
    size_t next{0};
    for (int i = 0; i < n; ++i)
    {
        for (int j = std::max(0, i - halfBandwidth); j <= std::min(n - 1, i + halfBandwidth); ++j)
        {
            a(i, j) = values[next++];
        }
        a(i, i) += 2 * halfBandwidth + 1;
    }
    return a;
}

std::vector<amrex::Real> dense_product (BandedMatrix const& a, std::vector<amrex::Real> const& x)
{
    int const n{a.size()};
    std::vector<amrex::Real> result(n, 0.0);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j) result[i] += a(i, j) * x[j];
    }
    return result;
}

//! view.apply<halfBandwidth> on the nLines lines interleaved in @p rhs (stride nLines), in a
//! device kernel
template <typename View, int halfBandwidth>
std::vector<amrex::Real> apply_on_device (View const& view,
                                          std::vector<amrex::Real> const& rhs,
                                          int nLines)
{
    amrex::Gpu::DeviceVector<amrex::Real> x(rhs.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, rhs.begin(), rhs.end(), x.begin());
    std::span<amrex::Real> const xSpan{x};
    amrex::ParallelFor(nLines, [=] AMREX_GPU_DEVICE(int line)
                       { view.template apply<halfBandwidth>(xSpan.subspan(line), nLines); });
    std::vector<amrex::Real> result(rhs.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, x.begin(), x.end(), result.begin());
    return result;
}

//! Product and LU solve on the host against the dense ones, sizes below and above the bandwidth
template <int halfBandwidth>
void check_host_apply ()
{
    for (int n : {1, 2, 7})
    {
        SCOPED_TRACE("halfBandwidth = " + std::to_string(halfBandwidth) +
                     ", n = " + std::to_string(n));
        BandedMatrix const a{random_band(n, halfBandwidth, 11)};
        std::vector<amrex::Real> const x{random_vector(n, 7)};

        std::vector<amrex::Real> const productReference{dense_product(a, x)};
        std::vector<amrex::Real> product{x};
        BandedProduct{a}.host_view().apply<halfBandwidth>(product);
        EXPECT_LE(max_abs_diff(product, productReference), 1e-14 * max_abs(productReference));

        std::vector<amrex::Real> solveReference;
        Gempic::solve_system_gj(solveReference, a.dense(), x);
        std::vector<amrex::Real> solution{x};
        BandedLU{a}.host_view().apply<halfBandwidth>(solution);
        EXPECT_LE(max_abs_diff(solution, solveReference), 1e-14 * max_abs(solveReference));
    }
}

//! Device kernel on strided lines against the host apply on each extracted line (stride 1, so
//! independent of the stride indexing)
template <int halfBandwidth>
void check_device_apply ()
{
    SCOPED_TRACE("halfBandwidth = " + std::to_string(halfBandwidth));
    int const n{7};
    int const nLines{5};
    BandedMatrix const a{random_band(n, halfBandwidth, 13)};
    BandedProduct const product{a};
    BandedLU const lu{a};
    std::vector<amrex::Real> const rhs{random_vector(n * nLines, 3)};
    std::vector<amrex::Real> const resultProduct{
        apply_on_device<BandedMatrixView, halfBandwidth>(product.device_view(), rhs, nLines)};
    std::vector<amrex::Real> const resultSolve{
        apply_on_device<BandedLUView, halfBandwidth>(lu.device_view(), rhs, nLines)};

    for (int line = 0; line < nLines; ++line)
    {
        std::vector<amrex::Real> lineProduct(n);
        for (int i = 0; i < n; ++i) lineProduct[i] = rhs[i * nLines + line];
        std::vector<amrex::Real> lineSolve{lineProduct};
        product.host_view().apply<halfBandwidth>(lineProduct);
        lu.host_view().apply<halfBandwidth>(lineSolve);
        // Same arithmetic up to FMA contraction in the kernel
        for (int i = 0; i < n; ++i)
        {
            EXPECT_NEAR(resultProduct[i * nLines + line], lineProduct[i],
                        1e-13 * max_abs(lineProduct));
            EXPECT_NEAR(resultSolve[i * nLines + line], lineSolve[i], 1e-13 * max_abs(lineSolve));
        }
    }
}

/* Runs check<halfBandwidth>() for halfBandwidth in [0, 5]: p - 1 (I^N, H^D) and p (M^N) for spline
 * degrees p <= 5 */
template <typename Check>
void for_each_half_bandwidth (Check const& check)
{
    [&]<int... halfBandwidth>(std::integer_sequence<int, halfBandwidth...>)
    { (check.template operator()<halfBandwidth>(), ...); }(std::make_integer_sequence<int, 6>{});
}

TEST(BandedMatrix, Entries)
{
    BandedMatrix a{4, 1};
    a(0, 0) = 1.0;
    a(0, 1) = 2.0;
    a(3, 2) = 3.0;
    BandedMatrix const& constA{a};
    EXPECT_EQ(constA(0, 1), 2.0);
    EXPECT_EQ(constA(3, 2), 3.0);
    EXPECT_EQ(constA(0, 2), 0.0);  // outside the band
    EXPECT_EQ(constA(0, -1), 0.0); // outside the matrix

    EXPECT_TRUE(a.in_band(1, 2));
    EXPECT_FALSE(a.in_band(0, 2));
    EXPECT_FALSE(a.in_band(0, -1));
    EXPECT_FALSE(a.in_band(3, 4));
    EXPECT_FALSE(a.in_band(4, 4));
    EXPECT_THROW(a(0, 2) = 1.0, std::runtime_error);
    EXPECT_THROW(a(0, -1) = 1.0, std::runtime_error);
    EXPECT_THROW(a(3, 4) = 1.0, std::runtime_error);

    std::vector<amrex::Real> const dense{a.dense()};
    EXPECT_EQ(dense[1], 2.0);
    EXPECT_EQ(dense[3 * 4 + 2], 3.0);
}

TEST(BandedMatrix, HostApply)
{
    for_each_half_bandwidth([]<int halfBandwidth>() { check_host_apply<halfBandwidth>(); });
}

TEST(BandedMatrix, DeviceApply)
{
    for_each_half_bandwidth([]<int halfBandwidth>() { check_device_apply<halfBandwidth>(); });
}

TEST(BandedMatrix, ZeroPivot)
{
    BandedMatrix a{3, 1};
    a(0, 1) = 1.0;
    a(1, 0) = 1.0;
    EXPECT_THROW(BandedLU{a}, std::runtime_error);
}

} // namespace
