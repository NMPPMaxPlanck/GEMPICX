/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BANDEDMATRIX_H_
#define GEMPIC_BANDEDMATRIX_H_

#include <array>
#include <cstdlib>
#include <span>
#include <vector>

#include <AMReX_BLassert.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

/* Banded matrices with equal lower and upper half-bandwidth, their products and LU solves on host
 * and device. The LU factorization does not pivot: only for matrices for which that is stable
 * (e.g. totally positive, symmetric positive definite or diagonally dominant). */

namespace Gempic::BrokenFEEC
{
//! Index of entry (i, j), |j - i| <= halfBandwidth, in row-major band storage: row i holds the
//! 2 halfBandwidth + 1 entries (i, i - halfBandwidth), ..., (i, i + halfBandwidth)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int band_index (int i, int j, int halfBandwidth)
{
    return (2 * i + 1) * halfBandwidth + j;
}

//! Host only. Entry (i, j) with |j - i| <= halfBandwidth is data[band_index(i, j, halfBandwidth)];
//! the slots of columns outside [0, size) are zero
class BandedMatrix
{
public:
    BandedMatrix() = default;
    BandedMatrix(int size, int halfBandwidth);

    int size () const { return m_size; }
    int half_bandwidth () const { return m_halfBandwidth; }
    bool in_band (int i, int j) const
    {
        return i >= 0 && i < m_size && j >= 0 && j < m_size && std::abs(j - i) <= m_halfBandwidth;
    }

    //! Must lie in the band
    amrex::Real& operator()(int i, int j);
    //! Zero outside the band
    amrex::Real operator()(int i, int j) const;

    std::vector<amrex::Real> const& data () const { return m_data; }
    //! Row-major dense copy (n * n), for tests
    std::vector<amrex::Real> dense() const;

private:
    int index (int i, int j) const { return band_index(i, j, m_halfBandwidth); }

    int m_size{0};
    int m_halfBandwidth{0};
    std::vector<amrex::Real> m_data;
};

//! Banded LU A = L U without pivoting (L unit lower); factor has the band layout of a, the
//! diagonal holds 1 / U_ii. Aborts on a zero pivot.
void factorize_lu(std::vector<amrex::Real>& factor, BandedMatrix const& a);

/*
 * Device-copyable views of a BandedStorage. Each has apply<halfBandwidth>(x, stride): x = A x
 * (BandedMatrixView) or x = A^{-1} x (BandedLUView), in place for x[0],
 * x[stride], ..., x[(size-1) * stride]. halfBandwidth = m_halfBandwidth, known at compile time
 * (e.g. from the degrees of dispatch_degrees): the inner loops have a fixed length and unroll.
 */

struct BandedMatrixView
{
    int m_size{0};
    int m_halfBandwidth{0};
    std::span<amrex::Real const> m_a{};

    template <int halfBandwidth>
    AMREX_GPU_HOST_DEVICE void apply (std::span<amrex::Real> x, int stride = 1) const
    {
        AMREX_ASSERT(halfBandwidth == m_halfBandwidth);
        AMREX_ASSERT(m_size == 0 || static_cast<int>(x.size()) > (m_size - 1) * stride);
        // previous[o] = old x_{i-halfBandwidth+o}: left of the diagonal, x is already overwritten
        std::array<amrex::Real, halfBandwidth> previous{};
        for (int i = 0; i < m_size; ++i)
        {
            amrex::Real sum{0.0};
            // The operator[] of std::array<T, 0> is not constexpr in libstdc++ 15, hence not
            // implicitly __host__ __device__ in HIP: it must not even appear in device code
            if constexpr (halfBandwidth > 0)
            {
                for (int o = 0; o < halfBandwidth; ++o)
                {
                    if (i - halfBandwidth + o >= 0)
                    {
                        sum +=
                            m_a[band_index(i, i - halfBandwidth + o, halfBandwidth)] * previous[o];
                    }
                }
            }
            for (int j = i; j <= i + halfBandwidth; ++j)
            {
                if (j < m_size)
                {
                    sum += m_a[band_index(i, j, halfBandwidth)] * x[j * stride];
                }
            }
            if constexpr (halfBandwidth > 0)
            {
                for (int o = 0; o < halfBandwidth - 1; ++o)
                {
                    previous[o] = previous[o + 1];
                }
                previous[halfBandwidth - 1] = x[i * stride];
            }
            x[i * stride] = sum;
        }
    }
};

struct BandedLUView
{
    int m_size{0};
    int m_halfBandwidth{0};
    std::span<amrex::Real const> m_lu{};

    template <int halfBandwidth>
    AMREX_GPU_HOST_DEVICE void apply (std::span<amrex::Real> x, int stride = 1) const
    {
        AMREX_ASSERT(halfBandwidth == m_halfBandwidth);
        AMREX_ASSERT(m_size == 0 || static_cast<int>(x.size()) > (m_size - 1) * stride);
        for (int i = 0; i < m_size; ++i)
        {
            amrex::Real sum{x[i * stride]};
            for (int j = i - halfBandwidth; j < i; ++j)
            {
                if (j >= 0)
                {
                    sum -= m_lu[band_index(i, j, halfBandwidth)] * x[j * stride];
                }
            }
            x[i * stride] = sum;
        }
        for (int i = m_size - 1; i >= 0; --i)
        {
            amrex::Real sum{x[i * stride]};
            for (int j = i + 1; j <= i + halfBandwidth; ++j)
            {
                if (j < m_size)
                {
                    sum -= m_lu[band_index(i, j, halfBandwidth)] * x[j * stride];
                }
            }
            x[i * stride] = sum * m_lu[band_index(i, i, halfBandwidth)];
        }
    }
};

/**
 * Host and device copies of the band data of View, made from a BandedMatrix: the band itself
 * (BandedProduct) or its LU factor (BandedLU). View::apply applies A or A^{-1}.
 */
template <typename View>
class BandedStorage
{
public:
    BandedStorage() = default;
    explicit BandedStorage(BandedMatrix const& a);
    BandedStorage(BandedStorage&&) = default;
    BandedStorage& operator=(BandedStorage&&) = default;
    BandedStorage(BandedStorage const&) = delete;
    BandedStorage& operator=(BandedStorage const&) = delete;

    View host_view () const { return m_hostView; }
    View device_view () const { return m_deviceView; }

private:
    std::vector<amrex::Real> m_host;
    amrex::Gpu::DeviceVector<amrex::Real> m_device;
    // Views of m_host and m_device; moving the vectors keeps their buffers, so they stay valid
    View m_hostView{};
    View m_deviceView{};
};

using BandedProduct = BandedStorage<BandedMatrixView>;
using BandedLU = BandedStorage<BandedLUView>;
} // namespace Gempic::BrokenFEEC

#endif // GEMPIC_BANDEDMATRIX_H_
