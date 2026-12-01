/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <algorithm>
#include <string>
#include <type_traits>

#include "GEMPIC_BandedMatrix.H"
#include "GEMPIC_Config.H"

namespace Gempic::BrokenFEEC
{
namespace
{
template <typename T>
void to_device (amrex::Gpu::DeviceVector<T>& device, std::vector<T> const& host)
{
    device.resize(host.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), device.begin());
}
} // namespace

BandedMatrix::BandedMatrix(int size, int halfBandwidth) :
    m_size{size},
    m_halfBandwidth{halfBandwidth},
    m_data(static_cast<size_t>(size) * (2 * halfBandwidth + 1), 0.0)
{
}

amrex::Real& BandedMatrix::operator ()(int i, int j)
{
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(in_band(i, j), "BandedMatrix: entry (" + std::to_string(i) +
                                                         ", " + std::to_string(j) +
                                                         ") outside the band");
    return m_data[index(i, j)];
}

amrex::Real BandedMatrix::operator ()(int i, int j) const
{
    return in_band(i, j) ? m_data[index(i, j)] : 0.0;
}

std::vector<amrex::Real> BandedMatrix::dense () const
{
    std::vector<amrex::Real> result(static_cast<size_t>(m_size) * m_size, 0.0);
    for (int i = 0; i < m_size; ++i)
    {
        for (int j = std::max(0, i - m_halfBandwidth);
             j <= std::min(m_size - 1, i + m_halfBandwidth); ++j)
        {
            result[static_cast<size_t>(i) * m_size + j] = (*this)(i, j);
        }
    }
    return result;
}

void factorize_lu (std::vector<amrex::Real>& factor, BandedMatrix const& a)
{
    int const n{a.size()};
    int const halfBandwidth{a.half_bandwidth()};
    // Same layout as BandedMatrix
    factor = a.data();
    auto lu = [&] (int i, int j) -> amrex::Real&
    { return factor[band_index(i, j, halfBandwidth)]; };
    for (int k = 0; k < n; ++k)
    {
        amrex::Real const pivot{lu(k, k)};
        GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(pivot != 0.0, "factorize_lu: zero pivot");
        for (int i = k + 1; i <= std::min(n - 1, k + halfBandwidth); ++i)
        {
            lu(i, k) /= pivot;
            for (int j = k + 1; j <= std::min(n - 1, k + halfBandwidth); ++j)
            {
                lu(i, j) -= lu(i, k) * lu(k, j);
            }
        }
        lu(k, k) = 1.0 / pivot;
    }
}

template <typename View>
BandedStorage<View>::BandedStorage(BandedMatrix const& a)
{
    if constexpr (std::is_same_v<View, BandedMatrixView>)
    {
        m_host = a.data();
    }
    else
    {
        factorize_lu(m_host, a);
    }
    to_device(m_device, m_host);
    m_hostView = View{a.size(), a.half_bandwidth(), m_host};
    m_deviceView = View{a.size(), a.half_bandwidth(), m_device};
}

template class BandedStorage<BandedMatrixView>;
template class BandedStorage<BandedLUView>;
} // namespace Gempic::BrokenFEEC
