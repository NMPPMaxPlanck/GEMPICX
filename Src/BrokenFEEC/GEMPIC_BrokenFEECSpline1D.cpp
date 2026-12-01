/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <algorithm>
#include <cmath>
#include <string>

#include "GEMPIC_BrokenFEECSpline1D.H"
#include "GEMPIC_Config.H"
#include "GEMPIC_NumTools.H"

namespace Gempic::BrokenFEEC
{
namespace
{
template <SplineType splineType, typename NValues, typename DValues>
auto const& values_of (NValues const& valuesN, DValues const& valuesD)
{
    if constexpr (splineType == SplineType::N)
    {
        return valuesN;
    }
    else
    {
        return valuesD;
    }
}
} // namespace

amrex::Real MassWeight::operator ()(amrex::Real xi) const
{
    switch (m_power)
    {
        case 1:
            return m_offset + xi;
        case -1:
            return 1.0 / (m_offset + xi);
        default:
            return 1.0;
    }
}

SplineComplex1D::SplineComplex1D(int nCells, int degree) : m_nCells{nCells}, m_degree{degree}
{
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(nCells >= 1, "SplineComplex1D: nCells must be >= 1");
    Impl::dispatch_degree(degree, [&]<int p>() { assemble_projections<p>(); });
}

template <int p>
void SplineComplex1D::assemble_projections ()
{
    SplineBasis1D<p> const basis{m_nCells};
    m_greville.resize(size_n());
    for (int i = 0; i < size_n(); ++i)
    {
        m_greville[i] = basis.greville(i);
    }

    typename SplineBasis1D<p>::NValues valuesN{};
    typename SplineBasis1D<p>::DValues valuesD{};

    /* Half-bandwidth p-1: interior rows only need floor(p/2) but p-1 near the clamped ends. The
     * basis values outside the band are zero (e.g. N_1(zeta_0) = 0); they are checked and skipped.
     */
    m_collocation = BandedMatrix{size_n(), p - 1};
    for (int k = 0; k < size_n(); ++k)
    {
        int const first{basis.evaluate(valuesN, valuesD, m_greville[k])};
        for (int r = 0; r <= p; ++r)
        {
            int const i{first + r};
            if (m_collocation.in_band(k, i))
            {
                m_collocation(k, i) = valuesN[r];
            }
            else
            {
                GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(std::abs(valuesN[r]) <= 1e-13,
                                                  "SplineComplex1D: nonzero entry (" +
                                                      std::to_string(k) + ", " + std::to_string(i) +
                                                      ") outside the band");
            }
        }
    }

    /* N_i' = D_{i-1} - D_i gives int_a^b D_j = sum_{i<=j} (N_i(a) - N_i(b)), so row k of H^D is
     * the running sum of row k minus row k+1 of I^N. Both rows vanish left of the band of row k;
     * right of it the sum covers their whole support and is 1 - 1 = 0 (partition of unity). */
    BandedMatrix const& collocation{m_collocation}; // zero outside the band
    m_histopolation = BandedMatrix{size_d(), p - 1};
    for (int k = 0; k < size_d(); ++k)
    {
        amrex::Real sum{0.0};
        for (int j = std::max(0, k - p + 1); j <= std::min(size_d() - 1, k + p - 1); ++j)
        {
            sum += collocation(k, j) - collocation(k + 1, j);
            m_histopolation(k, j) = sum;
        }
    }

    m_collocationFactor = BandedLU{m_collocation};
    m_histopolationFactor = BandedLU{m_histopolation};
}

template <SplineType splineType, int p>
BandedMatrix SplineComplex1D::assemble_mass (MassWeight const& weight) const
{
    SplineBasis1D<p> const basis{m_nCells};
    int const nValues{splineType == SplineType::N ? p + 1 : p};
    int const size{splineType == SplineType::N ? size_n() : size_d()};
    int const halfBandwidth{nValues - 1};
    BandedMatrix mass{size, halfBandwidth};

    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(weight.m_power >= -1 && weight.m_power <= 1,
                                      "SplineComplex1D: mass weight power must be -1, 0 or 1");
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(weight.m_offset >= 0.0,
                                      "SplineComplex1D: mass weight offset must be >= 0");
    bool const inverseX{weight.m_power == -1};
    if (inverseX)
    {
        GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(weight.m_offset >= 1.0 / n_cells(),
                                          "SplineComplex1D: weight 1/x requires offset >= 1 / N_el "
                                          "(at least one cell between the interval and x = 0)");
    }

    typename SplineBasis1D<p>::NValues valuesN{};
    typename SplineBasis1D<p>::DValues valuesD{};
    auto const& values{values_of<splineType>(valuesN, valuesD)};

    /* Gauss points per knot interval:
     * - w = 1, w = x: p+1 points, exact (integrands of degree 2p and 2p+1)
     * - w = 1/x: inverseXPoints + p. Tested for error close to round-off in unit tests
     */
    constexpr int inverseXPoints{12};
    auto const [nodes, weights] = gauss_legendre(0.0, 1.0, inverseX ? inverseXPoints + p : p + 1);
    for (int k = p; k < n_cells() + p; ++k)
    {
        amrex::Real const lo{basis.knot(k)};
        amrex::Real const length{basis.knot(k + 1) - lo};
        int const first{k - p};

        // The products are formed first, so the matrix is exactly symmetric
        for (size_t q = 0; q < nodes.size(); ++q)
        {
            amrex::Real const xi{lo + length * nodes[q]};
            basis.evaluate_on_span(valuesN, valuesD, k, xi);
            amrex::Real const factor{length * weights[q] * weight(xi)};
            for (int row = 0; row < nValues; ++row)
            {
                for (int column = 0; column < nValues; ++column)
                {
                    mass(first + row, first + column) += factor * (values[row] * values[column]);
                }
            }
        }
    }
    return mass;
}

BandedMatrix SplineComplex1D::mass_n (MassWeight const& weight) const
{
    BandedMatrix mass;
    Impl::dispatch_degree(m_degree,
                          [&]<int p>() { mass = assemble_mass<SplineType::N, p>(weight); });
    return mass;
}

BandedMatrix SplineComplex1D::mass_d (MassWeight const& weight) const
{
    BandedMatrix mass;
    Impl::dispatch_degree(m_degree,
                          [&]<int p>() { mass = assemble_mass<SplineType::D, p>(weight); });
    return mass;
}

} // namespace Gempic::BrokenFEEC
