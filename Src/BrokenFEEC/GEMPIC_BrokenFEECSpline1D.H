/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECSPLINE1D_H_
#define GEMPIC_BROKENFEECSPLINE1D_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "GEMPIC_BandedMatrix.H"
#include "GEMPIC_BrokenFEECDegrees.H"

namespace Gempic::BrokenFEEC
{
enum class SplineType
{
    N, //!< B-splines N_i of degree p, coefficients on nodes
    D  //!< D-splines D_j of degree p - 1, coefficients on cells
};

namespace Impl
{
static_assert(maxFEECSplineDegree == 5, "inverseSmallInt: extend the table");
//! 1/m for m in [1, maxFEECSplineDegree] (entry 0 unused)
inline constexpr std::array<amrex::Real, maxFEECSplineDegree + 1> inverseSmallInt{
    0.0, 1.0, 0.5, 1.0 / 3.0, 0.25, 0.2};
//! dedicated device copy
static AMREX_GPU_CONSTANT std::array<amrex::Real, maxFEECSplineDegree + 1> const
    inverseSmallIntDevice{inverseSmallInt};
} // namespace Impl

/**
 * 1/m for m in [1, maxFEECSplineDegree], from a table. With FP64 divisions instead,
 * evaluate_on_span takes 1.6-2.4x the time on an A100 for p >= 3 (1.0-1.8x for p <= 2).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real inverse_small_int (int m)
{
#if AMREX_DEVICE_COMPILE
    return Impl::inverseSmallIntDevice[m];
#else
    return Impl::inverseSmallInt[m];
#endif
}

//! Greville point zeta_i = (t_{i+1} + ... + t_{i+p}) / p of degree p (also for a run-time
//! degree) on N_el cells, with the knots t_k = clamp(k - p, 0, N_el) / N_el of SplineBasis1D
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real greville (int i, int degree, int nCells)
{
    int sum{0};
    for (int k = 1; k <= degree; ++k)
    {
        sum += std::clamp(i + k - degree, 0, nCells);
    }
    return static_cast<amrex::Real>(sum) / static_cast<amrex::Real>(degree * nCells);
}

/**
 * Clamped uniform spline basis on [0,1].
 *
 * Knots t_0, ..., t_{N_el+2p}: t_k = 0 for k <= p, t_k = (k-p)/N_el in between, t_k = 1 for
 * k >= N_el+p.
 * The knot interval [t_k, t_{k+1}) with p <= k < N_el+p is called span k.
 */
template <int degree>
struct SplineBasis1D
{
    static_assert(degree >= 1 && degree <= maxFEECSplineDegree,
                  "SplineBasis1D: degree must be in [1, maxFEECSplineDegree]");

    //! Values of the p + 1 B-splines N_i and the p D-splines D_j that are nonzero on one span
    using NValues = std::array<amrex::Real, degree + 1>;
    using DValues = std::array<amrex::Real, degree>;

    int m_nCells{1};

    //! Integer knot tau_k = N_el t_k = clamp(k - p, 0, N_el)
    AMREX_GPU_HOST_DEVICE int scaled_knot (int k) const
    {
        return std::clamp(k - degree, 0, m_nCells);
    }

    AMREX_GPU_HOST_DEVICE amrex::Real knot (int k) const
    {
        return static_cast<amrex::Real>(scaled_knot(k)) / static_cast<amrex::Real>(m_nCells);
    }

    //! Span k with t_k <= xi < t_{k+1}; xi = 1 belongs to the last span
    AMREX_GPU_HOST_DEVICE int span (amrex::Real xi) const
    {
        int const cell{static_cast<int>(std::floor(xi * static_cast<amrex::Real>(m_nCells)))};
        return degree + std::clamp(cell, 0, m_nCells - 1);
    }

    /**
     * One Cox-de Boor pass on span k; valuesN[r] = N_{k-p+r}(xi) (r <= p), valuesD[r] =
     * D_{k-p+r}(xi) (r < p).
     *
     * Division-free (see inverse_small_int): the recursion runs in scaledXi = N_el xi, where the
     * knots are integers tau_k and every denominator is an integer difference in [1, j] over N_el.
     */
    AMREX_GPU_HOST_DEVICE void evaluate_on_span (NValues& valuesN,
                                                 DValues& valuesD,
                                                 int k,
                                                 amrex::Real xi) const
    {
        constexpr int p{degree};
        amrex::Real const scaledXi{xi * static_cast<amrex::Real>(m_nCells)};
        amrex::Real const dScale{static_cast<amrex::Real>(p * m_nCells)};
        std::array<amrex::Real, degree + 1> left;
        std::array<amrex::Real, degree + 1> right;
        valuesN[0] = amrex::Real(1.0);
        for (int j = 1; j <= p; ++j)
        {
            left[j] = scaledXi - static_cast<amrex::Real>(scaled_knot(k + 1 - j));
            right[j] = static_cast<amrex::Real>(scaled_knot(k + j)) - scaledXi;
            amrex::Real saved{0.0};
            for (int r = 0; r < j; ++r)
            {
                // term = N^{j-1}_{k-j+1+r} / (tau_{k+r+1} - tau_{k+r+1-j})
                amrex::Real const term{valuesN[r] * inverse_small_int(scaled_knot(k + r + 1) -
                                                                      scaled_knot(k + r + 1 - j))};
                if (j == p)
                {
                    // D_{k-p+r} = p / (t_{k+r+1} - t_{k-p+r+1}) N^{p-1}_{k-p+1+r}
                    valuesD[r] = dScale * term;
                }
                valuesN[r] = saved + right[r + 1] * term;
                saved = left[j - r] * term;
            }
            valuesN[j] = saved;
        }
    }

    //! valuesN[r] = N_{first+r}(xi) (r <= p), valuesD[r] = D_{first+r}(xi) (r < p); returns first
    AMREX_GPU_HOST_DEVICE int evaluate (NValues& valuesN, DValues& valuesD, amrex::Real xi) const
    {
        int const k{span(xi)};
        evaluate_on_span(valuesN, valuesD, k, xi);
        return k - degree;
    }

    //! Greville point zeta_i, i < n_N
    AMREX_GPU_HOST_DEVICE amrex::Real greville (int i) const
    {
        return BrokenFEEC::greville(i, degree, m_nCells);
    }
};

//! The weights gamma_k = m_gamma[k - 1], k = 1, ..., m_length, of SplineComplex1D::moment_stencil
struct MomentStencil
{
    int m_length{0};
    std::array<amrex::Real, maxFEECSplineDegree + 1> m_gamma{};
};

/**
 * Mass matrix weight (offset + xi)^power on the reference interval, power in {-1, 0, 1}. On a
 * patch [xLo, xLo + L], x^power = L^power (xLo / L + xi)^power: the caller scales by L^power.
 * Requires offset >= 0, for power = -1 offset >= 1 / N_el (the pole at least one cell away).
 */
struct MassWeight
{
    int m_power{0};
    amrex::Real m_offset{0.0};

    amrex::Real operator()(amrex::Real xi) const;
};

//! Host: the 1D complex span{N_i} -> span{D_j} on [0, 1] of degree p (any p in [1,
//! maxFEECSplineDegree]) with its projections and mass matrices; device code uses
//! SplineBasis1D<p> with the compiled degrees
class SplineComplex1D
{
public:
    SplineComplex1D(int nCells, int degree);

    int n_cells () const { return m_nCells; }
    int degree () const { return m_degree; }
    int size_n () const { return m_nCells + m_degree; }
    int size_d () const { return m_nCells + m_degree - 1; }
    std::vector<amrex::Real> const& greville () const { return m_greville; }

    //! (I^N)_{ki} = N_i(zeta_k), n_N x n_N, half-bandwidth p - 1 (for tests)
    BandedMatrix const& collocation () const { return m_collocation; }
    //! (H^D)_{kj} = int_{zeta_k}^{zeta_{k+1}} D_j, n_D x n_D, half-bandwidth p - 1 (for tests)
    BandedMatrix const& histopolation () const { return m_histopolation; }
    BandedLU const& collocation_factor () const { return m_collocationFactor; }
    BandedLU const& histopolation_factor () const { return m_histopolationFactor; }

    //! M^N[w]_{ij} = int_0^1 N_i N_j w dxi (half-bandwidth p)
    BandedMatrix mass_n(MassWeight const& weight = {}) const;
    //! M^D[w]_{ij} = int_0^1 D_i D_j w dxi (half-bandwidth p-1)
    BandedMatrix mass_d(MassWeight const& weight = {}) const;

    /**
     * gamma_1, ..., gamma_{r+1} with int_0^1 (N_0 - sum_k gamma_k N_k) xi^j dxi = 0 for j <= r =
     * @p momentDegree; by the symmetry xi -> 1 - xi the same gamma_k give
     * int_0^1 (N_{n-1} - sum_k gamma_k N_{n-1-k}) xi^j dxi = 0 for the upper end (n = N_el + p).
     * Length 0 for r = -1. Requires -1 <= r <= maxFEECSplineDegree and N_el + p >= r + 3.
     */
    MomentStencil moment_stencil(int momentDegree) const;

private:
    template <int degree>
    void assemble_projections();
    template <SplineType splineType, int degree>
    BandedMatrix assemble_mass(MassWeight const& weight) const;

    int m_nCells;
    int m_degree;
    std::vector<amrex::Real> m_greville;
    BandedMatrix m_collocation;
    BandedMatrix m_histopolation;
    BandedLU m_collocationFactor;
    BandedLU m_histopolationFactor;
};

} // namespace Gempic::BrokenFEEC

#endif
