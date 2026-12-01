/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "GEMPIC_BrokenFEECSpline1D.H"
#include "GEMPIC_NumTools.H"
#include "TestUtils/GEMPIC_TestVectors.H"

/* Tests of the BrokenFEEC 1D spline toolbox. The basis is checked against properties that
 * determine it (no second implementation); integrals by Gauss quadrature split at the knots,
 * linear systems by Gempic::solve_system_gj (dense, pivoted). */

namespace
{
using namespace Gempic::BrokenFEEC;
using namespace Gempic::Test::Utils;

//! All N_i(xi) and D_j(xi) of the basis of spline, from SplineBasis1D
std::pair<std::vector<amrex::Real>, std::vector<amrex::Real>> all_values (
    SplineComplex1D const& spline, amrex::Real xi)
{
    std::vector<amrex::Real> allN(spline.size_n(), 0.0);
    std::vector<amrex::Real> allD(spline.size_d(), 0.0);
    Impl::dispatch_degree(spline.degree(),
                          [&]<int p>()
                          {
                              SplineBasis1D<p> const basis{spline.n_cells()};
                              typename SplineBasis1D<p>::NValues valuesN{};
                              typename SplineBasis1D<p>::DValues valuesD{};
                              int const first{basis.evaluate(valuesN, valuesD, xi)};
                              for (int r = 0; r <= p; ++r)
                              {
                                  allN[first + r] = valuesN[r];
                              }
                              for (int r = 0; r < p; ++r)
                              {
                                  allD[first + r] = valuesD[r];
                              }
                          });
    return {allN, allD};
}

//! Solves with the LU factor of I^N or H^D of spline (half-bandwidth p - 1) on the host
void solve_lu (SplineComplex1D const& spline, BandedLU const& factor, std::vector<amrex::Real>& x)
{
    Impl::dispatch_degree(spline.degree(), [&]<int p>() { factor.host_view().apply<p - 1>(x); });
}

//! 1D incidence matrix: (d c)_j = c_{j+1} - c_j
std::vector<amrex::Real> difference (std::vector<amrex::Real> const& coefficients)
{
    std::vector<amrex::Real> differences(coefficients.size() - 1);
    for (size_t j = 0; j + 1 < coefficients.size(); ++j)
    {
        differences[j] = coefficients[j + 1] - coefficients[j];
    }
    return differences;
}

/* Sample points: nPerCell per cell, centered in equal sub-cells (away from the knots). nPerCell >
 * p + 1 makes the checked identities between polynomials of degree <= p exact on each cell. */
constexpr int nPerCell{7};
static_assert(nPerCell > maxFEECSplineDegree + 1);
std::vector<amrex::Real> sample_points (int nCells)
{
    std::vector<amrex::Real> points;
    for (int cell = 0; cell < nCells; ++cell)
    {
        for (int point = 0; point < nPerCell; ++point)
        {
            points.push_back((cell + (point + 0.5) / nPerCell) / nCells);
        }
    }
    return points;
}

//! int_a^b f, nPoints Gauss points on each piece of [a, b] between the knots (exact for piecewise
//! polynomials of degree < 2 nPoints)
template <typename F>
long double integrate (
    F const& f, int nCells, int nPoints, amrex::Real a = 0.0, amrex::Real b = 1.0)
{
    auto const [nodes, weights] = Gempic::gauss_legendre(0.0, 1.0, nPoints);
    long double sum{0.0L};
    for (int cell = 0; cell < nCells; ++cell)
    {
        amrex::Real const lo{std::max(a, static_cast<amrex::Real>(cell) / nCells)};
        amrex::Real const hi{std::min(b, static_cast<amrex::Real>(cell + 1) / nCells)};
        for (int q = 0; q < nPoints && lo < hi; ++q)
        {
            amrex::Real const xi{lo + (hi - lo) * nodes[q]};
            sum += static_cast<long double>((hi - lo) * weights[q]) * f(xi);
        }
    }
    return sum;
}

//! Runs check on the spline of every p in {1,...,5}, N_el in {1, 3, 4, 7}; failures name the case
template <typename Check>
void for_each_case (Check const& check)
{
    for (int p : {1, 2, 3, 4, 5})
    {
        for (int nCells : {1, 3, 4, 7})
        {
            SCOPED_TRACE("p = " + std::to_string(p) + ", N_el = " + std::to_string(nCells));
            SplineComplex1D const spline{nCells, p};
            check(spline);
        }
    }
}

//! End values, partition of unity, non-negativity and Greville points (sum_i zeta_i N_i = xi)
void basis_properties (SplineComplex1D const& spline)
{
    int const nCells{spline.n_cells()};
    int const nN{spline.size_n()};
    std::vector<amrex::Real> const& zeta{spline.greville()};
    ASSERT_EQ(static_cast<int>(zeta.size()), nN);

    // Clamped ends: N_0(0) = 1 and N_{n-1}(1) = 1, all others 0
    std::vector<amrex::Real> const atZero{all_values(spline, 0.0).first};
    std::vector<amrex::Real> const atOne{all_values(spline, 1.0).first};
    for (int i = 0; i < nN; ++i)
    {
        EXPECT_NEAR(atZero[i], i == 0 ? 1.0 : 0.0, 1e-15) << "N_" << i << "(0)";
        EXPECT_NEAR(atOne[i], i == nN - 1 ? 1.0 : 0.0, 1e-15) << "N_" << i << "(1)";
    }

    for (amrex::Real xi : sample_points(nCells))
    {
        auto const [valuesN, valuesD] = all_values(spline, xi);
        amrex::Real sum{0.0};
        amrex::Real linear{0.0};
        for (int i = 0; i < nN; ++i)
        {
            EXPECT_GE(valuesN[i], 0.0) << "N_" << i << "(" << xi << ")";
            sum += valuesN[i];
            linear += zeta[i] * valuesN[i];
        }
        for (size_t j = 0; j < valuesD.size(); ++j)
        {
            EXPECT_GE(valuesD[j], 0.0) << "D_" << j << "(" << xi << ")";
        }
        EXPECT_NEAR(sum, 1.0, 1e-14) << "partition of unity at " << xi;
        EXPECT_NEAR(linear, xi, 1e-14) << "sum zeta_i N_i at " << xi;
    }
}

/* N_i(xi) = N_i(0) + int_0^xi (D_{i-1} - D_i) with D_{-1} = D_{n_D} = 0, i.e. N_i' = D_{i-1} - D_i
 * (the derivative maps V^0 to V^1); exact quadrature, p points per knot interval */
void integral_relation (SplineComplex1D const& spline)
{
    int const p{spline.degree()};
    int const nCells{spline.n_cells()};
    int const nN{spline.size_n()};
    int const nD{spline.size_d()};
    std::vector<amrex::Real> const atZero{all_values(spline, 0.0).first};
    for (amrex::Real xi : sample_points(nCells))
    {
        std::vector<amrex::Real> const valuesN{all_values(spline, xi).first};
        std::vector<amrex::Real> integralD(nD);
        for (int j = 0; j < nD; ++j)
        {
            auto dj = [&] (amrex::Real x) { return all_values(spline, x).second[j]; };
            integralD[j] = static_cast<amrex::Real>(integrate(dj, nCells, p, 0.0, xi));
        }
        for (int i = 0; i < nN; ++i)
        {
            amrex::Real const left{i > 0 ? integralD[i - 1] : 0.0};
            amrex::Real const right{i < nD ? integralD[i] : 0.0};
            EXPECT_NEAR(valuesN[i], atZero[i] + left - right, 1e-13)
                << "N_" << i << "(" << xi << ")";
        }
    }
}

/* D_j of degree p - 1 = N_j of degree p - 1 (same cells) / its integral; for p = 1, N_j of degree 0
 * is the indicator of cell j. With the end values and the integral relation, this determines the
 * basis by induction over p (including its smoothness C^{p-1}). */
void degree_link (SplineComplex1D const& spline)
{
    int const p{spline.degree()};
    int const nCells{spline.n_cells()};
    int const nD{spline.size_d()};
    // N_j of degree p - 1 at xi; for p = 1 the indicator of cell j
    std::optional<SplineComplex1D> lowerSpline;
    if (p > 1) lowerSpline.emplace(nCells, p - 1);
    auto lowerValues = [&] (amrex::Real xi)
    {
        if (lowerSpline) return all_values(*lowerSpline, xi).first;
        std::vector<amrex::Real> indicator(nD, 0.0);
        indicator[std::min(static_cast<int>(xi * nCells), nCells - 1)] = 1.0;
        return indicator;
    };
    std::vector<amrex::Real> lowerIntegral(nD);
    for (int j = 0; j < nD; ++j)
    {
        auto lowerJ = [&] (amrex::Real x) { return lowerValues(x)[j]; };
        lowerIntegral[j] = static_cast<amrex::Real>(integrate(lowerJ, nCells, p));
    }
    for (amrex::Real xi : sample_points(nCells))
    {
        std::vector<amrex::Real> const valuesD{all_values(spline, xi).second};
        std::vector<amrex::Real> const lower{lowerValues(xi)};
        for (int j = 0; j < nD; ++j)
        {
            amrex::Real const ref{lower[j] / lowerIntegral[j]};
            EXPECT_NEAR(valuesD[j], ref, 1e-13 * std::max(1.0, ref))
                << "D_" << j << "(" << xi << ")";
        }
    }
}

/* (I^N)_{ki} = N_i(zeta_k) and (H^D)_{kj} = int_{zeta_k}^{zeta_{k+1}} D_j for the evaluated basis
 * (exact quadrature), both with half-bandwidth p - 1 (solve_lu applies the factors with p - 1) */
void projection_matrices (SplineComplex1D const& spline)
{
    int const p{spline.degree()};
    int const nCells{spline.n_cells()};
    std::vector<amrex::Real> const& zeta{spline.greville()};
    BandedMatrix const& collocation{spline.collocation()};
    BandedMatrix const& histopolation{spline.histopolation()};
    EXPECT_EQ(collocation.half_bandwidth(), p - 1);
    EXPECT_EQ(histopolation.half_bandwidth(), p - 1);
    for (int k = 0; k < spline.size_n(); ++k)
    {
        std::vector<amrex::Real> const valuesN{all_values(spline, zeta[k]).first};
        for (int i = 0; i < spline.size_n(); ++i)
        {
            EXPECT_NEAR(collocation(k, i), valuesN[i], 1e-15) << "I^N(" << k << ", " << i << ")";
        }
    }
    for (int j = 0; j < spline.size_d(); ++j)
    {
        auto dj = [&] (amrex::Real x) { return all_values(spline, x).second[j]; };
        for (int k = 0; k < spline.size_d(); ++k)
        {
            amrex::Real const ref{
                static_cast<amrex::Real>(integrate(dj, nCells, p, zeta[k], zeta[k + 1]))};
            EXPECT_NEAR(histopolation(k, j), ref, 1e-14) << "H^D(" << k << ", " << j << ")";
        }
    }
}

//! d Pi^0 f = Pi^1 f' with exact histopolation data int_{zeta_k}^{zeta_{k+1}} f' = d f(zeta)
void projectors_commute_with_derivative (SplineComplex1D const& spline)
{
    auto f = [] (amrex::Real xi) { return std::sin(2.0 * M_PI * xi) + xi * xi; };
    std::vector<amrex::Real> pointValues(spline.size_n());
    for (int k = 0; k < spline.size_n(); ++k) pointValues[k] = f(spline.greville()[k]);
    std::vector<amrex::Real> pi0{pointValues};
    solve_lu(spline, spline.collocation_factor(), pi0);
    std::vector<amrex::Real> const dPi0{difference(pi0)};
    std::vector<amrex::Real> pi1{difference(pointValues)};
    solve_lu(spline, spline.histopolation_factor(), pi1);
    EXPECT_LE(max_abs_diff(dPi0, pi1), 1e-13 * std::max(1.0, max_abs(dPi0)));
}

void check_mass_matrix (BandedMatrix const& mass,
                        std::vector<std::vector<amrex::Real>> const& reference,
                        int halfBandwidth,
                        std::string const& label)
{
    int const n{mass.size()};
    ASSERT_EQ(mass.half_bandwidth(), halfBandwidth) << label;
    amrex::Real refMax{0.0};
    for (auto const& row : reference)
    {
        for (amrex::Real v : row) refMax = std::max(refMax, std::abs(v));
    }
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            EXPECT_EQ(mass(i, j), mass(j, i)) << label << " not symmetric at " << i << "," << j;
            EXPECT_NEAR(mass(i, j), reference[i][j], 1e-14 * refMax)
                << label << " entry " << i << "," << j;
            if (std::abs(i - j) == halfBandwidth)
            {
                EXPECT_GT(mass(i, j), 0.0) << label << ": band edge is zero";
            }
        }
    }
}

/* Reference mass matrix: the evaluated basis, 20 Gauss points on each of nSub equal sub-intervals
 * per knot interval, accumulated in long double. For w = 1/x at the closest allowed offset, nSub =
 * 30 keeps every sub-interval at least 30 of its lengths away from x = 0. */
std::vector<std::vector<amrex::Real>> reference_mass (SplineComplex1D const& spline,
                                                      SplineType splineType,
                                                      MassWeight const& weight,
                                                      int nSub = 1)
{
    int const nCells{spline.n_cells()};
    int const n{splineType == SplineType::N ? spline.size_n() : spline.size_d()};
    auto const [nodes, weights] = Gempic::gauss_legendre(0.0, 1.0, 20);
    amrex::Real const h{1.0 / (nCells * nSub)};
    std::vector<std::vector<long double>> entries(n, std::vector<long double>(n, 0.0L));
    for (int sub = 0; sub < nCells * nSub; ++sub)
    {
        for (std::size_t q = 0; q < nodes.size(); ++q)
        {
            amrex::Real const xi{sub * h + h * nodes[q]};
            auto const [valuesN, valuesD] = all_values(spline, xi);
            std::vector<amrex::Real> const& basis{splineType == SplineType::N ? valuesN : valuesD};
            long double const factor{static_cast<long double>(h * weights[q] * weight(xi))};
            for (int i = 0; i < n; ++i)
            {
                for (int j = 0; j < n; ++j) entries[i][j] += factor * basis[i] * basis[j];
            }
        }
    }
    std::vector<std::vector<amrex::Real>> result(n, std::vector<amrex::Real>(n));
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j) result[i][j] = static_cast<amrex::Real>(entries[i][j]);
    }
    return result;
}

/* w = 1, w = x (offset 0.5) and w = 1/x at the closest allowed offset 1 / N_el, where a = b - a on
 * the first knot interval gives the slowest convergence of the Gauss quadrature */
void mass_matrices (SplineComplex1D const& spline)
{
    int const p{spline.degree()};
    int const nCells{spline.n_cells()};
    struct MassCase
    {
        MassWeight m_weight;
        int m_nSub;
        std::string m_label;
    };
    for (MassCase const& c : {MassCase{{0, 0.0}, 1, "w=1"}, MassCase{{1, 0.5}, 1, "w=x"},
                              MassCase{{-1, 1.0 / nCells}, 30, "w=1/x at the limit"}})
    {
        check_mass_matrix(spline.mass_n(c.m_weight),
                          reference_mass(spline, SplineType::N, c.m_weight, c.m_nSub), p,
                          "M^N[" + c.m_label + "]");
        check_mass_matrix(spline.mass_d(c.m_weight),
                          reference_mass(spline, SplineType::D, c.m_weight, c.m_nSub), p - 1,
                          "M^D[" + c.m_label + "]");
    }

    // Closer to the axis: an error
    MassWeight const tooClose{-1, 0.5 / nCells};
    EXPECT_THROW(static_cast<void>(spline.mass_n(tooClose)), std::runtime_error);
    EXPECT_THROW(static_cast<void>(spline.mass_d(tooClose)), std::runtime_error);
}

TEST(BrokenFEECSpline1D, Basis)
{
    for_each_case(
        [] (SplineComplex1D const& spline)
        {
            basis_properties(spline);
            integral_relation(spline);
            degree_link(spline);
        });
}

TEST(BrokenFEECSpline1D, Projectors)
{
    for_each_case(
        [] (SplineComplex1D const& spline)
        {
            projection_matrices(spline);
            projectors_commute_with_derivative(spline);
        });
}

TEST(BrokenFEECSpline1D, MassMatrices)
{
    for_each_case([] (SplineComplex1D const& spline) { mass_matrices(spline); });
}

TEST(BrokenFEECSpline1D, DegreeDispatch)
{
    // Every compiled degree set reaches its StaticDegrees, other sets are an error
    for (SplineDegrees const& degrees : compiledDegrees)
    {
        SplineDegrees reached{};
        Impl::dispatch_degrees(degrees, [&]<typename Degrees>() { reached = Degrees::s_value; });
        EXPECT_EQ(reached, degrees);
    }
    SplineDegrees unsupported{};
    unsupported.fill(maxFEECSplineDegree + 1);
    int calls{0};
    EXPECT_THROW(Impl::dispatch_degrees(unsupported, [&]<typename>() { ++calls; }),
                 std::runtime_error);

    // One direction (host setup): every degree in [1, maxFEECSplineDegree]
    for (int p = 1; p <= maxFEECSplineDegree; ++p)
    {
        int reached{0};
        Impl::dispatch_degree(p, [&]<int q>() { reached = q; });
        EXPECT_EQ(reached, p);
    }
    EXPECT_THROW(Impl::dispatch_degree(0, [&]<int>() { ++calls; }), std::runtime_error);
    EXPECT_THROW(Impl::dispatch_degree(maxFEECSplineDegree + 1, [&]<int>() { ++calls; }),
                 std::runtime_error);
    EXPECT_EQ(calls, 0);
}

TEST(BrokenFEECSpline1D, StabilityWithoutPivoting)
{
    /* Banded LU without pivoting is used for I^N and H^D. I^N is totally positive (de Boor), so
     * this is stable; for H^D it is checked here for all degrees, N_el <= 16 (clamped ends) and
     * N_el up to 128, against a pivoted dense solve. */
    std::vector<int> nCells;
    for (int n = 1; n <= 16; ++n) nCells.push_back(n);
    nCells.insert(nCells.end(), {32, 64, 128});
    for (int p = 1; p <= maxFEECSplineDegree; ++p)
    {
        for (int n : nCells)
        {
            SplineComplex1D const spline{n, p};
            for (bool isH : {false, true})
            {
                BandedMatrix const& a{isH ? spline.histopolation() : spline.collocation()};
                std::vector<amrex::Real> const b{random_vector(a.size(), 0)};
                std::vector<amrex::Real> ref;
                Gempic::solve_system_gj(ref, a.dense(), b);
                std::vector<amrex::Real> x{b};
                solve_lu(spline, isH ? spline.histopolation_factor() : spline.collocation_factor(),
                         x);
                EXPECT_LE(max_abs_diff(x, ref), 1e-13 * max_abs(ref))
                    << (isH ? "H^D" : "I^N") << " p = " << p << " N_el = " << n;
            }
        }
    }
}

} // namespace
