/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <array>
#include <span>

#include <AMReX_MultiFab.H>

#include "GEMPIC_BandedMatrix.H"
#include "GEMPIC_BrokenFEECDegrees.H"
#include "GEMPIC_BrokenFEECHelpers.H"
#include "GEMPIC_BrokenFEECProjection.H"

namespace Gempic::BrokenFEEC::Impl
{
namespace
{
//! x = A^{-1} x with the LU factors @p lu of A on every line in direction @p dir of every box of
//! @p mf; a function of its own because nvcc allows no device lambda inside the dispatch_degree
//! lambda
template <int halfBandwidth>
void solve_lines (amrex::MultiFab& mf, int dir, BandedLUView const& lu)
{
    for_each_line(mf, dir,
                  [=] AMREX_GPU_DEVICE(int, std::span<amrex::Real> line, int stride) noexcept
                  { lu.apply<halfBandwidth>(line, stride); });
}

//! The N- or D-splines of one direction that are nonzero at a point: m_values[r] is that of index
//! m_first + r, r < m_count
struct Basis1DValues
{
    std::array<amrex::Real, maxFEECSplineDegree + 1> m_values{};
    int m_first{0};
    int m_count{0};
};

template <int p>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Basis1DValues basis_values (int nCells,
                                                                     SplineType splineType,
                                                                     amrex::Real xi)
{
    typename SplineBasis1D<p>::NValues valuesN{};
    typename SplineBasis1D<p>::DValues valuesD{};
    Basis1DValues result{};
    result.m_first = SplineBasis1D<p>{nCells}.evaluate(valuesN, valuesD, xi);
    result.m_count = splineType == SplineType::N ? p + 1 : p;
    for (int r = 0; r < result.m_count; ++r)
    {
        result.m_values[r] = splineType == SplineType::N ? valuesN[r] : valuesD[r];
    }
    return result;
}

template <typename Degrees>
void evaluate_direction (amrex::MultiFab& out,
                         amrex::MultiFab const& mf,
                         BrokenFEECSpaces const& spaces,
                         int dofSpace,
                         int fieldDir,
                         int outComp)
{
    std::array<SplineType, AMREX_SPACEDIM> splineTypes{};
    std::array<int, AMREX_SPACEDIM> nCells{};
    // The D-directions hold integrals in physical length (see integrate)
    amrex::Real scale{1.0};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        splineTypes[dir] = spline_type(dofSpace, fieldDir, dir);
        nCells[dir] = spaces.n_cells(dir);
        if (splineTypes[dir] == SplineType::D)
        {
            scale /= spaces.patch_length(dir);
        }
    }
    // The frame value u_c eta_c: divided by r where eta_c = 1 / r
    bool const divideByR{scale_by_r(spaces, dofSpace, fieldDir)};
    amrex::Real const rLo{spaces.parameters().m_domainLo[0]};
    amrex::Real const rLength{spaces.patch_length(0)};
    // One launch over all boxes: box b of out is patch b refined by its length, box b of mf holds
    // the coefficients of patch b; no ghost cells
    auto const allCoefficients{mf.const_arrays()};
    auto const allValues{out.arrays()};
    amrex::ParallelFor(
        out,
        [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
        {
            amrex::Array4<amrex::Real const> const coefficients{allCoefficients[box]};
            amrex::Array4<amrex::Real> const values{allValues[box]};
            amrex::Box const outBox{values};
            amrex::IntVect const outLo{amrex::lbound_iv(outBox)};
            amrex::IntVect const nPoints{outBox.length()};
            amrex::IntVect const fieldLo{amrex::lbound_iv(amrex::Box{coefficients})};
            amrex::IntVect const iv{AMREX_D_DECL(i, j, k)};
            auto xi = [&] (int dir) { return (iv[dir] - outLo[dir] + 0.5) / nPoints[dir]; };
            std::array<Basis1DValues, AMREX_SPACEDIM> basis{};
            AMREX_D_TERM(
                basis[0] = basis_values<Degrees::s_value[0]>(nCells[0], splineTypes[0], xi(0));
                , basis[1] = basis_values<Degrees::s_value[1]>(nCells[1], splineTypes[1], xi(1));
                , basis[2] = basis_values<Degrees::s_value[2]>(nCells[2], splineTypes[2], xi(2));)
            amrex::Real sum{0.0};
            GEMPIC_D_LOOP_BEGIN(for (int r0 = 0; r0 < basis[0].m_count; ++r0),
                                for (int r1 = 0; r1 < basis[1].m_count; ++r1),
                                for (int r2 = 0; r2 < basis[2].m_count; ++r2))
                amrex::IntVect const index{AMREX_D_DECL(fieldLo[0] + basis[0].m_first + r0,
                                                        fieldLo[1] + basis[1].m_first + r1,
                                                        fieldLo[2] + basis[2].m_first + r2)};
                sum += coefficients(index) * GEMPIC_D_MULT(basis[0].m_values[r0],
                                                           basis[1].m_values[r1],
                                                           basis[2].m_values[r2]);
            GEMPIC_D_LOOP_END
            amrex::Real const value{scale * sum};
            if (divideByR)
            {
                int const patchR{outLo[0] / nPoints[0]};
                values(iv, outComp) = value / (rLo + (patchR + xi(0)) * rLength);
            }
            else
            {
                values(iv, outComp) = value;
            }
        });
}
} // namespace

void solve (amrex::MultiFab& mf, BrokenFEECSpaces const& spaces, int dofSpace, int fieldDir)
{
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        SplineComplex1D const& spline{spaces.spline(dir)};
        BandedLUView const lu{spline_type(dofSpace, fieldDir, dir) == SplineType::N
                                  ? spline.collocation_factor().device_view()
                                  : spline.histopolation_factor().device_view()};
        // I^N and H^D have half-bandwidth p - 1
        dispatch_degree(spline.degree(), [&]<int p>() { solve_lines<p - 1>(mf, dir, lu); });
    }
}

void evaluate_at_cell_centers (amrex::MultiFab& out,
                               amrex::MultiFab const& mf,
                               BrokenFEECSpaces const& spaces,
                               int dofSpace,
                               int fieldDir,
                               int outComp)
{
    // The size check comes first so that box 0 exists
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
        out.size() == spaces.patch_array().size() &&
            out.boxArray() == amrex::refine(spaces.patch_array(), out.box(0).length()) &&
            out.DistributionMap() == spaces.distribution_mapping(),
        "BrokenFEEC::evaluate_at_cell_centers: out must live on the patch array refined by a fixed "
        "number of points per direction, with the distribution mapping of the spaces");
    dispatch_degrees(
        spaces.parameters().m_degree, [&]<typename Degrees>()
        { evaluate_direction<Degrees>(out, mf, spaces, dofSpace, fieldDir, outComp); });
}
} // namespace Gempic::BrokenFEEC::Impl
