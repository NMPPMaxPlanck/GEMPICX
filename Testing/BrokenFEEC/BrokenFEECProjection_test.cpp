/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <array>
#include <memory>
#include <string>

#include <gtest/gtest.h>

#include <AMReX_MultiFab.H>

#include "GEMPIC_BrokenFEECDegrees.H"
#include "GEMPIC_BrokenFEECDerivatives.H"
#include "GEMPIC_BrokenFEECProjection.H"
#include "GEMPIC_BrokenFEECSpaces.H"
#include "GEMPIC_BrokenFEECTestUtils.H"

/* Tests of the BrokenFEEC projection Pi in Cartesian and cylindrical coordinates: reproduction of
 * the polynomials in the spaces (with evaluate_at_cell_centers) and the commuting diagram with the
 * derivatives. */

namespace
{
using namespace Gempic::BrokenFEEC;
using namespace Gempic::Test::Utils;

//! Frame values of f at the cell centres of @p out, computed independently of
//! evaluate_at_cell_centers
void fill_at_cell_centers (amrex::MultiFab& out,
                           BrokenFEECSpaces const& spaces,
                           MonomialForm const& f,
                           int nDirections,
                           amrex::IntVect const& pointsPerPatch)
{
    Point lo{};
    Point length{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        lo[dir] = spaces.parameters().m_domainLo[dir];
        length[dir] = spaces.patch_length(dir);
    }
    for (amrex::MFIter mfi{out}; mfi.isValid(); ++mfi)
    {
        amrex::Box const box{mfi.validbox()};
        amrex::IntVect const boxLo{box.smallEnd()};
        amrex::IntVect const patch{spaces.patch_index(mfi.index())};
        amrex::Array4<amrex::Real> const values{out.array(mfi)};
        amrex::ParallelFor(box,
                           [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept
                           {
                               amrex::IntVect const iv{AMREX_D_DECL(i, j, k)};
                               Point x{};
                               for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
                               {
                                   x[dir] = lo[dir] + (patch[dir] + (iv[dir] - boxLo[dir] + 0.5) /
                                                                        pointsPerPatch[dir]) *
                                                          length[dir];
                               }
                               for (int fieldDir = 0; fieldDir < nDirections; ++fieldDir)
                               {
                                   values(iv, fieldDir) = f.frame_value(fieldDir, x);
                               }
                           });
    }
}

template <typename Field>
void check_reproduction (BrokenFEECSpaces const& spaces)
{
    constexpr int dofSpace{Impl::dof_space(Field::s_sequence, Field::s_form)};
    SCOPED_TRACE("V^" + std::to_string(dofSpace));
    // Origin before the domain start, so u_c / r is no polynomial: a missing factor r fails
    Point origin{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        origin[dir] = spaces.parameters().m_domainLo[dir] - 0.5;
    }
    MonomialForm const f{space_form(spaces.parameters(), dofSpace, origin)};
    Field u{spaces.create<Field>()};
    project(u, f);

    // Different points per direction; output from component 1 on to test outComp (for writing
    // several fields into one MultiFab): component 0 stays untouched
    amrex::IntVect const pointsPerPatch{AMREX_D_DECL(3, 2, 4)};
    amrex::BoxArray const grid{amrex::refine(spaces.patch_array(), pointsPerPatch)};
    amrex::MultiFab values{grid, spaces.distribution_mapping(), 1 + Field::s_nDirections,
                           /*ngrow=*/0};
    amrex::MultiFab expected{grid, spaces.distribution_mapping(), Field::s_nDirections,
                             /*ngrow=*/0};
    values.setVal(7.0);
    evaluate_at_cell_centers(values, u, /*outComp=*/1);
    fill_at_cell_centers(expected, spaces, f, Field::s_nDirections, pointsPerPatch);
    EXPECT_EQ(values.min(0), 7.0);
    EXPECT_EQ(values.max(0), 7.0);
    amrex::MultiFab::Subtract(values, expected, /*srccomp=*/0, /*dstcomp=*/1, Field::s_nDirections,
                              /*nghost=*/0);
    for (int fieldDir = 0; fieldDir < Field::s_nDirections; ++fieldDir)
    {
        EXPECT_GT(expected.norm0(fieldDir), 0.0);
        EXPECT_LE(values.norm0(1 + fieldDir), 1e-12 * expected.norm0(fieldDir))
            << "field direction " << fieldDir;
    }
}

/* Pi reproduces V^l and evaluate_at_cell_centers gives its values, to round-off; with every
 * compiled degree set, since evaluation dispatches on the degrees. */
TEST(BrokenFEECProjection, Reproduction)
{
    for (SpaceParameters testCase : broken_feec_test_spaces())
    {
        for (SplineDegrees const& degrees : compiledDegrees)
        {
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
            {
                testCase.m_degree[dir] = degrees[dir];
            }
            for (SpaceParameters const& parameters : with_coordinates(testCase))
            {
                SCOPED_TRACE(broken_feec_case_name(parameters) + coordinates_name(parameters));
                auto const spaces{std::make_shared<BrokenFEECSpaces const>(parameters)};
                check_reproduction<PrimalZeroForm>(*spaces);
                check_reproduction<PrimalOneForm>(*spaces);
                check_reproduction<PrimalTwoForm>(*spaces);
                check_reproduction<PrimalThreeForm>(*spaces);
            }
        }
    }
}

/* G Pi^0 = Pi^1 grad, C Pi^1 = Pi^2 curl, D Pi^2 = Pi^3 div for u of degree p + 1 (not in the
 * spaces); in form values d is the partial derivative. p + 1 <= 2p + 1: the Gauss rule is exact
 * and the diagram commutes to round-off. curl and div on u e_fieldDir for each field
 * direction (they are linear). */
TEST(BrokenFEECProjection, CommutingDiagram)
{
    for (SpaceParameters const& testCase : broken_feec_test_spaces())
    {
        for (SpaceParameters const& parameters : with_coordinates(testCase))
        {
            SCOPED_TRACE(broken_feec_case_name(parameters) + coordinates_name(parameters));
            auto const spaces{std::make_shared<BrokenFEECSpaces const>(parameters)};
            Monomial u{1.0};
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
            {
                u.m_origin[dir] = parameters.m_domainLo[dir] - 0.5;
                u.m_exponents[dir] = parameters.m_degree[dir] + 1;
            }
            Monomial const minusU{-u.m_coefficient, u.m_origin, u.m_exponents};
            PrimalZeroForm phi{spaces->create<PrimalZeroForm>()};
            PrimalOneForm e{spaces->create<PrimalOneForm>()};
            PrimalOneForm expectedE{spaces->create<PrimalOneForm>()};
            PrimalTwoForm b{spaces->create<PrimalTwoForm>()};
            PrimalTwoForm expectedB{spaces->create<PrimalTwoForm>()};
            PrimalThreeForm rho{spaces->create<PrimalThreeForm>()};
            PrimalThreeForm expectedRho{spaces->create<PrimalThreeForm>()};

            project(phi, MonomialForm{0, parameters.m_coordinates, {u}});
            grad(e, phi);
            project(expectedE, MonomialForm{1,
                                            parameters.m_coordinates,
                                            {u.derivative(0), u.derivative(1), u.derivative(2)}});
            expect_close(e, expectedE, 1e-12);

            for (int fieldDir = 0; fieldDir < 3; ++fieldDir)
            {
                SCOPED_TRACE("u e_" + std::to_string(fieldDir));
                int const next{(fieldDir + 1) % 3};
                int const previous{(fieldDir + 2) % 3};
                std::array<Monomial, 3> v{};
                v[fieldDir] = u;
                // (curl u e_fieldDir)_next = d_previous u, (curl u e_fieldDir)_previous = -d_next
                // u; zero in 1D for fieldDir = 0
                if (AMREX_SPACEDIM > 1 || fieldDir > 0)
                {
                    std::array<Monomial, 3> curlV{};
                    curlV[next] = u.derivative(previous);
                    curlV[previous] = minusU.derivative(next);
                    project(e, MonomialForm{1, parameters.m_coordinates, v});
                    curl(b, e);
                    project(expectedB, MonomialForm{2, parameters.m_coordinates, curlV});
                    expect_close(b, expectedB, 1e-12);
                }
                // div u e_fieldDir = d_fieldDir u; zero in the inactive directions
                if (fieldDir < AMREX_SPACEDIM)
                {
                    project(b, MonomialForm{2, parameters.m_coordinates, v});
                    div(rho, b);
                    project(expectedRho,
                            MonomialForm{3, parameters.m_coordinates, {u.derivative(fieldDir)}});
                    expect_close(rho, expectedRho, 1e-12);
                }
            }
        }
    }
}
} // namespace
