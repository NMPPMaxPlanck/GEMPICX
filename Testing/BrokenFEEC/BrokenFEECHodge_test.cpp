/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <cmath>
#include <memory>
#include <string>

#include <gtest/gtest.h>

#include "GEMPIC_BrokenFEECHodge.H"
#include "GEMPIC_BrokenFEECProjection.H"
#include "GEMPIC_BrokenFEECSpaces.H"
#include "GEMPIC_BrokenFEECTestUtils.H"

/* Tests of the BrokenFEEC Hodge operator (mass matrices) in Cartesian and cylindrical coordinates:
 * the inner products of projected polynomials and the inverse. */

namespace
{
using namespace Gempic::BrokenFEEC;
using namespace Gempic::Test::Utils;

//! int_lo^hi x^k dx
amrex::Real monomial_integral (amrex::Real lo, amrex::Real hi, int k)
{
    return k == -1 ? std::log(hi / lo) : (std::pow(hi, k + 1) - std::pow(lo, k + 1)) / (k + 1);
}

//! sum_c int F_c G_c J dx = sum_c int u_c v_c eta_c^2 J dx, with eta_c^2 J = r or 1/r in
//! cylindrical coordinates
amrex::Real inner_product (SpaceParameters const& parameters,
                           MonomialForm const& f,
                           MonomialForm const& g,
                           int nDirections)
{
    bool const cylindrical{parameters.m_coordinates == Coordinates::Cylindrical};
    amrex::Real sum{0.0};
    for (int fieldDir = 0; fieldDir < nDirections; ++fieldDir)
    {
        Monomial const& u{f.m_formValues[fieldDir]};
        Monomial const& v{g.m_formValues[fieldDir]};
        amrex::Real product{u.m_coefficient * v.m_coefficient};
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            int exponent{u.m_exponents[dir] + v.m_exponents[dir]};
            if (dir == 0 && cylindrical)
            {
                exponent += frame_factor_is_inverse_r(f.m_dofSpace, fieldDir) ? -1 : 1;
            }
            product *=
                monomial_integral(parameters.m_domainLo[dir], parameters.m_domainHi[dir], exponent);
        }
        sum += product;
    }
    return sum;
}

/* (Pi f, M_l Pi f) = int f . f J for f in V^l, and M_l^{-1} M_l x = x. M_l is assembled exactly
 * symmetric, so the quadratic form determines the bilinear form. */
template <typename Primal>
void check (BrokenFEECSpaces const& spaces)
{
    constexpr int dofSpace{Impl::dof_space(Primal::s_sequence, Primal::s_form)};
    SCOPED_TRACE("M_" + std::to_string(dofSpace));
    MonomialForm const f{space_form(spaces.parameters(), dofSpace)};
    Primal x{spaces.create<Primal>()};
    Primal y{spaces.create<Primal>()};
    DualOf<Primal> my{spaces.create<DualOf<Primal>>()};
    project(x, f);
    hodge(my, x);
    amrex::Real const expected{inner_product(spaces.parameters(), f, f, Primal::s_nDirections)};
    EXPECT_NEAR(dot_product(x, my), expected, 1e-14 * std::abs(expected));

    fill_random(x);
    hodge(my, x);
    hodge(y, my);
    // error grows with the condition number of the Kronecker product
    expect_close(y, x, 1e-11);
}

TEST(BrokenFEECHodge, InnerProductAndInverse)
{
    for (SpaceParameters const& testCase : broken_feec_test_spaces())
    {
        for (SpaceParameters const& parameters : with_coordinates(testCase))
        {
            SCOPED_TRACE(broken_feec_case_name(parameters) + coordinates_name(parameters));
            auto const spaces{std::make_shared<BrokenFEECSpaces const>(parameters)};
            check<PrimalZeroForm>(*spaces);
            check<PrimalOneForm>(*spaces);
            check<PrimalTwoForm>(*spaces);
            check<PrimalThreeForm>(*spaces);
        }
    }
}
} // namespace
