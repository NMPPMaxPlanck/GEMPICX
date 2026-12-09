/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <cmath>
#include <memory>

#include <gtest/gtest.h>

#include <AMReX_MultiFab.H>
#include <AMReX_Random.H>

#include "GEMPIC_BrokenFEECDerivatives.H"
#include "GEMPIC_BrokenFEECSpaces.H"
#include "GEMPIC_BrokenFEECTestUtils.H"

/* Tests of the BrokenFEEC derivatives by their properties: the complex property and the duality
 * with the dual operators -D^T, C^T, -G^T. Integer data, so all results are exact. The primal
 * operators on analytic functions: the commuting diagram in BrokenFEECProjection_test. */

namespace
{
using namespace Gempic::BrokenFEEC;
using namespace Gempic::Test::Utils;

//! Random integers in [-9, 9], independent for every copy of an interface DOF
template <typename Field>
void fill_random_integers (Field& field)
{
    for (int fieldDir = 0; fieldDir < Field::s_nDirections; ++fieldDir)
    {
        for (amrex::MFIter mfi(field.multi_fab(fieldDir)); mfi.isValid(); ++mfi)
        {
            amrex::Array4<amrex::Real> const values{field.multi_fab(fieldDir).array(mfi)};
            amrex::ParallelForRNG(
                mfi.validbox(),
                [=] AMREX_GPU_DEVICE(int i, int j, int k, amrex::RandomEngine const& gen) noexcept
                { values(i, j, k) = std::floor(19.0 * amrex::Random(gen)) - 9.0; });
        }
    }
}

/* curl grad = 0 and div curl = 0; for the dual operators this follows with the duality below */
TEST(BrokenFEECDerivatives, ComplexProperty)
{
    for (SpaceParameters const& parameters : broken_feec_test_spaces())
    {
        SCOPED_TRACE(broken_feec_case_name(parameters));
        auto const spaces{std::make_shared<BrokenFEECSpaces const>(parameters)};
        PrimalZeroForm phi{spaces->create<PrimalZeroForm>()};
        PrimalOneForm e{spaces->create<PrimalOneForm>()};
        PrimalTwoForm b{spaces->create<PrimalTwoForm>()};
        PrimalThreeForm rho{spaces->create<PrimalThreeForm>()};
        fill_random_integers(phi);
        grad(e, phi);
        curl(b, e);
        EXPECT_EQ(norm(b), 0.0);
        fill_random_integers(e);
        curl(b, e);
        div(rho, b);
        EXPECT_EQ(norm(rho), 0.0);
    }
}

/* The dual operators are the transposes -D^T, C^T, -G^T (discrete integration by parts, the
 * broken dot product sums over every copy of an interface DOF) */
TEST(BrokenFEECDerivatives, Duality)
{
    for (SpaceParameters const& parameters : broken_feec_test_spaces())
    {
        SCOPED_TRACE(broken_feec_case_name(parameters));
        auto const spaces{std::make_shared<BrokenFEECSpaces const>(parameters)};
        PrimalZeroForm phi{spaces->create<PrimalZeroForm>()};
        PrimalOneForm e{spaces->create<PrimalOneForm>()};
        PrimalTwoForm b{spaces->create<PrimalTwoForm>()};
        PrimalThreeForm rho{spaces->create<PrimalThreeForm>()};
        DualZeroForm psi{spaces->create<DualZeroForm>()};
        DualOneForm h{spaces->create<DualOneForm>()};
        DualTwoForm d{spaces->create<DualTwoForm>()};
        DualThreeForm sigma{spaces->create<DualThreeForm>()};

        fill_random_integers(phi);
        fill_random_integers(d);
        grad(e, phi);
        div(sigma, d);
        EXPECT_EQ(dot_product(e, d), -dot_product(phi, sigma));

        fill_random_integers(e);
        fill_random_integers(h);
        curl(b, e);
        curl(d, h);
        EXPECT_EQ(dot_product(b, h), dot_product(e, d));

        fill_random_integers(b);
        fill_random_integers(psi);
        div(rho, b);
        grad(h, psi);
        EXPECT_EQ(dot_product(rho, psi), -dot_product(b, h));
    }
}
} // namespace
