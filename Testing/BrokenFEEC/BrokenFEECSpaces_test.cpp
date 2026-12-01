/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <AMReX_MultiFab.H>

#include "GEMPIC_BrokenFEECSpaces.H"
#include "GEMPIC_BrokenFEECSpline1D.H"
#include "GEMPIC_BrokenFEECTestUtils.H"
#include "GEMPIC_Parameters.H"

/* Tests of the BrokenFEEC spaces and fields: the layouts of the eight field types, parameter
 * reading, the accepted type combinations and the vector-space operations. */

namespace
{
using namespace Gempic::BrokenFEEC;
using namespace Gempic::Test::Utils;

/* Every field direction of the eight field types has one box per patch, with one index per basis
 * function of the 1D splines of the spaces (spline(dir)) in each grid direction, placed at its
 * patch so that neighbouring N boxes share the interface node. The period is the extent of the
 * index space.
 */
TEST(BrokenFEECSpaces, FieldLayouts)
{
    for (SpaceParameters const& parameters : broken_feec_test_spaces())
    {
        SCOPED_TRACE(broken_feec_case_name(parameters));
        auto const spaces{std::make_shared<BrokenFEECSpaces const>(parameters)};
        long nPatches{1};
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            EXPECT_EQ(spaces->spline(dir).n_cells(), parameters.m_nCells[dir]);
            EXPECT_EQ(spaces->spline(dir).degree(), parameters.m_degree[dir]);
            nPatches *= parameters.m_nPatches[dir];
            int const extent{spaces->box_array().minimalBox().length(dir)};
            EXPECT_EQ(spaces->periodicity().intVect()[dir],
                      parameters.m_isPeriodic[dir] ? extent : 0);
        }

        for_all_broken_feec_forms(
            *spaces,
            [&]<typename Field>(Field const& field, std::string const& name)
            {
                SCOPED_TRACE(name);
                for (int fieldDir = 0; fieldDir < Field::s_nDirections; ++fieldDir)
                {
                    amrex::MultiFab const& mf{field.multi_fab(fieldDir)};
                    // Box i of every field is patch i on the same process
                    EXPECT_EQ(mf.DistributionMap(), spaces->distribution_mapping());
                    ASSERT_EQ(mf.boxArray().size(), nPatches);
                    for (int i = 0; i < mf.boxArray().size(); ++i)
                    {
                        amrex::Box const box{mf.boxArray()[i]};
                        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
                        {
                            SplineType const splineType{Field::spline_type(fieldDir, dir)};
                            int const nBasis{splineType == SplineType::N
                                                 ? spaces->spline(dir).size_n()
                                                 : spaces->spline(dir).size_d()};
                            EXPECT_EQ(spaces->n_basis(splineType, dir), nBasis);
                            EXPECT_EQ(box.length(dir), nBasis);
                            EXPECT_EQ(box.smallEnd(dir),
                                      spaces->patch_index(i)[dir] * spaces->spline(dir).size_d());
                        }
                    }
                }
            });
    }
}

/* The same input (three values per key) works in 1D, 2D and 3D */
TEST(BrokenFEECSpaces, ReadParameters)
{
    Gempic::Io::Parameters::reset();
    Gempic::Io::Parameters params;
    std::vector<int> const nPatches{2, 3, 1};
    params.set("BrokenFEEC.nPatches", nPatches);
    std::vector<int> const nCells{5, 4, 3};
    params.set("BrokenFEEC.nCells", nCells);
    std::vector<int> const degree{3, 2, 1};
    params.set("BrokenFEEC.splineDegree", degree);
    std::vector<amrex::Real> const lo{0.5, -1.0, 0.0};
    params.set("ComputationalDomain.domainLo", lo);
    // (r, z, phi) with a periodic phi of length 2 pi / 2
    std::vector<amrex::Real> const hi{1.5, 1.0, M_PI};
    params.set("ComputationalDomain.domainHi", hi);
    std::vector<int> const periodic{0, 1, 1};
    params.set("ComputationalDomain.isPeriodic", periodic);
    params.set("BrokenFEEC.coordinates", std::string{"Cylindrical"});
    auto const spaces{std::make_shared<BrokenFEECSpaces const>(params)};
    SpaceParameters const& read{spaces->parameters()};
    EXPECT_EQ(spaces->coordinates(), Coordinates::Cylindrical);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        EXPECT_EQ(read.m_nPatches[dir], nPatches[dir]);
        EXPECT_EQ(read.m_nCells[dir], nCells[dir]);
        EXPECT_EQ(read.m_degree[dir], degree[dir]);
        EXPECT_EQ(read.m_domainLo[dir], lo[dir]);
        EXPECT_EQ(read.m_domainHi[dir], hi[dir]);
        EXPECT_EQ(read.m_isPeriodic[dir], periodic[dir]);
        EXPECT_DOUBLE_EQ(spaces->patch_length(dir), (hi[dir] - lo[dir]) / nPatches[dir]);
    }
}
// Equal types and dual partners (PrimalForm<l>, DualForm<3-l>) combine, other BrokenFEEC types not
static_assert(SameLayout<PrimalOneForm, PrimalOneForm> && SameLayout<DualTwoForm, PrimalOneForm>);
static_assert(!SameLayout<PrimalTwoForm, PrimalOneForm> && !SameLayout<DualOneForm, PrimalOneForm>);

/* The operations on a field and its dual partner, with exact results (scaling by 2 and 0.5 and
 * x - x have no round-off); dot_product(1, 1) counts every copy of an interface DOF */
TEST(BrokenFEECSpaces, LinearOperations)
{
    auto const spaces{std::make_shared<BrokenFEECSpaces const>(broken_feec_test_spaces()[1])};
    PrimalOneForm x{spaces->create<PrimalOneForm>()};
    // The fields share the spaces they were created from
    EXPECT_EQ(&x.spaces(), spaces.get());
    EXPECT_EQ(&create_like(x).spaces(), spaces.get());
    fill_random(x);
    ASSERT_GT(norm(x), 0.0);

    DualTwoForm y{spaces->create<DualTwoForm>()};
    copy(y, x);
    y += x;
    y *= 0.5;
    y -= x;
    EXPECT_EQ(norm(y), 0.0);

    EXPECT_EQ(create_like(x).label(), "");
    PrimalOneForm z{create_like(x, "z")};
    EXPECT_EQ(z.label(), "z");
    linear_combination(z, 0.5, x, 0.5, x);
    z -= x;
    EXPECT_EQ(norm(z), 0.0);

    fill_constant(x, 2.0);
    fill_zero(x);
    EXPECT_EQ(norm(x), 0.0);

    long nBrokenDofs{0};
    for (int fieldDir = 0; fieldDir < PrimalOneForm::s_nDirections; ++fieldDir)
    {
        amrex::BoxArray const& boxes{x.multi_fab(fieldDir).boxArray()};
        for (int i = 0; i < boxes.size(); ++i)
        {
            nBrokenDofs += boxes[i].numPts();
        }
    }
    fill_constant(x, 1.0);
    EXPECT_EQ(dot_product(x, x), static_cast<amrex::Real>(nBrokenDofs));
    EXPECT_EQ(norm(x), std::sqrt(static_cast<amrex::Real>(nBrokenDofs)));
}
} // namespace
