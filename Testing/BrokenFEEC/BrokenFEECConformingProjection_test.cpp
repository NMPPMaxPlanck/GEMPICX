/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <AMReX_MultiFab.H>

#include "GEMPIC_BrokenFEECConformingProjection.H"
#include "GEMPIC_BrokenFEECHodge.H"
#include "GEMPIC_BrokenFEECProjection.H"
#include "GEMPIC_BrokenFEECSpaces.H"
#include "GEMPIC_BrokenFEECTestUtils.H"

/* Tests of the BrokenFEEC conforming projection P_r for all admissible moment degrees r (-1:
 * averaging): P_r projects onto the conforming fields, P_r^T is its transpose, P_r preserves the
 * moments of degree r on every patch and differs from the averaging only inside the patches. */

namespace
{
using namespace Gempic::BrokenFEEC;
using namespace Gempic::Test::Utils;

template <typename Field>
Field projected (Field const& field)
{
    Field result{create_like(field)};
    copy(result, field);
    conforming_projection(result);
    return result;
}

//! Zero on the domain faces in the PEC directions where @p mf is nodal
void zero_pec_faces (amrex::MultiFab& mf, BrokenFEECSpaces const& spaces)
{
    amrex::Box const domain{mf.boxArray().minimalBox()};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        if (spaces.is_periodic(dir) || !mf.ixType().nodeCentered(dir))
        {
            continue;
        }
        for (int end : {domain.smallEnd(dir), domain.bigEnd(dir)})
        {
            amrex::Box face{domain};
            face.setRange(dir, end);
            for (amrex::MFIter mfi{mf}; mfi.isValid(); ++mfi)
            {
                amrex::Box const onFace{mfi.validbox() & face};
                if (onFace.ok())
                {
                    mf[mfi].setVal<amrex::RunOn::Device>(0.0, onFace);
                }
            }
        }
    }
}

//! Conforming: all copies of a DOF set to the copy of the owning box, zero on the PEC faces
void make_conforming (amrex::MultiFab& mf, BrokenFEECSpaces const& spaces)
{
    mf.OverrideSync(spaces.periodicity());
    zero_pec_faces(mf, spaces);
}

template <typename Field>
void expect_conforming (Field const& field)
{
    for (int fieldDir = 0; fieldDir < Field::s_nDirections; ++fieldDir)
    {
        amrex::MultiFab const& mf{field.multi_fab(fieldDir)};
        amrex::MultiFab difference{mf.boxArray(), mf.DistributionMap(), /*ncomp=*/1, /*ngrow=*/0};
        amrex::MultiFab::Copy(difference, mf, /*srccomp=*/0, /*dstcomp=*/0, /*numcomp=*/1,
                              /*nghost=*/0);
        make_conforming(difference, field.spaces());
        difference.minus(mf, /*strt_comp=*/0, /*num_comp=*/1, /*nghost=*/0);
        // The copies differ by the rounding of the sums in AverageSync
        EXPECT_LE(difference.norm0(), 1e-14 * mf.norm0()) << "field direction " << fieldDir;
    }
}

//! P_r x - A x vanishes on the patch boundaries (in nodal directions): the moment correction only
//! changes DOFs inside the patches
template <typename Primal>
void expect_inside_patches (Primal const& x, Primal const& px)
{
    for (int fieldDir = 0; fieldDir < Primal::s_nDirections; ++fieldDir)
    {
        // A x: zeroing before averaging is equivalent, all copies of a PEC-face DOF lie on the face
        amrex::MultiFab difference{x.multi_fab(fieldDir).boxArray(),
                                   x.multi_fab(fieldDir).DistributionMap(), /*ncomp=*/1,
                                   /*ngrow=*/0};
        amrex::MultiFab::Copy(difference, x.multi_fab(fieldDir), /*srccomp=*/0, /*dstcomp=*/0,
                              /*numcomp=*/1, /*nghost=*/0);
        zero_pec_faces(difference, x.spaces());
        difference.AverageSync(x.spaces().periodicity());
        difference.minus(px.multi_fab(fieldDir), /*strt_comp=*/0, /*num_comp=*/1, /*nghost=*/0);
        // Rounding of the sums in AverageSync (not bitwise reproducible on the GPU)
        amrex::Real const tolerance{1e-14 * px.multi_fab(fieldDir).norm0()};
        for (amrex::MFIter mfi{difference}; mfi.isValid(); ++mfi)
        {
            amrex::Box const box{mfi.validbox()};
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
            {
                if (!difference.ixType().nodeCentered(dir))
                {
                    continue;
                }
                for (int end : {box.smallEnd(dir), box.bigEnd(dir)})
                {
                    amrex::Box face{box};
                    face.setRange(dir, end);
                    EXPECT_LE(difference[mfi].norm<amrex::RunOn::Device>(face, 0, 0, 1), tolerance)
                        << "field direction " << fieldDir << ", direction " << dir;
                }
            }
        }
    }
}

/* int_patch (P_r u - u) q = 0 for the monomials q = prod_d x_d^m_d, m_d <= r, on every patch: the
 * per-patch sums of (P_r u - u) M Pi q (M is block diagonal, Pi q = q where q lies in V^l) */
template <typename Primal>
void expect_moments (Primal const& difference, int r)
{
    constexpr int dofSpace{Impl::dof_space(Primal::s_sequence, Primal::s_form)};
    BrokenFEECSpaces const& spaces{difference.spaces()};
    MonomialForm const highest{space_form(spaces.parameters(), dofSpace)};
    GEMPIC_D_LOOP_BEGIN(for (int m0 = 0; m0 <= r; ++m0), for (int m1 = 0; m1 <= r; ++m1),
                        for (int m2 = 0; m2 <= r; ++m2))
        Monomial const monomial{.m_coefficient = 1.0, .m_exponents{AMREX_D_DECL(m0, m1, m2)}};
        Primal piQ{create_like(difference)};
        DualOf<Primal> mq{spaces.create<DualOf<Primal>>()};
        project(piQ,
                MonomialForm{dofSpace, Coordinates::Cartesian, {monomial, monomial, monomial}});
        hodge(mq, piQ);
        for (int fieldDir = 0; fieldDir < Primal::s_nDirections; ++fieldDir)
        {
            bool inSpace{true};
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
            {
                inSpace = inSpace && monomial.m_exponents[dir] <=
                                         highest.m_formValues[fieldDir].m_exponents[dir];
            }
            if (!inSpace)
            {
                continue;
            }
            amrex::MultiFab product{mq.multi_fab(fieldDir).boxArray(),
                                    mq.multi_fab(fieldDir).DistributionMap(), /*ncomp=*/1,
                                    /*ngrow=*/0};
            amrex::MultiFab::Copy(product, difference.multi_fab(fieldDir), /*srccomp=*/0,
                                  /*dstcomp=*/0, /*numcomp=*/1, /*nghost=*/0);
            amrex::MultiFab::Multiply(product, mq.multi_fab(fieldDir), /*srccomp=*/0, /*dstcomp=*/0,
                                      /*numcomp=*/1, /*nghost=*/0);
            for (amrex::MFIter mfi{product}; mfi.isValid(); ++mfi)
            {
                amrex::Box const box{mfi.validbox()};
                amrex::Real const sum{product[mfi].sum<amrex::RunOn::Device>(box, 0)};
                amrex::Real const scale{
                    product[mfi].norm<amrex::RunOn::Device>(box, 1, 0, /*numcomp=*/1)};
                EXPECT_LE(std::abs(sum), 1e-12 * scale)
                    << "moment exponents " << amrex::IntVect{monomial.m_exponents}
                    << ", field direction " << fieldDir << ", box " << mfi.index();
            }
        }
    GEMPIC_D_LOOP_END
}

template <typename Primal>
void check (BrokenFEECSpaces const& spaces)
{
    constexpr int dofSpace{Impl::dof_space(Primal::s_sequence, Primal::s_form)};
    SCOPED_TRACE("V^" + std::to_string(dofSpace));
    Primal x{spaces.create<Primal>()};
    DualOf<Primal> y{spaces.create<DualOf<Primal>>()};
    fill_random(x);
    fill_random(y);
    Primal const px{projected(x)};
    DualOf<Primal> const py{projected(y)};

    expect_conforming(px);
    {
        SCOPED_TRACE("P P = P");
        expect_close(projected(px), px, 1e-12);
    }
    {
        SCOPED_TRACE("P^T P^T = P^T");
        expect_close(projected(py), py, 1e-12);
    }
    EXPECT_NEAR(dot_product(px, y), dot_product(x, py), 1e-12 * norm(x) * norm(y))
        << "(P x, y) = (x, P^T y)";

    Primal conforming{spaces.create<Primal>()};
    fill_random(conforming);
    for (int fieldDir = 0; fieldDir < Primal::s_nDirections; ++fieldDir)
    {
        make_conforming(conforming.multi_fab(fieldDir), spaces);
    }
    {
        SCOPED_TRACE("P keeps conforming fields");
        expect_close(projected(conforming), conforming, 1e-12);
    }

    Primal difference{create_like(px)};
    linear_combination(difference, 1.0, px, -1.0, x);
    expect_moments(difference, spaces.moment_degree());
    expect_inside_patches(x, px);
}

TEST(BrokenFEECConformingProjection, ProjectionTransposeAndMoments)
{
    for (SpaceParameters parameters : broken_feec_test_spaces())
    {
        // All moment degrees the patches admit
        int maxMomentDegree{maxFEECSplineDegree};
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            maxMomentDegree =
                std::min(maxMomentDegree, parameters.m_nCells[dir] + parameters.m_degree[dir] - 3);
        }
        for (int r = -1; r <= maxMomentDegree; ++r)
        {
            parameters.m_momentDegree = r;
            SCOPED_TRACE(broken_feec_case_name(parameters) + "r = " + std::to_string(r));
            auto const spaces{std::make_shared<BrokenFEECSpaces const>(parameters)};
            check<PrimalZeroForm>(*spaces);
            check<PrimalOneForm>(*spaces);
            check<PrimalTwoForm>(*spaces);
            check<PrimalThreeForm>(*spaces);
        }
    }
}
} // namespace
