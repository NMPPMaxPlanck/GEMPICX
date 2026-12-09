/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECPROJECTION_H_
#define GEMPIC_BROKENFEECPROJECTION_H_

#include <algorithm>
#include <array>
#include <vector>

#include <Kokkos_Profiling_ScopedRegion.hpp>

#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>

#include "GEMPIC_BrokenFEECDegrees.H"
#include "GEMPIC_BrokenFEECSpaces.H"
#include "GEMPIC_BrokenFEECSpline1D.H"
#include "GEMPIC_Config.H"
#include "GEMPIC_Fields.H"
#include "GEMPIC_NumTools.H"

namespace Gempic::BrokenFEEC
{
namespace Impl
{
//! Whether the frame factor eta_c of field direction @p fieldDir of V^l is 1/r in cylindrical
//! coordinates (else 1): the form value in (r, z, phi) is u_c = F_c / eta_c of the frame value
//! F_c, with the line element r dphi, the areas r dz dphi, r dr dphi and the volume r dr
//! dz dphi
constexpr bool eta_is_inverse_r (int dofSpace, int fieldDir)
{
    switch (dofSpace)
    {
        case 0:
            return false;
        case 1:
            return fieldDir == 2;
        case 2:
            return fieldDir != 2;
        case 3:
            return true;
        default:
            GEMPIC_ERROR("BrokenFEEC: dofSpace must be 0, 1, 2 or 3");
            return false;
    }
}

//! Whether field direction @p fieldDir of V^l is multiplied by r (projection) or divided by it
//! (evaluation)
inline bool scale_by_r (BrokenFEECSpaces const& spaces, int dofSpace, int fieldDir)
{
    return spaces.coordinates() == Coordinates::Cylindrical && eta_is_inverse_r(dofSpace, fieldDir);
}

//! Frame value in field direction @p fieldDir of f at @p x; @p isVector chooses the call form by
//! the field type
template <bool isVector, typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real frame_value (
    F const& f, int fieldDir, std::array<amrex::Real, AMREX_SPACEDIM> const& x)
{
    if constexpr (isVector)
    {
        return f(static_cast<Direction>(fieldDir), AMREX_D_DECL(x[0], x[1], x[2]));
    }
    else
    {
        amrex::ignore_unused(fieldDir);
        return f(AMREX_D_DECL(x[0], x[1], x[2]));
    }
}

/**
 * Writes the DOF functionals of field direction @p fieldDir of f (times r where scale_by_r) into
 * @p mf, in one launch over all boxes (the fields have no ghost cells: the Array4 bounds are the
 * box). Per grid direction a DOF is the value at the Greville point zeta_k (N) or the integral over
 * [zeta_k, zeta_{k+1}] (D), by Gauss-Legendre with p + 1 points on the interval. Exact for
 * polynomials of degree 2p + 1, which includes the form values r F_c of polynomial data of
 * degree p + 1; for smooth data the quadrature error O(h^(2p+2)) stays below the projection error.
 */
template <bool isVector, typename F>
void integrate (
    amrex::MultiFab& mf, BrokenFEECSpaces const& spaces, int dofSpace, int fieldDir, F const& f)
{
    using Values1D = std::array<amrex::Real, maxFEECSplineDegree + 1>;
    // The 1D rule on [0, 1] per direction: Gauss-Legendre with p + 1 points in D-directions (the
    // integral over the interval), the point 0 with weight 1 in N-directions (the value at its
    // start)
    std::array<int, AMREX_SPACEDIM> count{};
    std::array<Values1D, AMREX_SPACEDIM> nodes{};
    std::array<Values1D, AMREX_SPACEDIM> weights{};
    std::array<amrex::Real, AMREX_SPACEDIM> patchLength{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        patchLength[dir] = spaces.patch_length(dir);
        count[dir] = 1;
        weights[dir][0] = 1.0;
        if (spline_type(dofSpace, fieldDir, dir) == SplineType::D)
        {
            count[dir] = spaces.degree(dir) + 1;
            // gauss_legendre is host only
            auto const [gaussNodes, gaussWeights] = gauss_legendre(0.0, 1.0, count[dir]);
            std::ranges::copy(gaussNodes, nodes[dir].begin());
            std::ranges::copy(gaussWeights, weights[dir].begin());
        }
    }
    SpaceParameters const parameters{spaces.parameters()};
    bool const multiplyByR{scale_by_r(spaces, dofSpace, fieldDir)};
    auto const arrays{mf.arrays()};
    amrex::ParallelFor(
        mf,
        [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
        {
            amrex::Array4<amrex::Real> const values{arrays[box]};
            amrex::IntVect const boxLo{amrex::lbound_iv(amrex::Box{values})};
            amrex::IntVect const iv{AMREX_D_DECL(i, j, k)};
            // The interval of the DOF per direction in physical coordinates: [zeta_k, zeta_{k+1}]
            // in D-directions, zeta_k with width 1 (the rule has node 0) in N-directions
            std::array<amrex::Real, AMREX_SPACEDIM> start{};
            std::array<amrex::Real, AMREX_SPACEDIM> width{};
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
            {
                width[dir] = 1.0;
                int const p{parameters.m_degree[dir]};
                int const nCells{parameters.m_nCells[dir]};
                // Patch P starts at index P (N_el + p - 1) (BrokenFEECSpaces), for N and D boxes
                int const patch{boxLo[dir] / (nCells + p - 1)};
                int const dof{iv[dir] - boxLo[dir]};
                amrex::Real const zeta{greville(dof, p, nCells)};
                start[dir] = parameters.m_domainLo[dir] +
                             (static_cast<amrex::Real>(patch) + zeta) * patchLength[dir];
                if (spline_type(dofSpace, fieldDir, dir) == SplineType::D)
                {
                    width[dir] = (greville(dof + 1, p, nCells) - zeta) * patchLength[dir];
                }
            }
            amrex::Real sum{0.0};
            GEMPIC_D_LOOP_BEGIN(for (int q0 = 0; q0 < count[0]; ++q0),
                                for (int q1 = 0; q1 < count[1]; ++q1),
                                for (int q2 = 0; q2 < count[2]; ++q2))
                std::array<amrex::Real, AMREX_SPACEDIM> const point{AMREX_D_DECL(
                    start[0] + width[0] * nodes[0][q0], start[1] + width[1] * nodes[1][q1],
                    start[2] + width[2] * nodes[2][q2])};
                amrex::Real const value{frame_value<isVector>(f, fieldDir, point)};
                sum += GEMPIC_D_MULT(weights[0][q0], weights[1][q1], weights[2][q2]) *
                       (multiplyByR ? point[0] * value : value);
            GEMPIC_D_LOOP_END
            values(iv) = GEMPIC_D_MULT(width[0], width[1], width[2]) * sum;
        });
}

//! Solves with I^N (N-directions) and H^D (D-directions), direction by direction
void solve(amrex::MultiFab& mf, BrokenFEECSpaces const& spaces, int dofSpace, int fieldDir);

void evaluate_at_cell_centers(amrex::MultiFab& out,
                              amrex::MultiFab const& mf,
                              BrokenFEECSpaces const& spaces,
                              int dofSpace,
                              int fieldDir,
                              int outComp);
} // namespace Impl

/**
 * Projection Pi onto the primal forms, patch by patch: interpolation at the Greville points in the
 * N-directions and histopolation over the Greville intervals in the D-directions of each
 * field direction. f is device callable: f(x_0, ...) for 0- and 3-forms, f(Direction c, x_0, ...)
 * otherwise, with the Cartesian or the cylindrical frame values (r, z, phi).
 */
template <BrokenFieldC Field, typename F>
    requires(Field::s_sequence == Sequence::primal) &&
            (Field::s_nDirections == 1 ? ScalarAnalyticalExpressionSpace<F>
                                       : VectorAnalyticalExpressionSpace<F>)
void project(Field& field, F const& f)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::project()");
    constexpr int dofSpace{Impl::dof_space(Field::s_sequence, Field::s_form)};
    for (int fieldDir = 0; fieldDir < Field::s_nDirections; ++fieldDir)
    {
        Impl::integrate<Field::s_nDirections != 1>(field.multi_fab(fieldDir), field.spaces(),
                                                   dofSpace, fieldDir, f);
        Impl::solve(field.multi_fab(fieldDir), field.spaces(), dofSpace, fieldDir);
    }
}

/**
 * The frame values (as in project) of a primal field at the cell centres of @p out,
 * into its components outComp, ...; @p out lives on the patch array refined by the number of points
 * per patch in each direction, with the distribution mapping of the spaces
 */
template <BrokenFieldC Field>
    requires(Field::s_sequence == Sequence::primal)
void evaluate_at_cell_centers (amrex::MultiFab& out, Field const& field, int outComp)
{
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(outComp >= 0 && outComp + Field::s_nDirections <= out.nComp(),
                                      "BrokenFEEC::evaluate_at_cell_centers: out must have the "
                                      "components outComp, ..., outComp + "
                                      "s_nDirections - 1");
    constexpr int dofSpace{Impl::dof_space(Field::s_sequence, Field::s_form)};
    for (int fieldDir = 0; fieldDir < Field::s_nDirections; ++fieldDir)
    {
        Impl::evaluate_at_cell_centers(out, field.multi_fab(fieldDir), field.spaces(), dofSpace,
                                       fieldDir, outComp + fieldDir);
    }
}
} // namespace Gempic::BrokenFEEC

#endif // GEMPIC_BROKENFEECPROJECTION_H_
