/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <array>

#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Loop.H>
#include <AMReX_MultiFab.H>

#include "GEMPIC_BrokenFEECConformingProjection.H"

namespace Gempic::BrokenFEEC::Impl
{
namespace
{
//! The stencils of the nodal directions of one MultiFab (length 0 elsewhere: no correction)
using MomentStencils = std::array<MomentStencil, AMREX_SPACEDIM>;

/**
 * Calls f(localArray, dof, inward) once for every DOF at an end of its patch in a corrected
 * direction (stencil length > 0), one thread each, in one launch over all boxes; localArray is the
 * Array4 of its box, inward[d] = 1 (-1) if dof is at the lower (upper) end in the corrected
 * direction d, else 0. All boxes have the same shape (one patch each) and no ghost cells. The faces
 * are disjoint: the face of direction d excludes the ends of the corrected directions before d, so
 * edges and corners are visited once.
 */
template <typename F>
void for_each_boundary_dof (amrex::MultiFab& mf, MomentStencils const& stencils, F const& f)
{
    AMREX_ASSERT(mf.nGrowVect() == 0);
    // The lower face of each corrected direction, relative to the start of the patch
    amrex::Box const patchShape{amrex::IntVect{0}, mf.box(0).length() - 1};
    std::array<amrex::Box, AMREX_SPACEDIM> lowerFaces{};
    std::array<long, AMREX_SPACEDIM> faceSizes{};
    long dofsPerBox{0};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        if (stencils[dir].m_length == 0)
        {
            continue;
        }
        lowerFaces[dir] = patchShape;
        lowerFaces[dir].setRange(dir, 0);
        for (int otherDir = 0; otherDir < dir; ++otherDir)
        {
            if (stencils[otherDir].m_length > 0)
            {
                lowerFaces[dir].grow(otherDir, -1);
            }
        }
        faceSizes[dir] = lowerFaces[dir].numPts();
        dofsPerBox += 2 * faceSizes[dir];
    }
    auto const arrays{mf.arrays()};
    amrex::ParallelFor(
        dofsPerBox * mf.local_size(),
        [=] AMREX_GPU_DEVICE(long thread) noexcept
        {
            amrex::Array4<amrex::Real> const localArray{arrays[thread / dofsPerBox]};
            long indexInBox{thread % dofsPerBox};
            int faceDir{0};
            while (indexInBox >= 2 * faceSizes[faceDir])
            {
                indexInBox -= 2 * faceSizes[faceDir];
                ++faceDir;
            }
            bool const upper{indexInBox >= faceSizes[faceDir]};
            amrex::Box const patch{localArray};
            amrex::IntVect dof{patch.smallEnd() +
                               lowerFaces[faceDir].atOffset(indexInBox % faceSizes[faceDir])};
            amrex::IntVect inward{0};
            inward[faceDir] = upper ? -1 : 1;
            if (upper)
            {
                dof[faceDir] = patch.bigEnd(faceDir);
            }
            for (int dir = faceDir + 1; dir < AMREX_SPACEDIM; ++dir)
            {
                if (stencils[dir].m_length > 0)
                {
                    inward[dir] = dof[dir] == patch.smallEnd(dir) ? 1
                                  : dof[dir] == patch.bigEnd(dir) ? -1
                                                                  : 0;
                }
            }
            f(localArray, dof, inward);
        });
}

/**
 * Calls f(target, weight) for the entries of Gamma in the column of the patch-boundary DOF @p dof:
 * with B the directions with @p inward != 0 (for_each_boundary_dof), the DOFs moved k_d = 1, ..., r
 * + 1 inward in every direction of B, weight prod_{d in B} gamma_{k_d}
 */
template <typename F>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE void for_each_target (amrex::IntVect const& dof,
                                                          amrex::IntVect const& inward,
                                                          MomentStencils const& stencils,
                                                          F&& f)
{
    amrex::IntVect lastDistance{0};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        if (inward[dir] != 0)
        {
            lastDistance[dir] = stencils[dir].m_length - 1;
        }
    }
    // k_d - 1 per direction (0 outside B)
    amrex::Loop(amrex::Box{amrex::IntVect{0}, lastDistance},
                [&] (amrex::IntVect const& distance)
                {
                    amrex::IntVect target{dof};
                    amrex::Real weight{1.0};
                    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
                    {
                        if (inward[dir] != 0)
                        {
                            target[dir] += inward[dir] * (distance[dir] + 1);
                            weight *= stencils[dir].m_gamma[distance[dir]];
                        }
                    }
                    f(target, weight);
                });
}

//! u += sign Gamma u: every patch-boundary DOF adds its column of Gamma to the inside DOFs
//! (atomically, as multiple boundary DOFs reach the same inside DOF); reads only boundary,
//! writes only inside
void add_gamma (amrex::MultiFab& mf, MomentStencils const& stencils, amrex::Real sign)
{
    for_each_boundary_dof(
        mf, stencils,
        [=] AMREX_GPU_DEVICE(amrex::Array4<amrex::Real> const localArray, amrex::IntVect const& dof,
                             amrex::IntVect const& inward)
        {
            amrex::Real const value{sign * localArray(dof)};
            for_each_target(
                dof, inward, stencils, [&] (amrex::IntVect const& target, amrex::Real weight)
                { amrex::Gpu::Atomic::AddNoRet(localArray.ptr(target), weight * value); });
        });
}

//! u += sign Gamma^T u: every patch-boundary DOF adds the product of its column of Gamma with u;
//! reads only inside, writes only boundary
void add_gamma_transpose (amrex::MultiFab& mf, MomentStencils const& stencils, amrex::Real sign)
{
    for_each_boundary_dof(
        mf, stencils,
        [=] AMREX_GPU_DEVICE(amrex::Array4<amrex::Real> const localArray, amrex::IntVect const& dof,
                             amrex::IntVect const& inward)
        {
            amrex::Real sum{0.0};
            for_each_target(dof, inward, stencils,
                            [&] (amrex::IntVect const& target, amrex::Real weight)
                            { sum += weight * localArray(target); });
            localArray(dof) += sign * sum;
        });
}

//! A: the mean over the copies of every DOF, then zero on the domain boundary in the PEC
//! directions where @p mf is nodal
void average (amrex::MultiFab& mf, BrokenFEECSpaces const& spaces)
{
    mf.AverageSync(spaces.periodicity());
    std::array<bool, AMREX_SPACEDIM> pec{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        pec[dir] = !spaces.is_periodic(dir) && mf.ixType().nodeCentered(dir);
    }
    amrex::Box const domain{mf.boxArray().minimalBox()};
    auto const arrays{mf.arrays()};
    amrex::ParallelFor(mf,
                       [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
                       {
                           amrex::IntVect const position{AMREX_D_DECL(i, j, k)};
                           for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
                           {
                               if (pec[dir] && (position[dir] == domain.smallEnd(dir) ||
                                                position[dir] == domain.bigEnd(dir)))
                               {
                                   arrays[box](i, j, k) = 0.0;
                               }
                           }
                       });
}
} // namespace

void conforming_projection (amrex::MultiFab& mf, BrokenFEECSpaces const& spaces, bool transpose)
{
    // The corrections act in the directions in which mf is nodal (N-directions)
    MomentStencils stencils{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        if (mf.ixType().nodeCentered(dir))
        {
            stencils[dir] = spaces.moment_stencil(dir);
        }
    }
    if (transpose)
    {
        add_gamma_transpose(mf, stencils, -1.0);
        average(mf, spaces);
        add_gamma_transpose(mf, stencils, 1.0);
    }
    else
    {
        add_gamma(mf, stencils, 1.0);
        average(mf, spaces);
        add_gamma(mf, stencils, -1.0);
    }
}
} // namespace Gempic::BrokenFEEC::Impl
