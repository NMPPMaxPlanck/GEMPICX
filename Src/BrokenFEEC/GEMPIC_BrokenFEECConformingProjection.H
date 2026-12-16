/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECCONFORMINGPROJECTION_H_
#define GEMPIC_BROKENFEECCONFORMINGPROJECTION_H_

#include <Kokkos_Profiling_ScopedRegion.hpp>

#include <AMReX_MultiFab.H>

#include "GEMPIC_BrokenFEECSpaces.H"

namespace Gempic::BrokenFEEC
{
namespace Impl
{
//! P_r (or P_r^T if @p transpose) on one field direction
void conforming_projection(amrex::MultiFab& mf, BrokenFEECSpaces const& spaces, bool transpose);
} // namespace Impl

/**
 * The moment-preserving conforming projection, in place: P_r on primal, P_r^T on dual forms,
 *
 *     P_r = (I - Gamma) A (I + Gamma),  P_r^T = (I + Gamma^T) A (I - Gamma^T).
 *
 * A averages the copies of every interface DOF (also across periodic boundaries) and zeros PEC
 * boundaries. Gamma adds gamma_k times each patch-boundary DOF to the k-th DOF inward, k = 1, ...,
 * r + 1, in the N-directions (products at edges and corners; SplineComplex1D::moment_stencil). It
 * reads only patch-boundary and writes only inside DOFs, so P_r is a projection; it preserves the
 * moments of tensor degree <= r = momentDegree per patch (coordinate measure). r = -1 gives A.
 */
template <BrokenFieldC Field>
void conforming_projection (Field& field)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::conforming_projection()");
    for (int fieldDir = 0; fieldDir < Field::s_nDirections; ++fieldDir)
    {
        Impl::conforming_projection(field.multi_fab(fieldDir), field.spaces(),
                                    Field::s_sequence == Sequence::dual);
    }
}
} // namespace Gempic::BrokenFEEC

#endif // GEMPIC_BROKENFEECCONFORMINGPROJECTION_H_
