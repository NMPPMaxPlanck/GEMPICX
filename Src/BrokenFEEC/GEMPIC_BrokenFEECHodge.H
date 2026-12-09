/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECHODGE_H_
#define GEMPIC_BROKENFEECHODGE_H_

#include <map>
#include <tuple>
#include <vector>

#include <Kokkos_Profiling_ScopedRegion.hpp>

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>

#include "GEMPIC_BandedMatrix.H"
#include "GEMPIC_BrokenFEECSpaces.H"

namespace Gempic::BrokenFEEC
{
namespace Impl
{
//! The 1D mass matrices of one direction, spline type and weight on the patches of the direction,
//! with device arrays of the views of the matrices and their LU factors, indexed by the patch
struct MassMatrices1D
{
    std::vector<BandedProduct> m_products;
    std::vector<BandedLU> m_factors;
    amrex::Gpu::DeviceVector<BandedMatrixView> m_productViews;
    amrex::Gpu::DeviceVector<BandedLUView> m_factorViews;
};

//! The 1D mass matrices of all directions, spline types and weights r^power of V^0, ..., V^3
class MassMatrices
{
public:
    explicit MassMatrices(BrokenFEECSpaces const& spaces);

    MassMatrices1D const& get (int dir, SplineType splineType, int power) const
    {
        return m_matrices.at({dir, splineType, power});
    }

private:
    std::map<std::tuple<int, SplineType, int>, MassMatrices1D> m_matrices;
};

//! out = M in (inverse = false) or M^{-1} in for one field direction
void apply_mass(amrex::MultiFab& out,
                amrex::MultiFab const& in,
                BrokenFEECSpaces const& spaces,
                int dofSpace,
                int fieldDir,
                bool inverse);
} // namespace Impl

/**
 * The Hodge operator as the mass matrix M_l of V^l: out = M_l in for a primal l-form @p in (out the
 * dual (3 - l)-form), out = M_l^{-1} in for its dual. M_l is block diagonal (one block per patch
 * and field direction); a block is the Kronecker product of the 1D mass matrices of the basis
 * functions in physical length: L M^N in N- and M^D / L in D-directions. Cylindrical coordinates
 * add the weight eta_c^2 J = r (eta_c = 1) or 1/r (eta_c = 1/r) in r.
 */
template <BrokenFieldC Out, BrokenFieldC In>
    requires MutualDual<Out, In>
void hodge (Out& out, In const& in)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::hodge()");
    Impl::check_same_spaces(out, in);
    constexpr int dofSpace{Impl::dof_space(In::s_sequence, In::s_form)};
    for (int fieldDir = 0; fieldDir < In::s_nDirections; ++fieldDir)
    {
        Impl::apply_mass(out.multi_fab(fieldDir), in.multi_fab(fieldDir), in.spaces(), dofSpace,
                         fieldDir, In::s_sequence == Sequence::dual);
    }
}
} // namespace Gempic::BrokenFEEC

#endif // GEMPIC_BROKENFEECHODGE_H_
