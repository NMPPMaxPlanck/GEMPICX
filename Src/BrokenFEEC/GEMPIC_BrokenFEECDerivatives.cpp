/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <Kokkos_Profiling_ScopedRegion.hpp>

#include <AMReX_MFParallelFor.H>
#include <AMReX_MultiFab.H>

#include "GEMPIC_BrokenFEECDerivatives.H"

namespace Gempic::BrokenFEEC
{
namespace
{
enum class Difference
{
    forward, //!< (dd c)_i = c_{i+1} - c_i: primal operators
    backward //!< -(dd^T c)_i = c_i - c_{i-1}: dual operators
};

//! One box of an input field direction; zero outside the patch box (the fields have no ghost
//! cells, so the Array4 bounds are the patch box)
struct Input
{
    amrex::Array4<amrex::Real const> m_values;

    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real value (
        amrex::IntVect const& iv) const
    {
        return m_values.contains(iv) ? m_values(iv) : 0.0;
    }

    //! Difference in direction @p dir at output index @p iv; zero in inactive directions
    template <Difference difference>
    [[nodiscard]] AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real apply (
        int dir, amrex::IntVect const& iv) const
    {
        if (dir >= AMREX_SPACEDIM)
        {
            return 0.0;
        }
        amrex::IntVect const unit{amrex::IntVect::TheDimensionVector(dir)};
        if constexpr (difference == Difference::forward)
        {
            return value(iv + unit) - value(iv);
        }
        else
        {
            return value(iv) - value(iv - unit);
        }
    }
};

//! out_x = dd_x in, out_y = dd_y in, out_z = dd_z in
template <Difference difference, typename Out, typename In>
void apply_grad (Out& out, In const& in)
{
    Impl::check_same_spaces(out, in);
    auto const inValues{in.multi_fab().const_arrays()};
    for (int fieldDir = 0; fieldDir < 3; ++fieldDir)
    {
        amrex::MultiFab& outMf{out.multi_fab(fieldDir)};
        auto const values{outMf.arrays()};
        amrex::ParallelFor(outMf,
                           [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
                           {
                               amrex::IntVect const iv{AMREX_D_DECL(i, j, k)};
                               values[box](iv) =
                                   Input{inValues[box]}.apply<difference>(fieldDir, iv);
                           });
    }
}

//! out_x = dd_y in_z - dd_z in_y, and cyclic in (x, y, z)
template <Difference difference, typename Out, typename In>
void apply_curl (Out& out, In const& in)
{
    Impl::check_same_spaces(out, in);
    for (int fieldDir = 0; fieldDir < 3; ++fieldDir)
    {
        int const next{(fieldDir + 1) % 3};
        int const previous{(fieldDir + 2) % 3};
        amrex::MultiFab& outMf{out.multi_fab(fieldDir)};
        auto const values{outMf.arrays()};
        auto const inNext{in.multi_fab(next).const_arrays()};
        auto const inPrevious{in.multi_fab(previous).const_arrays()};
        amrex::ParallelFor(outMf,
                           [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
                           {
                               amrex::IntVect const iv{AMREX_D_DECL(i, j, k)};
                               values[box](iv) =
                                   Input{inPrevious[box]}.apply<difference>(next, iv) -
                                   Input{inNext[box]}.apply<difference>(previous, iv);
                           });
    }
}

//! out = dd_x in_x + dd_y in_y + dd_z in_z
template <Difference difference, typename Out, typename In>
void apply_div (Out& out, In const& in)
{
    Impl::check_same_spaces(out, in);
    amrex::MultiFab& outMf{out.multi_fab()};
    auto const values{outMf.arrays()};
    auto const inX{in.multi_fab(0).const_arrays()};
    auto const inY{in.multi_fab(1).const_arrays()};
    auto const inZ{in.multi_fab(2).const_arrays()};
    amrex::ParallelFor(outMf,
                       [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
                       {
                           amrex::IntVect const iv{AMREX_D_DECL(i, j, k)};
                           values[box](iv) = Input{inX[box]}.apply<difference>(0, iv) +
                                             Input{inY[box]}.apply<difference>(1, iv) +
                                             Input{inZ[box]}.apply<difference>(2, iv);
                       });
}
} // namespace

void grad (PrimalOneForm& e, PrimalZeroForm const& phi)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::grad(PrimalZeroForm)");
    apply_grad<Difference::forward>(e, phi);
}

void curl (PrimalTwoForm& b, PrimalOneForm const& e)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::curl(PrimalOneForm)");
    apply_curl<Difference::forward>(b, e);
}

void div (PrimalThreeForm& rho, PrimalTwoForm const& b)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::div(PrimalTwoForm)");
    apply_div<Difference::forward>(rho, b);
}

void grad (DualOneForm& h, DualZeroForm const& psi)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::grad(DualZeroForm)");
    apply_grad<Difference::backward>(h, psi);
}

void curl (DualTwoForm& d, DualOneForm const& h)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::curl(DualOneForm)");
    apply_curl<Difference::backward>(d, h);
}

void div (DualThreeForm& rho, DualTwoForm const& d)
{
    Kokkos::Profiling::ScopedRegion region("Gempic::BrokenFEEC::div(DualTwoForm)");
    apply_div<Difference::backward>(rho, d);
}
} // namespace Gempic::BrokenFEEC
