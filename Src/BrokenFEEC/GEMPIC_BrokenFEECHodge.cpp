/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <algorithm>
#include <cmath>
#include <span>
#include <tuple>
#include <vector>

#include "GEMPIC_BrokenFEECHelpers.H"
#include "GEMPIC_BrokenFEECHodge.H"

namespace Gempic::BrokenFEEC
{
namespace
{
//! x = A x or A^{-1} x on every line in direction @p dir, with the view of the patch of the line
//! (in direction @p dir, the box of patch P starts at index P boxStride)
template <int halfBandwidth, typename View>
void apply_lines (amrex::MultiFab& mf,
                  int dir,
                  int boxStride,
                  amrex::Gpu::DeviceVector<View> const& views)
{
    std::span<View const> const patchViews{views.data(), views.size()};
    Impl::for_each_line(
        mf, dir, [=] AMREX_GPU_DEVICE(int boxLo, std::span<amrex::Real> line, int stride) noexcept
        { patchViews[boxLo / boxStride].template apply<halfBandwidth>(line, stride); });
}

//! apply_lines with the half-bandwidth p (N) or p - 1 (D) of the mass matrices
template <typename View>
void apply_views (amrex::MultiFab& mf,
                  BrokenFEECSpaces const& spaces,
                  int dir,
                  SplineType splineType,
                  amrex::Gpu::DeviceVector<View> const& views)
{
    int const boxStride{spaces.n_basis(SplineType::D, dir)};
    Impl::dispatch_degree(spaces.degree(dir),
                          [&]<int p>()
                          {
                              if (splineType == SplineType::N)
                              {
                                  apply_lines<p>(mf, dir, boxStride, views);
                              }
                              else
                              {
                                  apply_lines<p - 1>(mf, dir, boxStride, views);
                              }
                          });
}

//! The mass matrices of the basis functions in physical length on the patches of direction
//! @p dir, with the weight r^power
Impl::MassMatrices1D mass_matrices_1d (BrokenFEECSpaces const& spaces,
                                       int dir,
                                       SplineType splineType,
                                       int power)
{
    SplineComplex1D const& spline{spaces.spline(dir)};
    amrex::Real const length{spaces.patch_length(dir)};
    // The basis functions N_i and D_j / L; on a patch, r^power = L^power (r_lo / L + xi)^power
    amrex::Real const scale{(splineType == SplineType::N ? length : 1.0 / length) *
                            std::pow(length, power)};
    Impl::MassMatrices1D result;
    std::vector<BandedMatrixView> productViews;
    std::vector<BandedLUView> factorViews;
    for (int patch = 0; patch < spaces.n_patches(dir); ++patch)
    {
        MassWeight weight{};
        if (power != 0)
        {
            weight = {power, spaces.parameters().m_domainLo[dir] / length + patch};
        }
        BandedMatrix mass{splineType == SplineType::N ? spline.mass_n(weight)
                                                      : spline.mass_d(weight)};
        int const halfBandwidth{mass.half_bandwidth()};
        for (int i = 0; i < mass.size(); ++i)
        {
            for (int j = std::max(0, i - halfBandwidth);
                 j <= std::min(mass.size() - 1, i + halfBandwidth); ++j)
            {
                mass(i, j) *= scale;
            }
        }
        productViews.push_back(result.m_products.emplace_back(mass).device_view());
        factorViews.push_back(result.m_factors.emplace_back(mass).device_view());
    }
    Impl::to_device(result.m_productViews, productViews);
    Impl::to_device(result.m_factorViews, factorViews);
    return result;
}
} // namespace

namespace Impl
{
MassMatrices::MassMatrices (BrokenFEECSpaces const& spaces)
{
    /// @todo With mesh refinement (spaces on part of the patches of a level), build the matrices
    /// only for the patches that occur in patch_array()
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        for (SplineType splineType : {SplineType::N, SplineType::D})
        {
            // In r in cylindrical coordinates, every pair of spline type and weight r or 1/r occurs
            bool const weighted{dir == 0 && spaces.coordinates() == Coordinates::Cylindrical};
            for (int power : weighted ? std::vector<int>{1, -1} : std::vector<int>{0})
            {
                m_matrices.emplace(std::tuple{dir, splineType, power},
                                   mass_matrices_1d(spaces, dir, splineType, power));
            }
        }
    }
}

void apply_mass (amrex::MultiFab& out,
                 amrex::MultiFab const& in,
                 BrokenFEECSpaces const& spaces,
                 int dofSpace,
                 int fieldDir,
                 bool inverse)
{
    amrex::MultiFab::Copy(out, in, /*srccomp=*/0, /*dstcomp=*/0, /*numcomp=*/1, /*nghost=*/0);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        SplineType const splineType{spline_type(dofSpace, fieldDir, dir)};
        int power{0};
        if (dir == 0 && spaces.coordinates() == Coordinates::Cylindrical)
        {
            power = eta_is_inverse_r(dofSpace, fieldDir) ? -1 : 1;
        }
        MassMatrices1D const& matrices{spaces.mass_matrices().get(dir, splineType, power)};
        if (inverse)
        {
            apply_views(out, spaces, dir, splineType, matrices.m_factorViews);
        }
        else
        {
            apply_views(out, spaces, dir, splineType, matrices.m_productViews);
        }
    }
}
} // namespace Impl
} // namespace Gempic::BrokenFEEC
