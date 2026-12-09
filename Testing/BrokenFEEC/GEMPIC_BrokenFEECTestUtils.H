/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECTESTUTILS_H_
#define GEMPIC_BROKENFEECTESTUTILS_H_

#include <array>
#include <cmath>
#include <string>

#include <gtest/gtest.h>

#include <AMReX_GpuQualifiers.H>

#include "GEMPIC_BrokenFEECSpaces.H"
#include "GEMPIC_Config.H"

namespace Gempic::Test::Utils
{
/* Domain [0, 1] x [-0.5, 1] x [0, 1.25]; cells (N_el, N_el + 1, N_el), degrees (p, p, 1 + p mod 5)
 * per direction */
inline BrokenFEEC::SpaceParameters broken_feec_parameters (std::array<int, 3> nPatches,
                                                           int nCells,
                                                           int degree,
                                                           std::array<bool, 3> periodic)
{
    std::array<amrex::Real, 3> const lo{0.0, -0.5, 0.0};
    std::array<amrex::Real, 3> const length{1.0, 1.5, 1.25};
    BrokenFEEC::SpaceParameters parameters{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        parameters.m_domainLo[dir] = lo[dir];
        parameters.m_domainHi[dir] = lo[dir] + length[dir];
        parameters.m_isPeriodic[dir] = periodic[dir];
        parameters.m_nPatches[dir] = nPatches[dir];
        parameters.m_nCells[dir] = nCells + (dir == 1 ? 1 : 0);
        parameters.m_degree[dir] = dir == 2 ? 1 + degree % 5 : degree;
    }
    return parameters;
}

inline std::string broken_feec_case_name (BrokenFEEC::SpaceParameters const& parameters)
{
    std::string name;
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        name += "dir " + std::to_string(dir) +
                ": K = " + std::to_string(parameters.m_nPatches[dir]) +
                ", N_el = " + std::to_string(parameters.m_nCells[dir]) +
                ", p = " + std::to_string(parameters.m_degree[dir]) +
                (parameters.m_isPeriodic[dir] ? ", periodic; " : ", PEC; ");
    }
    return name;
}

/* One patch (periodic self-interface), interior interfaces with periodic and PEC directions, all
 * directions periodic; degrees 1, 2, 5 */
inline std::array<BrokenFEEC::SpaceParameters, 3> broken_feec_test_spaces ()
{
    return {broken_feec_parameters({1, 1, 1}, 1, 1, {true, false, true}),
            broken_feec_parameters({2, 3, 1}, 3, 2, {false, true, false}),
            broken_feec_parameters({3, 2, 2}, 4, 5, {true, true, true})};
}

/* The test case in Cartesian coordinates and in cylindrical ones, r in [r_min, r_min + 1] with
 * r_min = 1 and two cell widths (close to the axis), and a full circle in phi */
inline std::array<BrokenFEEC::SpaceParameters, 3> with_coordinates (
    BrokenFEEC::SpaceParameters const& parameters)
{
    std::array<BrokenFEEC::SpaceParameters, 3> result{parameters, parameters, parameters};
    std::array<amrex::Real, 2> const rMin{
        1.0, 2.0 / (parameters.m_nPatches[0] * parameters.m_nCells[0])};
    for (int i = 1; i < 3; ++i)
    {
        result[i].m_coordinates = BrokenFEEC::Coordinates::Cylindrical;
        result[i].m_domainLo[0] = rMin[i - 1];
        result[i].m_domainHi[0] = rMin[i - 1] + 1.0;
#if AMREX_SPACEDIM == 3
        result[i].m_domainLo[2] = 0.0;
        result[i].m_domainHi[2] = 2 * M_PI;
#endif
    }
    return result;
}

inline std::string coordinates_name (BrokenFEEC::SpaceParameters const& parameters)
{
    return parameters.m_coordinates == BrokenFEEC::Coordinates::Cartesian
               ? "Cartesian"
               : "cylindrical, r_min = " + std::to_string(parameters.m_domainLo[0]);
}

using Point = std::array<amrex::Real, AMREX_SPACEDIM>;

//! coefficient prod_d (x_d - origin_d)^exponent_d
struct Monomial
{
    amrex::Real m_coefficient{0.0};
    Point m_origin{};
    std::array<int, AMREX_SPACEDIM> m_exponents{};

    AMREX_GPU_HOST_DEVICE amrex::Real operator()(Point const& x) const
    {
        amrex::Real result{m_coefficient};
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            result *= std::pow(x[dir] - m_origin[dir], m_exponents[dir]);
        }
        return result;
    }

    //! d / dx_dir; zero for dir >= AMREX_SPACEDIM
    Monomial derivative (int dir) const
    {
        if (dir >= AMREX_SPACEDIM || m_exponents[dir] == 0)
        {
            return Monomial{};
        }
        Monomial result{*this};
        result.m_coefficient *= result.m_exponents[dir];
        --result.m_exponents[dir];
        return result;
    }
};

//! Whether eta_c = F_c / u_c is 1/r (elements r dphi, r dz dphi, r dphi dr, r dr dz dphi); a
//! reference independent of eta_is_inverse_r
constexpr bool frame_factor_is_inverse_r (int dofSpace, int fieldDir)
{
    return (dofSpace == 1 && fieldDir == 2) || (dofSpace == 2 && fieldDir != 2) || dofSpace == 3;
}

/* A form in V^l, l = m_dofSpace, with the form values u_c (u_0 for 0- and 3-forms), called as
 * project expects it: with its frame values F_c = eta_c u_c */
struct MonomialForm
{
    int m_dofSpace{0};
    BrokenFEEC::Coordinates m_coordinates{BrokenFEEC::Coordinates::Cartesian};
    std::array<Monomial, 3> m_formValues{};

    AMREX_GPU_HOST_DEVICE amrex::Real frame_value (int fieldDir, Point const& x) const
    {
        amrex::Real const u{m_formValues[fieldDir](x)};
        return m_coordinates == BrokenFEEC::Coordinates::Cylindrical &&
                       frame_factor_is_inverse_r(m_dofSpace, fieldDir)
                   ? u / x[0]
                   : u;
    }
    AMREX_GPU_HOST_DEVICE amrex::Real operator()(AMREX_D_DECL(amrex::Real x,
                                                              amrex::Real y,
                                                              amrex::Real z)) const
    {
        return frame_value(0, Point{AMREX_D_DECL(x, y, z)});
    }
    AMREX_GPU_HOST_DEVICE amrex::Real operator()(
        Direction fieldDir, AMREX_D_DECL(amrex::Real x, amrex::Real y, amrex::Real z)) const
    {
        return frame_value(fieldDir, Point{AMREX_D_DECL(x, y, z)});
    }
};

//! The form in V^l with form values (fieldDir + 1) (x - origin)^q, q_d the highest degree of V^l
//! in direction d
inline MonomialForm space_form (BrokenFEEC::SpaceParameters const& parameters,
                                int dofSpace,
                                Point const& origin = {})
{
    MonomialForm result{dofSpace, parameters.m_coordinates};
    for (int fieldDir = 0; fieldDir < 3; ++fieldDir)
    {
        result.m_formValues[fieldDir].m_coefficient = fieldDir + 1.0;
        result.m_formValues[fieldDir].m_origin = origin;
        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
        {
            bool const isN{BrokenFEEC::Impl::spline_type(dofSpace, fieldDir, dir) ==
                           BrokenFEEC::SplineType::N};
            result.m_formValues[fieldDir].m_exponents[dir] =
                parameters.m_degree[dir] - (isN ? 0 : 1);
        }
    }
    return result;
}

//! The dual partner of a primal form (same layout)
template <BrokenFEEC::BrokenFieldC Primal>
    requires(Primal::s_sequence == Sequence::primal)
using DualOf = BrokenFEEC::BrokenField<Sequence::dual,
                                       static_cast<Form>(3 - static_cast<int>(Primal::s_form))>;

//! |a - b| <= tolerance |b| in the broken norm, for a nonzero b
template <BrokenFEEC::BrokenFieldC Field>
void expect_close (Field const& a, Field const& b, amrex::Real tolerance)
{
    Field difference{create_like(a)};
    linear_combination(difference, 1.0, a, -1.0, b);
    EXPECT_GT(norm(b), 0.0);
    EXPECT_LE(norm(difference), tolerance * norm(b));
}

//! Calls @p check(field, name) with a new field of each of the eight types
template <typename Check>
void for_all_broken_feec_forms (BrokenFEEC::BrokenFEECSpaces const& spaces, Check&& check)
{
    check(spaces.create<BrokenFEEC::PrimalZeroForm>(), "PrimalZeroForm");
    check(spaces.create<BrokenFEEC::PrimalOneForm>(), "PrimalOneForm");
    check(spaces.create<BrokenFEEC::PrimalTwoForm>(), "PrimalTwoForm");
    check(spaces.create<BrokenFEEC::PrimalThreeForm>(), "PrimalThreeForm");
    check(spaces.create<BrokenFEEC::DualZeroForm>(), "DualZeroForm");
    check(spaces.create<BrokenFEEC::DualOneForm>(), "DualOneForm");
    check(spaces.create<BrokenFEEC::DualTwoForm>(), "DualTwoForm");
    check(spaces.create<BrokenFEEC::DualThreeForm>(), "DualThreeForm");
}

} // namespace Gempic::Test::Utils

#endif // GEMPIC_BROKENFEECTESTUTILS_H_
