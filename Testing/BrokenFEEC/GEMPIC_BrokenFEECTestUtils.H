/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECTESTUTILS_H_
#define GEMPIC_BROKENFEECTESTUTILS_H_

#include <array>
#include <string>

#include "GEMPIC_BrokenFEECSpaces.H"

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
