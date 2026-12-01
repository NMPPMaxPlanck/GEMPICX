/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_TESTVECTORS_H_
#define GEMPIC_TESTVECTORS_H_

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include <AMReX_REAL.H>

// Light vector helpers for unit tests (no AMReX data structures)
namespace Gempic::Test::Utils
{
//! n values uniformly distributed in [-1, 1], reproducible from @p seed
inline std::vector<amrex::Real> random_vector (int n, unsigned seed)
{
    std::mt19937 gen{seed};
    std::uniform_real_distribution<amrex::Real> dist{-1.0, 1.0};
    std::vector<amrex::Real> values(n);
    for (amrex::Real& x : values) x = dist(gen);
    return values;
}

inline amrex::Real max_abs (std::vector<amrex::Real> const& values)
{
    amrex::Real maximum{0.0};
    for (amrex::Real x : values) maximum = std::max(maximum, std::abs(x));
    return maximum;
}

inline amrex::Real max_abs_diff (std::vector<amrex::Real> const& a,
                                 std::vector<amrex::Real> const& b)
{
    amrex::Real maximum{0.0};
    for (size_t i = 0; i < a.size(); ++i) maximum = std::max(maximum, std::abs(a[i] - b[i]));
    return maximum;
}
} // namespace Gempic::Test::Utils

#endif // GEMPIC_TESTVECTORS_H_
