/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECDEGREES_H_
#define GEMPIC_BROKENFEECDEGREES_H_

#include <array>
#include <cstddef>
#include <string>

#include <AMReX_SPACE.H>

#include "GEMPIC_BrokenFEECCompiledDegrees.H"
#include "GEMPIC_Config.H"

namespace Gempic::BrokenFEEC
{
//! Largest supported spline degree (size of the 1/m table of inverse_small_int; tested up to it)
inline constexpr int maxFEECSplineDegree{5};

using SplineDegrees = std::array<int, AMREX_SPACEDIM>;

//! From the CMake list GEMPIC_BROKENFEEC_DEGREES
inline constexpr std::array<SplineDegrees, GEMPIC_BROKENFEEC_N_COMPILED_DEGREES> compiledDegrees{
    {GEMPIC_BROKENFEEC_COMPILED_DEGREES}};

//! nvcc cannot name kernels whose enclosing function has a class-type template argument
//! (SplineDegrees)
template <int... p>
struct StaticDegrees
{
    static_assert(sizeof...(p) == AMREX_SPACEDIM, "StaticDegrees: one degree per direction");
    static constexpr SplineDegrees s_value{p...};
};

namespace Impl
{
inline std::string to_string (SplineDegrees const& degrees)
{
    std::string result{"("};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        result += (dir > 0 ? ", " : "") + std::to_string(degrees[dir]);
    }
    return result + ")";
}

/**
 * Calls f.template operator()<StaticDegrees<degrees...>>(); an error if degrees is not in
 * compiledDegrees. No device lambdas inside f (nvcc); call a function template or launch a
 * functor.
 */
template <std::size_t candidate = 0, typename F>
void dispatch_degrees (SplineDegrees const& degrees, F&& f)
{
    if constexpr (candidate == compiledDegrees.size())
    {
        std::string compiled;
        for (SplineDegrees const& compiledSet : compiledDegrees)
        {
            compiled += " " + to_string(compiledSet);
        }
        GEMPIC_ERROR("BrokenFEEC: spline degrees " + to_string(degrees) +
                     " are not compiled; compiled sets:" + compiled +
                     ". Add them to the CMake list GEMPIC_BROKENFEEC_DEGREES.");
    }
    else
    {
        constexpr SplineDegrees compiled{compiledDegrees[candidate]};
        if (degrees == compiled)
        {
            f.template
            operator()<StaticDegrees<AMREX_D_DECL(compiled[0], compiled[1], compiled[2])>>();
        }
        else
        {
            dispatch_degrees<candidate + 1>(degrees, f);
        }
    }
}

//! Host: calls f.template operator()<p>() for the degree p in [1, maxFEECSplineDegree] of one
//! direction (1D setup, e.g. SplineComplex1D); an error otherwise
template <int candidate = 1, typename F>
void dispatch_degree (int p, F&& f)
{
    if constexpr (candidate > maxFEECSplineDegree)
    {
        GEMPIC_ERROR("BrokenFEEC: spline degree " + std::to_string(p) + " not in [1, " +
                     std::to_string(maxFEECSplineDegree) + "]");
    }
    else if (p == candidate)
    {
        f.template operator()<candidate>();
    }
    else
    {
        dispatch_degree<candidate + 1>(p, f);
    }
}
} // namespace Impl
} // namespace Gempic::BrokenFEEC

#endif // GEMPIC_BROKENFEECDEGREES_H_
