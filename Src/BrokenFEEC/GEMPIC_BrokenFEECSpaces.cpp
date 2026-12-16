/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <cmath>
#include <string>

#include <AMReX_ParallelContext.H>

#include "GEMPIC_BrokenFEECHodge.H"
#include "GEMPIC_BrokenFEECSpaces.H"

namespace Gempic::BrokenFEEC
{
namespace
{
std::string direction_message (std::string const& key, int dir)
{
    return key + " in direction " + std::to_string(dir);
}
} // namespace

SpaceParameters read_space_parameters (Io::Parameters& params)
{
    SpaceParameters result{};
    params.get("BrokenFEEC.nPatches", result.m_nPatches);
    params.get("BrokenFEEC.nCells", result.m_nCells);
    params.get("BrokenFEEC.splineDegree", result.m_degree);
    std::string coordinates{"Cartesian"};
    params.get_or_set("BrokenFEEC.coordinates", coordinates);
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(coordinates == "Cartesian" || coordinates == "Cylindrical",
                                      "BrokenFEEC.coordinates = " + coordinates +
                                          " is not supported (Cartesian or Cylindrical).");
    result.m_coordinates =
        coordinates == "Cylindrical" ? Coordinates::Cylindrical : Coordinates::Cartesian;
    params.get_or_set("BrokenFEEC.momentDegree", result.m_momentDegree);
    params.get("ComputationalDomain.domainLo", result.m_domainLo);
    params.get("ComputationalDomain.domainHi", result.m_domainHi);
    std::array<int, AMREX_SPACEDIM> isPeriodic{};
    params.get("ComputationalDomain.isPeriodic", isPeriodic);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        result.m_isPeriodic[dir] = isPeriodic[dir] != 0;
    }
    return result;
}

void validate (SpaceParameters const& parameters)
{
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
        parameters.m_momentDegree >= -1 && parameters.m_momentDegree <= maxFEECSplineDegree,
        "BrokenFEEC.momentDegree must be in [-1, " + std::to_string(maxFEECSplineDegree) + "].");
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
            parameters.m_nPatches[dir] >= 1,
            direction_message("BrokenFEEC.nPatches", dir) + " must be at least 1.");
        GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
            parameters.m_nCells[dir] >= 1,
            direction_message("BrokenFEEC.nCells", dir) + " must be at least 1.");
        GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
            parameters.m_degree[dir] >= 1 && parameters.m_degree[dir] <= maxFEECSplineDegree,
            direction_message("BrokenFEEC.splineDegree", dir) + " must be between 1 and " +
                std::to_string(maxFEECSplineDegree) + ".");
        GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(parameters.m_domainHi[dir] > parameters.m_domainLo[dir],
                                          direction_message("ComputationalDomain.domainHi", dir) +
                                              " must be larger than ComputationalDomain.domainLo.");
        int const r{parameters.m_momentDegree};
        GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
            parameters.m_nCells[dir] + parameters.m_degree[dir] >= r + 3,
            "BrokenFEEC.momentDegree = " + std::to_string(r) + " needs " +
                direction_message("nCells + splineDegree", dir) + " >= " + std::to_string(r + 3) +
                ".");
    }
    if (parameters.m_coordinates == Coordinates::Cylindrical)
    {
        GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(parameters.m_domainLo[0] > 0,
                                          "Cylindrical coordinates exclude the axis: "
                                          "ComputationalDomain.domainLo[0] = r_min must be "
                                          "positive.");
#if AMREX_SPACEDIM == 3
        if (parameters.m_isPeriodic[2])
        {
            // A periodic phi closes the circle after m_s periods
            amrex::Real const length{parameters.m_domainHi[2] - parameters.m_domainLo[2]};
            amrex::Real const nPeriods{std::round(2 * M_PI / length)};
            GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
                nPeriods >= 1 && std::abs(nPeriods * length - 2 * M_PI) <= 1e-12 * 2 * M_PI,
                "Cylindrical coordinates with periodic phi: the phi length must be 2 pi / m_s for "
                "an integer m_s >= 1.");
        }
#endif
    }
}

void check_ranks (int nBoxes)
{
    int const nRanks{amrex::ParallelContext::NProcsAll()};
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
        nBoxes >= nRanks,
        "BrokenFEEC has " + std::to_string(nBoxes) + " patches (one box each) for " +
            std::to_string(nRanks) +
            " MPI processes. Increase BrokenFEEC.nPatches or reduce the number of processes.");
}

BrokenFEECSpaces::BrokenFEECSpaces (Io::Parameters& params) :
    BrokenFEECSpaces{read_space_parameters(params)}
{
}

BrokenFEECSpaces::BrokenFEECSpaces (SpaceParameters const& parameters) : m_parameters{parameters}
{
    validate(m_parameters);
    m_patchArray =
        amrex::BoxArray{amrex::Box{amrex::IntVect{0}, amrex::IntVect{m_parameters.m_nPatches} - 1}};
    m_patchArray.maxSize(1);
    check_ranks(static_cast<int>(m_patchArray.size()));
    m_distributionMapping = amrex::DistributionMapping{m_patchArray};

    amrex::IntVect cellsPerPatch{};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        cellsPerPatch[dir] = n_basis(SplineType::D, dir);
    }
    m_boxArray = m_patchArray;
    m_boxArray.refine(cellsPerPatch);

    m_splines.reserve(AMREX_SPACEDIM);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        m_splines.emplace_back(n_cells(dir), degree(dir));
    }
    m_massMatrices = std::make_unique<Impl::MassMatrices const>(*this);
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        m_momentStencils[dir] = m_splines[dir].moment_stencil(moment_degree());
    }
}

BrokenFEECSpaces::~BrokenFEECSpaces() = default;

amrex::Periodicity BrokenFEECSpaces::periodicity () const
{
    amrex::IntVect period{0};
    for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
    {
        period[dir] = is_periodic(dir) ? n_patches(dir) * n_basis(SplineType::D, dir) : 0;
    }
    return amrex::Periodicity{period};
}
} // namespace Gempic::BrokenFEEC
