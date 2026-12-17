/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <cstdint>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>

#include "GEMPIC_ComputationalDomain.H"
#include "GEMPIC_FDDeRhamComplex.H"
#include "GEMPIC_Parameters.H"
#include "GEMPIC_Particle.H"
#include "GEMPIC_ParticleMeshCoupling.H"
#include "TestUtils/GEMPIC_TestUtils.H"

using namespace Gempic;

namespace
{
constexpr unsigned int vDim{3};
using Species = Particle::ParticleSpecies<vDim>;

// Order of the particle ids in every box, to see whether the sort reordered the particles
std::vector<std::vector<std::uint64_t>> id_order (Species& species)
{
    std::vector<std::vector<std::uint64_t>> result;
    for (auto& particleGrid : species)
    {
        auto const& ids = particleGrid.GetStructOfArrays().GetIdCPUData();
        long const np = particleGrid.numParticles();
        result.emplace_back(np);
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, ids.begin(), ids.begin() + np,
                         result.back().begin());
    }
    return result;
}

// Sorting only reorders the particles, so the deposited charge density is the same up to the
// order of the additions. The particles are added in random order, so the sort must reorder them
// on GPUs. CPU builds ignore sortIntervalGPU and must leave the order unchanged.
TEST(ParticleSortTest, SortKeepsDepositedDensity)
{
    Io::Parameters params{};
    // Step 2 sorts with this interval but not with the default 10, step 1 with neither
    params.set("Particle.sortIntervalGPU", 2);
    ComputationalDomain infra{Gempic::Test::Utils::get_default_compdom()};
    constexpr int degree{1};
    constexpr int hodgeDegree{2};
    auto deRham = std::make_shared<Forms::FDDeRhamComplex>(infra, hodgeDegree, degree);
    Forms::DeRhamField<Forms::Grid::dual, Forms::Space::cell> rho(deRham);
    std::vector<std::shared_ptr<Species>> particles{std::make_shared<Species>(1.0, 1.0, infra)};

    constexpr size_t numParticles{1000};
    std::mt19937 gen(42);
    std::uniform_real_distribution<amrex::Real> unit(0.0, 1.0);
    amrex::Array<amrex::GpuArray<amrex::Real, AMREX_SPACEDIM>, numParticles> positions;
    amrex::Array<amrex::Real, numParticles> weights;
    for (size_t i = 0; i < numParticles; ++i)
    {
        for (int d = 0; d < AMREX_SPACEDIM; ++d)
        {
            positions[i][d] =
                infra.geometry().ProbLo(d) + unit(gen) * infra.geometry().ProbLength(d);
        }
        weights[i] = unit(gen);
    }
    Gempic::Test::Utils::add_single_particles(particles[0].get(), infra, weights, positions);
    particles[0]->Redistribute();

    ParticleMeshCoupling::deposit_particle_density<degree, degree, degree>(rho, particles, infra);
    amrex::MultiFab rhoUnsorted(rho.m_data.boxArray(), rho.m_data.DistributionMap(),
                                rho.m_data.nComp(), 0);
    amrex::MultiFab::Copy(rhoUnsorted, rho.m_data, 0, 0, rho.m_data.nComp(), 0);
    auto const orderUnsorted = id_order(*particles[0]);

    particles[0]->sort_if_due(1);
    EXPECT_EQ(orderUnsorted, id_order(*particles[0]));
    particles[0]->sort_if_due(2);
#ifdef AMREX_USE_GPU
    EXPECT_NE(orderUnsorted, id_order(*particles[0]));
#else
    EXPECT_EQ(orderUnsorted, id_order(*particles[0]));
#endif
    ParticleMeshCoupling::deposit_particle_density<degree, degree, degree>(rho, particles, infra);
    amrex::Real const maxRho{rhoUnsorted.norm0()};
    ASSERT_GT(maxRho, 0.0);
    amrex::MultiFab::Subtract(rhoUnsorted, rho.m_data, 0, 0, rho.m_data.nComp(), 0);
    // Every contribution to a node is non-negative (positive charge and weights, non-negative
    // splines), so reordering a sum of at most numParticles terms changes it by at most
    // 2 * numParticles * eps relative to the sum
    amrex::Real const tol{2 * numParticles * std::numeric_limits<amrex::Real>::epsilon() * maxRho};
    EXPECT_LE(rhoUnsorted.norm0(), tol);
}
} // namespace
