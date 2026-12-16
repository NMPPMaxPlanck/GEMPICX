/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/

#ifndef REDUCEDDIAGS_GAUSSERROR_H_
#define REDUCEDDIAGS_GAUSSERROR_H_

#include <memory>
#include <string>

#include <Kokkos_Profiling_ScopedRegion.hpp>

#include "GEMPIC_ComputationalDomain.H"
#include "GEMPIC_FieldMethods.H"
#include "GEMPIC_FieldRegistry.H"
#include "GEMPIC_Fields.H"
#include "GEMPIC_GempicNorm.H"
#include "GEMPIC_Particle.H"
#include "GEMPIC_ParticleMeshCoupling.H"
#include "GEMPIC_Profiling.H"
#include "GEMPIC_ReducedDiagnostics.H"

namespace Gempic::Io
{
/**
 *  This class mainly contains a function that
 *  computes the field energy.
 */
template <int vdim, int degx, int degy, int degz, int ndata>
class GaussError : public ReducedDiagnostics<vdim, degx, degy, degz, ndata>
{
public:
    std::unique_ptr<Forms::DeRhamComplex::Dual3Form> m_rho;
    std::unique_ptr<Forms::DeRhamComplex::Primal1Form const> m_constE;
    std::unique_ptr<Forms::DeRhamComplex::Dual2Form> m_D;
    std::unique_ptr<Forms::DeRhamComplex::Dual3Form> m_divD;
    std::unique_ptr<Forms::DeRhamComplex::Dual2Form const> m_constD;
    std::unique_ptr<Forms::DeRhamComplex::Dual3Form const> m_constDivD;

    // Initialization value needs to be chosen so that it is unlilkely to match computed value
    amrex::Real m_rhoNorm{0.0};
    amrex::Real m_divDNorm{0.0};

    enum class ComputeMethod
    {
        missingAll,
        missingNone,
        missingDivD,
        missingD
    };
    /**
     * constructor
     * @param[in] rdName reduced diags names
     * @param[in] indexNum the index of the print field in the header
     * @param[in] isLastType is this the last type in the group?
     * @param[in] fileName default file name suggested by MultiReducedDiagnostics
     */
    GaussError (std::string const& rdName,
                int& indexNum,
                bool isLastType,
                std::string const& fileName) :
        ReducedDiagnostics<vdim, degx, degy, degz, ndata>(rdName, indexNum, isLastType, fileName)
    {
        Kokkos::Profiling::ScopedRegion region("Gempic::Io::GaussError::GaussError()");
        if (amrex::ParallelDescriptor::IOProcessor())
        {
            if (this->m_isNotRestart)
            {
                // open file
                std::ofstream ofs{this->m_path, std::ofstream::out | std::ofstream::app};
                // write header row
                if (this->m_isFirstType)
                {
                    ofs << "#";
                    ofs << "[" << ++indexNum << "]step()";
                    ofs << this->m_sep;
                    ofs << "[" << ++indexNum << "]time(s)";
                }
                ofs << this->m_sep;
                ofs << "[" << ++indexNum << "]GaussError";
                ofs << this->m_sep;
                ofs << "[" << ++indexNum << "]divDNorm";
                ofs << this->m_sep;
                ofs << "[" << ++indexNum << "]rhoNorm";
                if (this->m_isLastType)
                {
                    ofs << std::endl;
                }
                // close file
                ofs.close();
            }
        }
    }
    // end constructor

    /**
     * function to initialize data after amr levels are initialized.
     */
    void init_data (std::shared_ptr<Forms::DeRhamComplex> drc,
                    FieldRegistry const& reg,
                    bool cmf) final
    {
        Kokkos::Profiling::ScopedRegion region("Gempic::Io::GaussError::init_data()");
        ReducedDiagnostics<vdim, degx, degy, degz, ndata>::init_data(drc, reg, cmf);
        m_computeMethod = choose_computation_method(reg);
    }

    /**
     * This function computes the Gauss Error
     */
    void compute_diags (
        ComputationalDomain const& infra,
        std::vector<std::shared_ptr<Particle::ParticleSpecies<vdim, ndata>>> const& /*particles*/)
        final
    {
        Kokkos::Profiling::ScopedRegion region("Gempic::Io::GaussError::compute_diags()");

        switch (m_computeMethod)
        {
            case ComputeMethod::missingNone:
                update_data(*m_rho, *m_constDivD, infra);
                break;
            case ComputeMethod::missingD:
                hodge(*m_D, *m_constE);
                div(*m_divD, *m_D);
                update_data(*m_rho, *m_divD, infra);
                break;
            case ComputeMethod::missingDivD:
                div(*m_divD, *m_constD);
                update_data(*m_rho, *m_divD, infra);
                break;
            default:
                amrex::Abort(
                    "Gempic::Io::GaussError::compute_diags(): ComputeMethod missing all "
                    "required fields!");
                return;
        }
    }

private:
    ComputeMethod m_computeMethod;
    /**
     * Selects computation method based on missing fields and the input file switch
     * computeMissingFields
     */
    ComputeMethod choose_computation_method (FieldRegistry const& registry)
    {
        Kokkos::Profiling::ScopedRegion region(
            "Gempic::Io::GaussError::choose_computation_method()");
        using namespace Forms;
        using DRC = Forms::DeRhamComplex;
        auto const* rhoPtr = get_field_ptr_or_null<DRC::Dual3Form>(registry, "rho");
        auto const* divdPtr = get_field_ptr_or_null<DRC::Dual3Form>(registry, "divD");
        if (rhoPtr && divdPtr)
        {
            this->m_rho = std::make_unique<DRC::Dual3Form>(this->m_deRham, *rhoPtr);
            this->m_constDivD = std::make_unique<DRC::Dual3Form>(this->m_deRham, *divdPtr);
            return ComputeMethod::missingNone;
        }
        else if (this->m_computeMissingFields)
        {
            if (rhoPtr && !divdPtr)
            {
                this->m_rho = std::make_unique<DRC::Dual3Form>(this->m_deRham, *rhoPtr);

                auto const* dPtr = get_field_ptr_or_null<DRC::Dual2Form>(registry, "Dx");
                auto const* ePtr = get_field_ptr_or_null<DRC::Primal1Form>(registry, "Ex");
                if (dPtr)
                {
                    int nComps = dPtr->get_ncomp(xDir);
                    this->m_constD = std::make_unique<DRC::Dual2Form>(this->m_deRham, *dPtr);
                    this->m_divD = std::make_unique<DRC::Dual3Form>(this->m_deRham, nComps);
                    return ComputeMethod::missingDivD;
                }
                else if (ePtr)
                {
                    int nComps = ePtr->get_ncomp(xDir);
                    this->m_constE = std::make_unique<DRC::Primal1Form>(this->m_deRham, *ePtr);
                    this->m_D = std::make_unique<DRC::Dual2Form>(this->m_deRham, nComps);
                    this->m_divD = std::make_unique<DRC::Dual3Form>(this->m_deRham, nComps);
                    return ComputeMethod::missingD;
                }
                else
                {
                    GEMPIC_ERROR(
                        "divD (or D or E) not found: rho and either Dx, Dy and Dz or Ex, Ey "
                        "and Ez or divD are needed to compute "
                        "Gauss error when computeMissingFields is set");
                    return ComputeMethod::missingAll;
                }
            }
        }
        GEMPIC_ERROR(
            "rho or divD not found: rho and divD are both needed to compute Gauss error when "
            "computeMissingFields "
            "is not set");
        return ComputeMethod::missingAll; // never reached
    }

    /**
     * This function computes the Gauss error by comparing rho computed from particles with
     * div D coming from Maxwell
     */
    void update_data (Forms::DeRhamComplex::Dual3Form const& rho,
                      Forms::DeRhamComplex::Dual3Form const& divD,
                      ComputationalDomain const& infra)
    {
        Kokkos::Profiling::ScopedRegion region("Gempic::Io::GaussError::update_data()");
        constexpr int noutputs = 3;
        this->m_data.resize(noutputs, 0.0);

        amrex::Real rhoNorm = Gempic::Utils::gempic_norm(rho.m_data, infra, 2);
        amrex::Real divDNorm = Gempic::Utils::gempic_norm(divD.m_data, infra, 2);

        // Check that rho and divD have been updated
        if (std::abs(rhoNorm - m_rhoNorm) < 1e-12 || std::abs(divDNorm - m_divDNorm) < 1e-12)
        {
            amrex::Warning(
                std::format("Warning: rhoNorm: {0:e}\tdivDNorm: {1:e}\nm_rhoNorm: "
                            "{2:e}\tm_divDNorm: {3:e}\nGaussError: rho or divD may not "
                            "have been updated",
                            rhoNorm, divDNorm, m_rhoNorm, m_divDNorm));
        }
        else
        {
            m_rhoNorm = rhoNorm;
            m_divDNorm = divDNorm;
        }

        amrex::MultiFab difference(divD.m_data.boxArray(), divD.m_data.DistributionMap(),
                                   divD.m_data.nComp(), /*ngrow=*/0);
        amrex::Copy(difference, divD.m_data, /*srccomp=*/0, /*dstcomp=*/0, divD.m_data.nComp(),
                    /*nghost=*/0);
        difference.minus(rho.m_data, /*strt_comp=*/0, difference.nComp(), /*nghost=*/0);
        amrex::Real diffNorm = Gempic::Utils::gempic_norm(difference, infra, 2);

        this->m_data[0] = diffNorm;
        this->m_data[1] = divDNorm;
        this->m_data[2] = rhoNorm;
    }
};

} // namespace Gempic::Io

#endif
