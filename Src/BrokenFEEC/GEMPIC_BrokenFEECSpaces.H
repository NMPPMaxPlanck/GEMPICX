/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECSPACES_H_
#define GEMPIC_BROKENFEECSPACES_H_

#include <array>
#include <cmath>
#include <concepts>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_IntVect.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Periodicity.H>
#include <AMReX_REAL.H>
#include <AMReX_Random.H>

#include "GEMPIC_BrokenFEECSpline1D.H"
#include "GEMPIC_Config.H"
#include "GEMPIC_Parameters.H"

namespace Gempic::BrokenFEEC
{
namespace Impl
{
class MassMatrices;
} // namespace Impl

//! Cylindrical: (x_0, x_1, x_2) = (r, z, phi), with r_min > 0 (the axis is excluded); the weight
//! 1/r of the mass matrices needs r_min >= one cell width (an error in the constructor of the
//! spaces)
enum class Coordinates
{
    Cartesian,
    Cylindrical
};

//! nCells is per patch. Non-periodic directions are PEC. momentDegree r: the conforming projection
//! preserves the moments of tensor degree <= r per patch (r = -1: plain averaging).
struct SpaceParameters
{
    std::array<amrex::Real, AMREX_SPACEDIM> m_domainLo{};
    std::array<amrex::Real, AMREX_SPACEDIM> m_domainHi{};
    std::array<bool, AMREX_SPACEDIM> m_isPeriodic{};
    std::array<int, AMREX_SPACEDIM> m_nPatches{};
    std::array<int, AMREX_SPACEDIM> m_nCells{};
    std::array<int, AMREX_SPACEDIM> m_degree{};
    Coordinates m_coordinates{Coordinates::Cartesian};
    int m_momentDegree{-1};
};

//! Input keys (only the first AMREX_SPACEDIM entries are read): BrokenFEEC.nPatches, nCells,
//! splineDegree; BrokenFEEC.coordinates (Cartesian, the default, or Cylindrical);
//! BrokenFEEC.momentDegree (default -1);
//! ComputationalDomain.domainLo, domainHi, isPeriodic. Values are checked by validate().
SpaceParameters read_space_parameters(Io::Parameters& params);

//! Error if invalid
void validate(SpaceParameters const& parameters);

//! Error if there are fewer than one box per MPI process (no idle processes)
void check_ranks(int nBoxes);

/**
 * Patch layout shared by all fields, and the factory of the field types. Box i of every field is
 * patch i: in a grid direction with N splines a field direction is nodal (N_el + p nodes per
 * patch), with D splines cell-centred (N_el + p - 1).
 *
 * Do not apply FillBoundary, OverrideSync etc. to field MultiFabs: they overwrite the separate
 * copies of interface DOFs.
 *
 * Must be owned by a shared_ptr (std::make_shared<BrokenFEECSpaces const>(...)): the fields share
 * the spaces they were created from.
 */
class BrokenFEECSpaces : public std::enable_shared_from_this<BrokenFEECSpaces>
{
public:
    explicit BrokenFEECSpaces(Io::Parameters& params);
    explicit BrokenFEECSpaces(SpaceParameters const& parameters);
    BrokenFEECSpaces(BrokenFEECSpaces const&) = delete;
    BrokenFEECSpaces& operator=(BrokenFEECSpaces const&) = delete;
    ~BrokenFEECSpaces();

    SpaceParameters const& parameters () const { return m_parameters; }
    Coordinates coordinates () const { return m_parameters.m_coordinates; }
    bool is_periodic (int dir) const { return m_parameters.m_isPeriodic[dir]; }
    int n_patches (int dir) const { return m_parameters.m_nPatches[dir]; }
    int n_cells (int dir) const { return m_parameters.m_nCells[dir]; }
    int degree (int dir) const { return m_parameters.m_degree[dir]; }
    int moment_degree () const { return m_parameters.m_momentDegree; }
    //! Basis functions per patch in direction @p dir: N_el + p (N) or N_el + p - 1 (D)
    int n_basis (SplineType splineType, int dir) const
    {
        return n_cells(dir) + degree(dir) - (splineType == SplineType::N ? 0 : 1);
    }
    amrex::Real patch_length (int dir) const
    {
        return (m_parameters.m_domainHi[dir] - m_parameters.m_domainLo[dir]) / n_patches(dir);
    }
    //! The 1D splines of direction @p dir on the reference patch [0, 1]
    SplineComplex1D const& spline (int dir) const { return m_splines[dir]; }
    //! The 1D mass matrices of the Hodge operator (GEMPIC_BrokenFEECHodge.H)
    Impl::MassMatrices const& mass_matrices () const { return *m_massMatrices; }
    //! The moment stencil of direction @p dir for moment_degree() (conforming projections)
    MomentStencil const& moment_stencil (int dir) const { return m_momentStencils[dir]; }

    //! One cell per patch
    amrex::BoxArray const& patch_array () const { return m_patchArray; }
    //! Box i is patch i with one cell per D and one node per N basis function
    amrex::BoxArray const& box_array () const { return m_boxArray; }
    amrex::DistributionMapping const& distribution_mapping () const
    {
        return m_distributionMapping;
    }
    //! Periodicity of the index space of box_array() (also valid for nodal boxes)
    amrex::Periodicity periodicity() const;

    amrex::IntVect patch_index (int boxIndex) const
    {
        amrex::Box const patch{m_patchArray[boxIndex]};
        return patch.smallEnd();
    }

    //! Values uninitialized; the label names the field in output, anonymous fields (work vectors)
    //! need none
    template <typename Field>
    Field create (std::string const& label = "") const
    {
        return Field{label, shared_from_this()};
    }

private:
    SpaceParameters m_parameters;
    amrex::BoxArray m_patchArray;
    amrex::BoxArray m_boxArray;
    amrex::DistributionMapping m_distributionMapping;
    std::vector<SplineComplex1D> m_splines;
    std::unique_ptr<Impl::MassMatrices const> m_massMatrices;
    std::array<MomentStencil, AMREX_SPACEDIM> m_momentStencils{};
};

namespace Impl
{
//! l of the spline space V^l that holds the DOFs of a (sequence, form) field: a primal l-form is in
//! V^l, a dual k-form is the dual of V^(3-k)
constexpr int dof_space (Sequence sequence, Form form)
{
    return sequence == Sequence::primal ? static_cast<int>(form) : 3 - static_cast<int>(form);
}

constexpr SplineType spline_type (int dofSpace, int fieldDir, int dir)
{
    switch (dofSpace)
    {
        case 0:
            return SplineType::N;
        case 1:
            return dir == fieldDir ? SplineType::D : SplineType::N;
        case 2:
            return dir == fieldDir ? SplineType::N : SplineType::D;
        case 3:
            return SplineType::D;
        default:
            // Called in device kernels: GEMPIC_ERROR is host only
            amrex::Abort("BrokenFEEC: dofSpace must be 0, 1, 2 or 3");
            return SplineType::D;
    }
}

//! Whether the frame factor eta_c of field direction @p fieldDir of V^l is 1/r in cylindrical
//! coordinates (else 1): the form value in (r, z, phi) is u_c = F_c / eta_c of the frame value
//! F_c, with the line element r dphi, the areas r dz dphi, r dr dphi and the volume r dr
//! dz dphi
constexpr bool eta_is_inverse_r (int dofSpace, int fieldDir)
{
    switch (dofSpace)
    {
        case 0:
            return false;
        case 1:
            return fieldDir == 2;
        case 2:
            return fieldDir != 2;
        case 3:
            return true;
        default:
            GEMPIC_ERROR("BrokenFEEC: dofSpace must be 0, 1, 2 or 3");
            return false;
    }
}
} // namespace Impl

//! One MultiFab per field direction. Interface DOFs are duplicated in each patch box; the
//! operations act on every copy independently. Use the aliases below.
template <Sequence sequence, Form form>
class BrokenField
{
public:
    static constexpr Sequence s_sequence{sequence};
    static constexpr Form s_form{form};
    static constexpr int s_nDirections{form == Form::zero || form == Form::three ? 1 : 3};

    static constexpr SplineType spline_type (int fieldDir, int dir)
    {
        return Impl::spline_type(Impl::dof_space(sequence, form), fieldDir, dir);
    }

    BrokenFEECSpaces const& spaces () const { return *m_spaces; }
    std::string const& label () const { return m_label; }
    amrex::MultiFab& multi_fab (int fieldDir = 0) { return m_data[fieldDir]; }
    amrex::MultiFab const& multi_fab (int fieldDir = 0) const { return m_data[fieldDir]; }

private:
    friend class BrokenFEECSpaces;

    BrokenField(std::string const& label, std::shared_ptr<BrokenFEECSpaces const> spaces) :
        m_label{label}, m_spaces{std::move(spaces)}
    {
        for (int fieldDir = 0; fieldDir < s_nDirections; ++fieldDir)
        {
            amrex::IndexType type{};
            for (int dir = 0; dir < AMREX_SPACEDIM; ++dir)
            {
                if (spline_type(fieldDir, dir) == SplineType::N)
                {
                    type.setType(dir, amrex::IndexType::NODE);
                }
            }
            int numComp{1};
            int numGhost{0};
            m_data[fieldDir].define(amrex::convert(m_spaces->box_array(), type),
                                    m_spaces->distribution_mapping(), numComp, numGhost);
        }
    }

    std::string m_label;
    std::array<amrex::MultiFab, s_nDirections> m_data;
    std::shared_ptr<BrokenFEECSpaces const> m_spaces;
};

using PrimalZeroForm = BrokenField<Sequence::primal, Form::zero>;
using PrimalOneForm = BrokenField<Sequence::primal, Form::one>;
using PrimalTwoForm = BrokenField<Sequence::primal, Form::two>;
using PrimalThreeForm = BrokenField<Sequence::primal, Form::three>;
using DualThreeForm = BrokenField<Sequence::dual, Form::three>; //!< dual of V^0
using DualTwoForm = BrokenField<Sequence::dual, Form::two>;     //!< dual of V^1
using DualOneForm = BrokenField<Sequence::dual, Form::one>;     //!< dual of V^2
using DualZeroForm = BrokenField<Sequence::dual, Form::zero>;   //!< dual of V^3

namespace Impl
{
template <typename T>
struct IsBrokenField : std::false_type
{
};
template <Sequence sequence, Form form>
struct IsBrokenField<BrokenField<sequence, form>> : std::true_type
{
};
} // namespace Impl

template <typename T>
concept BrokenFieldC = Impl::IsBrokenField<std::remove_cvref_t<T>>::value;

//! Values uninitialized, on the spaces of @p field; anonymous (empty label) unless @p label is
//! given. A free function, not a hidden friend: nvcc drops the default arguments of friends.
template <BrokenFieldC Field>
Field create_like (Field const& field, std::string const& label = "")
{
    return field.spaces().template create<Field>(label);
}

//! PrimalForm<l> and DualForm<3-l> (either order): dual spaces of each other, same layout
template <typename A, typename B>
concept MutualDual = BrokenFieldC<A> && BrokenFieldC<B> &&
                     (std::remove_cvref_t<A>::s_sequence != std::remove_cvref_t<B>::s_sequence) &&
                     (static_cast<int>(std::remove_cvref_t<A>::s_form) +
                          static_cast<int>(std::remove_cvref_t<B>::s_form) ==
                      3);

//! @p B is the type @p A or its dual partner (same layout)
template <typename B, typename A>
concept SameLayout =
    BrokenFieldC<A> &&
    (std::same_as<std::remove_cvref_t<B>, std::remove_cvref_t<A>> || MutualDual<A, B>);

namespace Impl
{
/* Fields of one spaces object (one discrete complex, e.g. one level) have box i = patch i on the
 * same rank; with SameLayout also the same BoxArray. Fields of different spaces must not be mixed,
 * even if their layouts coincide. */
template <BrokenFieldC A, BrokenFieldC B>
void check_same_spaces (A const& a, B const& b)
{
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(&a.spaces() == &b.spaces(),
                                      "BrokenFEEC: the fields are not fields of the same spaces");
}
} // namespace Impl

template <BrokenFieldC A, SameLayout<A> B>
void copy (A& a, B const& b)
{
    Impl::check_same_spaces(a, b);
    int srcComp{0};
    int dstComp{0};
    int numComp{1};
    int numGhost{0};
    for (int fieldDir = 0; fieldDir < A::s_nDirections; ++fieldDir)
    {
        amrex::MultiFab::Copy(a.multi_fab(fieldDir), b.multi_fab(fieldDir), srcComp, dstComp,
                              numComp, numGhost);
    }
}

//! result = a * x + b * y
template <BrokenFieldC R, SameLayout<R> X, SameLayout<R> Y>
void linear_combination (R& result, amrex::Real a, X const& x, amrex::Real b, Y const& y)
{
    Impl::check_same_spaces(result, x);
    Impl::check_same_spaces(result, y);
    int srcComp{0};
    int dstComp{0};
    int numComp{1};
    int numGhost{0};
    for (int fieldDir = 0; fieldDir < R::s_nDirections; ++fieldDir)
    {
        amrex::MultiFab::LinComb(result.multi_fab(fieldDir), a, x.multi_fab(fieldDir), srcComp, b,
                                 y.multi_fab(fieldDir), srcComp, dstComp, numComp, numGhost);
    }
}

template <BrokenFieldC A, SameLayout<A> B>
void operator+=(A& a, B const& b)
{
    linear_combination(a, 1.0, a, 1.0, b);
}

template <BrokenFieldC A, SameLayout<A> B>
void operator-=(A& a, B const& b)
{
    linear_combination(a, 1.0, a, -1.0, b);
}

template <BrokenFieldC A>
void operator*=(A& a, amrex::Real factor)
{
    for (int fieldDir = 0; fieldDir < A::s_nDirections; ++fieldDir)
    {
        a.multi_fab(fieldDir).mult(factor);
    }
}

template <BrokenFieldC A, SameLayout<A> B>
amrex::Real dot_product (A const& a, B const& b)
{
    Impl::check_same_spaces(a, b);
    amrex::Real result{0.0};
    int srcComp{0};
    int numComp{1};
    int numGhost{0};
    for (int fieldDir = 0; fieldDir < A::s_nDirections; ++fieldDir)
    {
        result += amrex::MultiFab::Dot(a.multi_fab(fieldDir), srcComp, b.multi_fab(fieldDir),
                                       srcComp, numComp, numGhost);
    }
    return result;
}

template <BrokenFieldC A>
amrex::Real norm (A const& a)
{
    return std::sqrt(dot_product(a, a));
}

template <BrokenFieldC A>
void fill_constant (A& a, amrex::Real value)
{
    for (int fieldDir = 0; fieldDir < A::s_nDirections; ++fieldDir)
    {
        a.multi_fab(fieldDir).setVal(value);
    }
}

template <BrokenFieldC A>
void fill_zero (A& a)
{
    fill_constant(a, 0.0);
}

template <BrokenFieldC A>
void fill_random (A& a)
{
    for (int fieldDir = 0; fieldDir < A::s_nDirections; ++fieldDir)
    {
        amrex::MultiFab& mf{a.multi_fab(fieldDir)};
        for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi)
        {
            amrex::Array4<amrex::Real> const values{mf.array(mfi)};
            amrex::ParallelForRNG(
                mfi.validbox(),
                [=] AMREX_GPU_DEVICE(int i, int j, int k, amrex::RandomEngine const& gen) noexcept
                { values(i, j, k) = amrex::Random(gen); });
        }
    }
}
} // namespace Gempic::BrokenFEEC

#endif // GEMPIC_BROKENFEECSPACES_H_
