/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECHELPERS_H_
#define GEMPIC_BROKENFEECHELPERS_H_

#include <span>
#include <vector>

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_MultiFab.H>

namespace Gempic::BrokenFEEC::Impl
{
//! Resizes @p device to the size of @p host and copies @p host into it
template <typename T>
void to_device (amrex::Gpu::DeviceVector<T>& device, std::vector<T> const& host)
{
    device.resize(host.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), device.begin());
}

/**
 * Calls op(boxLo, line, stride) on every line in direction @p dir of every box of @p mf, one thread
 * per line in one launch: line[0], line[stride], ... are the values of the line, boxLo is the
 * smallest index of its box in direction @p dir. All boxes have the same shape (one patch each) and
 * no ghost cells.
 */
template <typename Op>
void for_each_line (amrex::MultiFab& mf, int dir, Op const& op)
{
    amrex::IntVect const length{mf.box(0).length()};
    int const lineLength{length[dir]};
    long const linesPerBox{mf.box(0).numPts() / lineLength};
    long const nLines{linesPerBox * mf.local_size()};
    auto const arrays{mf.arrays()};
    amrex::ParallelFor(nLines,
                       [=] AMREX_GPU_DEVICE(long line) noexcept
                       {
                           amrex::Array4<amrex::Real> const values{arrays[line / linesPerBox]};
                           // The first index of the line: the line number within the box runs over
                           // the other directions
                           amrex::IntVect const boxLo{amrex::lbound_iv(amrex::Box{values})};
                           amrex::IntVect first{boxLo};
                           long rest{line % linesPerBox};
                           for (int otherDir = 0; otherDir < AMREX_SPACEDIM; ++otherDir)
                           {
                               if (otherDir != dir)
                               {
                                   first[otherDir] += static_cast<int>(rest % length[otherDir]);
                                   rest /= length[otherDir];
                               }
                           }
                           int const stride{static_cast<int>(dir == 0   ? values.get_stride<0>()
                                                             : dir == 1 ? values.get_stride<1>()
                                                                        : values.get_stride<2>())};
                           std::span<amrex::Real> const lineValues{
                               values.ptr(first),
                               static_cast<std::size_t>((lineLength - 1) * stride + 1)};
                           op(boxLo[dir], lineValues, stride);
                       });
}
} // namespace Gempic::BrokenFEEC::Impl

#endif // GEMPIC_BROKENFEECHELPERS_H_
