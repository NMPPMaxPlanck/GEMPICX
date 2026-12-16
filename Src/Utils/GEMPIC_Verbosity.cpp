/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#include <iostream>

#include <AMReX_BLassert.H>
#include <AMReX_Print.H>

#include "GEMPIC_Config.H"
#include "GEMPIC_Verbosity.H"

namespace Gempic::Utils
{
void Verbosity::set_level (int level)
{
    GEMPIC_ALWAYS_ASSERT_WITH_MESSAGE(
        s_settable, "Verbosity level cannot be set twice or after it's been used the first time!");
    if (level < 0)
    {
        level = 0;
        amrex::Warning("Warning: Negative Verbosity level corrected to 0");
    }
    s_verbosityLevel = level;
    s_settable = false;
    amrex::Print() << "new level: " << s_verbosityLevel << '\n';
}

Verbosity::Verbosity (int level) { set_level(level); }

int Verbosity::level ()
{
    s_settable = false;
    return s_verbosityLevel;
}
} // namespace Gempic::Utils