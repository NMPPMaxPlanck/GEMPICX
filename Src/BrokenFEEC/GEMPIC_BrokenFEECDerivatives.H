/**************************************************************************************************
 * Copyright (c) 2021 GEMPICX                                                                     *
 * SPDX-License-Identifier: BSD-3-Clause                                                          *
 **************************************************************************************************/
#ifndef GEMPIC_BROKENFEECDERIVATIVES_H_
#define GEMPIC_BROKENFEECDERIVATIVES_H_

#include "GEMPIC_BrokenFEECSpaces.H"

namespace Gempic::BrokenFEEC
{
// Patch-wise derivatives between fields of the same spaces: interface jumps are ignored
void grad(PrimalOneForm& e, PrimalZeroForm const& phi);
void curl(PrimalTwoForm& b, PrimalOneForm const& e);
void div(PrimalThreeForm& rho, PrimalTwoForm const& b);
// The dual operators are transposes of the primal ones: grad -D^T, curl C^T, div -G^T
void grad(DualOneForm& h, DualZeroForm const& psi);
void curl(DualTwoForm& d, DualOneForm const& h);
void div(DualThreeForm& rho, DualTwoForm const& d);
} // namespace Gempic::BrokenFEEC

#endif // GEMPIC_BROKENFEECDERIVATIVES_H_
