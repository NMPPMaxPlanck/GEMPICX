# Tests of the BrokenFEEC module, compiled into GtestTests (single rank).
target_sources(GtestTests PRIVATE
  BandedMatrix_test.cpp
  BrokenFEECConformingProjection_test.cpp
  BrokenFEECDerivatives_test.cpp
  BrokenFEECHodge_test.cpp
  BrokenFEECProjection_test.cpp
  BrokenFEECSpaces_test.cpp
  BrokenFEECSpline1D_test.cpp)
