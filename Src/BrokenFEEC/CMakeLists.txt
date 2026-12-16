# BrokenFEEC: broken (patch-wise) spline finite element exterior calculus field solver.
target_sources(GEMPICX PRIVATE
  GEMPIC_BandedMatrix.cpp
  GEMPIC_BrokenFEECConformingProjection.cpp
  GEMPIC_BrokenFEECDerivatives.cpp
  GEMPIC_BrokenFEECHodge.cpp
  GEMPIC_BrokenFEECProjection.cpp
  GEMPIC_BrokenFEECSpaces.cpp
  GEMPIC_BrokenFEECSpline1D.cpp)

# Spline degree sets the BrokenFEEC kernels are compiled for; other sets are rejected at run time.
# Each entry of the list is one degree for all directions ("3") or AMReX_SPACEDIM comma-separated
# degrees ("3,3,2"), each in [1, 5] (maxFEECSplineDegree).
set(GEMPIC_BROKENFEEC_DEGREES "1;2;3;4;5" CACHE STRING
    "BrokenFEEC spline degrees the kernels are compiled for: list of p or p0,p1,p2 (others are an error)")

set(_sets "")
foreach(_entry IN LISTS GEMPIC_BROKENFEEC_DEGREES)
  string(REPLACE "," ";" _degrees "${_entry}")
  list(LENGTH _degrees _n)
  if(_n EQUAL 1)
    set(_single ${_degrees})
    set(_degrees "")
    foreach(_dir RANGE 1 ${AMReX_SPACEDIM})
      list(APPEND _degrees ${_single})
    endforeach()
  elseif(NOT _n EQUAL AMReX_SPACEDIM)
    message(FATAL_ERROR "GEMPIC_BROKENFEEC_DEGREES: entry '${_entry}' needs 1 or "
                        "${AMReX_SPACEDIM} degrees")
  endif()
  foreach(_p IN LISTS _degrees)
    if(NOT _p MATCHES "^[1-5]$")
      message(FATAL_ERROR "GEMPIC_BROKENFEEC_DEGREES: entry '${_entry}': degrees must be in [1, 5]")
    endif()
  endforeach()
  string(REPLACE ";" ", " _set "{{${_degrees}}}")
  list(APPEND _sets "${_set}")
endforeach()
list(REMOVE_DUPLICATES _sets)
list(LENGTH _sets GEMPIC_BROKENFEEC_N_COMPILED_DEGREES)
list(JOIN _sets ", " GEMPIC_BROKENFEEC_COMPILED_DEGREES)
message(STATUS "BrokenFEEC compiled spline degrees: ${GEMPIC_BROKENFEEC_DEGREES}")

gempic_create_and_link_cmake_constants_file(GEMPIC_BrokenFEECCompiledDegrees.H.in)
