# Header files (all directories. Add here if you create a new one)
list(APPEND GEMPICX_HEADER_DIRECTORIES
     "Src"
     "Src/AMR"
     "Src/BrokenFEEC"
     "Src/FieldSolvers"
     "Src/FieldSolvers/Poisson"
     "Src/FieldSolvers/Quasineutral"
     "Src/FieldSolvers/DKQuasineutral"
     "Src/FieldSolvers/VlasovMaxwellSemiImplicit"
     "Src/Filter"
     "Src/Forms"
     "Src/Forms/FDDeRhamComplex"
     "Src/HyperbolicSolvers"
     "Src/Io"
     "Src/Io/Diagnostics"
     "Src/Io/Diagnostics/FullDiagnostics"
     "Src/Io/Diagnostics/FullDiagnostics/DiagnosticOutputProcessors"
     "Src/Io/Diagnostics/FullDiagnostics/FlushFormats"
     "Src/Io/Diagnostics/ReducedDiagnostics"
     "Src/Io/Parameters"
     "Src/Io/Profiling"
     "Src/Particle"
     "Src/ParticleMeshCoupling"
     "Src/TimeLoop"
     "Src/Utils")
list(TRANSFORM GEMPICX_HEADER_DIRECTORIES PREPEND "${PROJECT_SOURCE_DIR}/")

target_include_directories(GEMPICX PUBLIC
                           ${GEMPICX_HEADER_DIRECTORIES})

gempic_create_and_link_cmake_constants_file(GEMPIC_Config.H.in)

target_sources(GEMPICX
                PRIVATE
                  GEMPIC_Initialize.cpp
                  GEMPIC_ComputationalDomain.cpp)

add_subdirectory(AMR)
add_subdirectory(BrokenFEEC)
add_subdirectory(FieldSolvers)
add_subdirectory(Filter)
add_subdirectory(Forms)
add_subdirectory(Io)
add_subdirectory(Particle)
add_subdirectory(TimeLoop)
add_subdirectory(Utils)
