find_package(Python3 3.11 REQUIRED)

execute_process(COMMAND mpirun -np 1 ${TEST_EXECUTABLE}
                RESULT_VARIABLE ERROR_CODE)
if(ERROR_CODE)
  message(FATAL_ERROR "Executable '${TEST_EXECUTABLE}' failed to run!")
endif()
execute_process(COMMAND ${Python3_EXECUTABLE} ${PYTHON_TEST}
                RESULT_VARIABLE ERROR_CODE)
if(ERROR_CODE)
  message(FATAL_ERROR "Test failed!")
endif()
