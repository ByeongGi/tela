cmake_minimum_required(VERSION 3.28)

function(expect_error index expected)
  execute_process(COMMAND "${PROBE}" "${index}" RESULT_VARIABLE status
                  ERROR_VARIABLE error ERROR_STRIP_TRAILING_WHITESPACE TIMEOUT 15)
  if(NOT status STREQUAL "1" OR NOT error STREQUAL expected)
    message(FATAL_ERROR "Index '${index}' returned ${status}: ${error}. Expected: ${expected}")
  endif()
endfunction()

foreach(index IN ITEMS "" -1 -0 1x 2147483648)
  expect_error("${index}" "invalid device index")
endforeach()
