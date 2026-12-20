# SPDX-License-Identifier: MIT OR Apache-2.0
# Slang's SV_DispatchThreadID is relative to the dispatch. Metal supplies
# the start of a partial grid separately, in [[grid_origin]]. Lower this at
# the Metal ABI boundary without reserving a solver buffer binding.
file(READ "${entry}.metal" source)
set(signature "(\\[\\[kernel\\]\\] void ${entry}\\([^)]*uint3 )([a-zA-Z0-9_]+)( \\[\\[(thread_position_in_grid|threadgroup_position_in_grid)\\]\\])")
string(REGEX MATCH "${signature}" matched "${source}")
if(NOT matched)
  message(FATAL_ERROR "Expected a 3D grid index in Metal kernel ${entry}")
endif()
set(index "${CMAKE_MATCH_2}")
set(args "uint3 physikaOrigin [[grid_origin]]")
set(offset "physikaOrigin")
if(CMAKE_MATCH_4 STREQUAL "threadgroup_position_in_grid")
  string(APPEND args ", uint3 physikaThreads [[threads_per_threadgroup]]")
  string(APPEND offset " / physikaThreads")
endif()
string(REPLACE "${matched}" "${matched}, ${args}" source "${source}")
string(REGEX REPLACE "(\\[\\[kernel\\]\\] void ${entry}\\([^{}]+[{])" "\\1\n    ${index} += ${offset};" result "${source}")
if(result STREQUAL source)
  message(FATAL_ERROR "Cannot apply Metal grid origin to ${entry}")
endif()
file(WRITE "${entry}.grid.metal" "${result}")
