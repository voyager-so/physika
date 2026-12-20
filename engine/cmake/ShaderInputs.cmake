# SPDX-License-Identifier: MIT OR Apache-2.0
cmake_minimum_required(VERSION 3.20...3.24)
# A restored checkout can have older mtimes than the previous branch's
# outputs. Hash the whole include tree on each build, including new files
# that shadow includes. Leave the stamp untouched on an unchanged build.
set(root "${CMAKE_CURRENT_LIST_DIR}/..")
file(GLOB_RECURSE inputs RELATIVE "${root}" "${root}/kernels/*" "${root}/tests/*.slang")
list(APPEND inputs CMakeLists.txt cmake/Slang.cmake gpu/CMakeLists.txt gpu/embed.cmake gpu/grid_origin.cmake)
set(key "")
foreach(input IN LISTS inputs)
  file(SHA256 "${root}/${input}" hash)
  string(APPEND key "${input}=${hash}\n")
endforeach()
file(CONFIGURE OUTPUT shader-inputs.txt CONTENT "@key@" @ONLY)
