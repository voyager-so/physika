# SPDX-License-Identifier: MIT OR Apache-2.0
# Native build tool only. Nothing from this SDK is loaded by the engine.
set(physika_slang_version 2026.21)
if(CMAKE_HOST_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "arm64")
  set(slang_platform macos-aarch64)
  set(slang_sha c3d3c959ba3e0c8fdb6c2a5cf6a471ed097ed19c41820af9fb21625779794fb2)
elseif(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64)$")
  set(slang_platform linux-x86_64-glibc-2.28)
  set(slang_sha 7b8800e7115668bfb073456ada3b20fa40718d7be41e7beec7c46c31351ba569)
elseif(CMAKE_HOST_WIN32 AND CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64)$")
  set(slang_platform windows-x86_64)
  set(slang_sha d2f4a1547f38d050aa87168bfd7379ad71aaa0a063c317ab6f727e9d8d901628)
else()
  message(FATAL_ERROR "Unsupported Slang host: ${CMAKE_HOST_SYSTEM_NAME}/${CMAKE_HOST_SYSTEM_PROCESSOR}")
endif()
set(slang_archive "slang-${physika_slang_version}-${slang_platform}.tar.gz")
set(slang_url "https://github.com/shader-slang/slang/releases/download/v${physika_slang_version}/${slang_archive}")
if(DEFINED ENV{PHYSIKA_DEPS})
  set(slang_url "$ENV{PHYSIKA_DEPS}/${slang_archive}")
endif()
FetchContent_Declare(physika_slang URL "${slang_url}" URL_HASH SHA256=${slang_sha}
  SOURCE_SUBDIR no-build)
FetchContent_MakeAvailable(physika_slang)
set(physika_slangc "${physika_slang_SOURCE_DIR}/bin/slangc${CMAKE_EXECUTABLE_SUFFIX}")
execute_process(COMMAND "${physika_slangc}" -version OUTPUT_VARIABLE version ERROR_VARIABLE stderr_version
  RESULT_VARIABLE status)
string(STRIP "${version}${stderr_version}" version)
if(NOT status EQUAL 0 OR NOT version STREQUAL physika_slang_version)
  message(FATAL_ERROR "Expected slangc ${physika_slang_version}, got '${version}' (${status})")
endif()

set(shader_inputs "${CMAKE_CURRENT_BINARY_DIR}/shader-inputs.txt")
# Seed the file before CMake records configure dependencies. Ninja then
# checks it before regenerating the graph, including PHYSIKA_BUILD and
# the commands that compile and verify shaders on a branch switch.
include("${CMAKE_CURRENT_LIST_DIR}/ShaderInputs.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${shader_inputs}")
add_custom_target(shader_inputs
  COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_LIST_DIR}/ShaderInputs.cmake"
  BYPRODUCTS "${shader_inputs}" VERBATIM)

# Use relative output names so the same command can run in a clean directory.
function(physika_kernel out source entry target)
  get_property(options SOURCE "${source}" PROPERTY SLANG_OPTIONS)
  if(target STREQUAL "spirv")
    # Optimize the fixed SPIR-V at build time to reduce cold driver work.
    list(APPEND options -O2 -fvk-use-entrypoint-name)
    set(ext spv)
  elseif(target MATCHES "^(cpp|metal)$")
    set(ext "${target}")
    if(target STREQUAL "cpp")
      list(APPEND options -DPHYSIKA_CPP)
    endif()
  else()
    message(FATAL_ERROR "Unknown Slang target ${target}")
  endif()
  set(path "${CMAKE_CURRENT_BINARY_DIR}/${entry}.${ext}")
  set(command "${physika_slangc}" "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
    -I "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../kernels" -entry "${entry}"
    -target "${target}" ${options} -o "${entry}.${ext}")
  add_custom_command(OUTPUT "${path}" COMMAND ${command}
    DEPENDS shader_inputs "${shader_inputs}" "${physika_slangc}" VERBATIM)
  set(${out}_command "${command}" PARENT_SCOPE)
  set(${out} "${path}" PARENT_SCOPE)
endfunction()
