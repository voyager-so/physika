target_sources(core PRIVATE "${yyjson_SOURCE_DIR}/src/yyjson.c" input.cpp manifest.cpp output.cpp inspect.cpp)
add_library(vsim_json INTERFACE)
target_include_directories(vsim_json INTERFACE "${yyjson_SOURCE_DIR}/src")
target_link_libraries(core PRIVATE vsim_json)
set_target_properties(core PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(physika_vsim_native SHARED python.cpp ../../solvers/liquid/surface.cpp)
target_link_libraries(physika_vsim_native PRIVATE core vsim_json)
set_target_properties(physika_vsim_native PROPERTIES PREFIX "" SUFFIX ".bin"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_link_options(physika_vsim_native PRIVATE -static-libstdc++ -static-libgcc)
endif()

add_executable(test_vsim ../../tests/vsim.cpp)
target_link_libraries(test_vsim PRIVATE core)
add_test(NAME vsim COMMAND test_vsim)
set_target_properties(test_vsim PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
physika_checked_tests()
