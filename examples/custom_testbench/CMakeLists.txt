# Built as part of SAMpLE (SAMPLE_BUILD_EXAMPLES=ON) or on its own.
#
# In your own project, either
#   add_subdirectory(path/to/SAMpLE)          # or FetchContent
# or, after `cmake --install`,
#   find_package(SAMpLE REQUIRED)
# and then link SAMpLE::sample (online backend) or SAMpLE::sample_onnx (both backends).
cmake_minimum_required(VERSION 3.16)
project(sample_custom_testbench LANGUAGES CXX)

if(NOT TARGET SAMpLE::sample)
  find_package(SAMpLE REQUIRED)
endif()

add_executable(custom_testbench main.cpp)
target_link_libraries(custom_testbench PRIVATE SAMpLE::sample)
