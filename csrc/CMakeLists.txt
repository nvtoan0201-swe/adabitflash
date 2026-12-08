cmake_minimum_required(VERSION 3.18)
project(adabitflash LANGUAGES CXX)

# Build-time inputs: the checked-in PTX (regenerate with tools/build_ptx.sh).
# No CUDA toolkit is required: the runtime only links libcuda.so (driver).
set(ABF_PTX_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../adabitflash/ptx" CACHE PATH "Directory with the AdaBitFlash .ptx files")
set(ABF_PTX encode_q_kv decode_v4_4bit decode_v45_6bit prefill_b1)

set(EMBED_CPP "${CMAKE_CURRENT_BINARY_DIR}/abf_ptx_embed.cpp")
set(EMBED_DEPS "")
foreach(name ${ABF_PTX})
  list(APPEND EMBED_DEPS "${ABF_PTX_DIR}/${name}.ptx")
endforeach()
add_custom_command(
  OUTPUT ${EMBED_CPP}
  COMMAND ${CMAKE_COMMAND} -DOUT=${EMBED_CPP} -DPTX_DIR=${ABF_PTX_DIR} "-DNAMES=encode_q_kv,decode_v4_4bit,decode_v45_6bit,prefill_b1"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/embed_ptx.cmake
  DEPENDS ${EMBED_DEPS} ${CMAKE_CURRENT_SOURCE_DIR}/embed_ptx.cmake
  COMMENT "Embedding AdaBitFlash PTX")

find_library(CUDA_DRIVER_LIB NAMES cuda libcuda.so.1 PATHS /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/local/cuda/lib64/stubs REQUIRED)

add_library(adabitflash SHARED adabitflash_runtime.cpp ${EMBED_CPP})
set_target_properties(adabitflash PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
                      CXX_VISIBILITY_PRESET hidden)
target_compile_definitions(adabitflash PRIVATE ABF_BUILD)
target_compile_options(adabitflash PRIVATE -O2 -Wall -Wextra -fvisibility=hidden)
target_include_directories(adabitflash PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(adabitflash PRIVATE ${CUDA_DRIVER_LIB})

install(TARGETS adabitflash LIBRARY DESTINATION lib)
install(FILES adabitflash.h abf_params.h DESTINATION include)

option(ABF_BUILD_EXAMPLES "Build the C ABI demo" ON)
if(ABF_BUILD_EXAMPLES)
  enable_language(C)
  add_executable(abf_c_demo examples/abf_c_demo.c)
  target_link_libraries(abf_c_demo PRIVATE adabitflash ${CUDA_DRIVER_LIB} m)
  set_target_properties(abf_c_demo PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endif()
