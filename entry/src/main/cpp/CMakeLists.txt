cmake_minimum_required(VERSION 3.5.0)
project(carpal_native)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(carpal_native SHARED
    src/carpal_vision_core.cpp
    src/napi_init.cpp
)

target_include_directories(carpal_native PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(carpal_native PUBLIC
    libace_napi.z.so
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(carpal_native PRIVATE -Wno-unused-command-line-argument)
endif()
