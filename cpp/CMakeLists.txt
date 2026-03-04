cmake_minimum_required(VERSION 3.16)
project(vo_core_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(vo_core_cpp vo_core.cpp)

if (MSVC)
  target_compile_options(vo_core_cpp PRIVATE /O2)
else()
  target_compile_options(vo_core_cpp PRIVATE -O3)
endif()
