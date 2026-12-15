cmake_minimum_required(VERSION 3.18)
project(klfields LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)
# Apple Clang has no OpenMP of its own: use Homebrew's libomp (brew install libomp)
if(APPLE AND NOT OpenMP_CXX_FOUND)
  execute_process(COMMAND brew --prefix libomp OUTPUT_VARIABLE _libomp
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(_libomp AND EXISTS "${_libomp}/lib/libomp.dylib")
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${_libomp}/include")
    set(OpenMP_CXX_LIB_NAMES "omp")
    set(OpenMP_omp_LIBRARY "${_libomp}/lib/libomp.dylib")
    find_package(OpenMP)
  endif()
endif()
if(NOT OpenMP_CXX_FOUND)
  message(WARNING "OpenMP not found: the C++ backend will run on a single thread. "
                  "On macOS, install it with 'brew install libomp'.")
endif()

# --- CPU backend (always built) ---------------------------------------------
pybind11_add_module(_cpu ${CMAKE_CURRENT_SOURCE_DIR}/src/klfields/_core/cpu.cpp)
target_include_directories(_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/klfields/_core)
target_compile_options(_cpu PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-O3>)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_cpu PRIVATE OpenMP::OpenMP_CXX)
endif()
install(TARGETS _cpu LIBRARY DESTINATION klfields)

# The GPU backend is not compiled here: klfields/gpu.py compiles _core/kernels.hpp
# at runtime with NVRTC through CuPy (pip install klfields[cuda]), so no CUDA
# toolkit is needed at install time.
