# Build instructions for the C++ programs (CMake reads this file).
cmake_minimum_required(VERSION 3.16)
project(otsu_seg CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)        # Release = optimised (-O3), much faster
endif()
find_package(OpenCV REQUIRED)          # OpenCV: reads images, blur, connected regions

# 1) single-thread version
add_executable(otsu_seg otsu.cpp)
target_link_libraries(otsu_seg ${OpenCV_LIBS})

# 2) OpenMP (multi-thread) version
# Apple's compiler has no OpenMP built in; Homebrew's libomp provides it
# (install once with:  brew install libomp). These lines tell CMake where it is.
if(APPLE)
  execute_process(COMMAND brew --prefix libomp
                  OUTPUT_VARIABLE LIBOMP_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
  set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
  set(OpenMP_CXX_LIB_NAMES "omp")
  set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.dylib")
endif()
find_package(OpenMP REQUIRED)
add_executable(otsu_parallel otsu_parallel.cpp)
target_link_libraries(otsu_parallel ${OpenCV_LIBS} OpenMP::OpenMP_CXX)