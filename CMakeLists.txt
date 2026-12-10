cmake_minimum_required(VERSION 3.22)

project(pyscf_ifdft LANGUAGES C)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(IFXC_MODEL_BLAS "Require accelerated libifxc model matrix products" ON)
set(IFXC_BLAS_VENDOR "AUTO" CACHE STRING "Model BLAS provider: AUTO, MKL, or OpenBLAS")
set_property(CACHE IFXC_BLAS_VENDOR PROPERTY STRINGS AUTO MKL OpenBLAS)
option(IFDFT_RELEASE_WHEEL "Require verified OpenBLAS for a redistributable CI wheel" OFF)
if(IFDFT_RELEASE_WHEEL AND (NOT IFXC_MODEL_BLAS OR NOT IFXC_BLAS_VENDOR STREQUAL "OpenBLAS"))
  message(FATAL_ERROR "Release wheels require IFXC_MODEL_BLAS=ON and IFXC_BLAS_VENDOR=OpenBLAS")
endif()

set(BUILD_TESTING OFF CACHE BOOL "Disable libifxc tests when vendored" FORCE)
set(IFDFT_LIBIFXC_GIT_REPOSITORY "https://github.com/Dayou-Zhang/libifxc.git"
  CACHE STRING "Git URL for the libifxc dependency")
set(IFDFT_LIBIFXC_GIT_TAG "6ca1e26bc6c10255e80ef4dbf1b5f1ddb88fa784"
  CACHE STRING "Pinned libifxc revision")

if(DEFINED ENV{IFDFT_LIBIFXC_SOURCE_DIR})
  if(NOT EXISTS "$ENV{IFDFT_LIBIFXC_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
      "IFDFT_LIBIFXC_SOURCE_DIR does not point to a libifxc source tree: "
      "$ENV{IFDFT_LIBIFXC_SOURCE_DIR}")
  endif()
  add_subdirectory("$ENV{IFDFT_LIBIFXC_SOURCE_DIR}" libifxc-build EXCLUDE_FROM_ALL)
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/pyscf/lib/deps/libifxc/CMakeLists.txt")
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/pyscf/lib/deps/libifxc" libifxc-build EXCLUDE_FROM_ALL)
else()
  find_package(IFXC 3.0 CONFIG QUIET)
  if(NOT TARGET IFXC::ifxc AND NOT TARGET ifxc)
    include(FetchContent)
    FetchContent_Declare(libifxc
      GIT_REPOSITORY "${IFDFT_LIBIFXC_GIT_REPOSITORY}"
      GIT_TAG "${IFDFT_LIBIFXC_GIT_TAG}"
    )
    FetchContent_MakeAvailable(libifxc)
    set_property(DIRECTORY "${libifxc_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
  endif()
endif()

include(cmake/CheckIFXCBLAS.cmake)
ifdft_check_ifxc_blas()
include(cmake/IFDFTFindBLAS.cmake)
ifdft_find_blas()

add_subdirectory(pyscf/lib)
