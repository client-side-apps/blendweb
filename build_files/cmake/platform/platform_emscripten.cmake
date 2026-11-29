# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# Platform configuration for Emscripten / WebAssembly builds.

if(NOT DEFINED WASM_SYSROOT)
  set(WASM_SYSROOT "${CMAKE_SOURCE_DIR}/.wasm/sysroot" CACHE PATH "Path to Emscripten WASM sysroot")
endif()

list(PREPEND CMAKE_PREFIX_PATH "${WASM_SYSROOT}")
list(PREPEND CMAKE_FIND_ROOT_PATH "${WASM_SYSROOT}")

# Search the WASM sysroot and Emscripten sysroot only (never leak host /usr/lib).
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)

# Disable Linux-specific options that do not apply to Emscripten.
set(WITH_CPU_CHECK OFF)
set(WITH_BINRELOC OFF)
set(WITH_LIBS_PRECOMPILED OFF)

# ----------------------------------------------------------------------------
# Mandatory Core Dependencies

find_package(ZLIB REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(fmt REQUIRED)
find_package(Eigen3 REQUIRED)

# Zstd
find_library(ZSTD_LIBRARIES NAMES zstd libzstd.a PATHS "${WASM_SYSROOT}/lib" NO_DEFAULT_PATH REQUIRED)
find_path(ZSTD_INCLUDE_DIRS NAMES zstd.h PATHS "${WASM_SYSROOT}/include" NO_DEFAULT_PATH REQUIRED)
set(ZSTD_FOUND TRUE)

# FreeType + Brotli
find_package(Freetype REQUIRED)
find_library(BROTLI_DEC_LIB NAMES brotlidec brotlidec-static PATHS "${WASM_SYSROOT}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(BROTLI_COMMON_LIB NAMES brotlicommon brotlicommon-static PATHS "${WASM_SYSROOT}/lib" NO_DEFAULT_PATH REQUIRED)
set(BROTLI_LIBRARIES "${BROTLI_DEC_LIB};${BROTLI_COMMON_LIB}")

# OpenEXR / Imath / OpenColorIO / OpenImageIO
find_package(Imath REQUIRED)
find_package(OpenEXR REQUIRED)
find_package(OpenColorIO 2.3.0 REQUIRED)
find_package(OpenImageIO REQUIRED)
if(TARGET OpenImageIO::OpenImageIO)
  target_link_libraries(OpenImageIO::OpenImageIO INTERFACE "${WASM_SYSROOT}/lib/libpugixml.a")
endif()

# Python
if(WITH_PYTHON)
  set(PYTHON_VERSION "3.13" CACHE STRING "" FORCE)
  set(PYTHON_INCLUDE_DIR "${WASM_SYSROOT}/include/python3.13" CACHE PATH "" FORCE)
  set(PYTHON_INCLUDE_CONFIG_DIR "${WASM_SYSROOT}/include/python3.13" CACHE PATH "" FORCE)
  set(PYTHON_LIBRARY "${WASM_SYSROOT}/lib/libpython3.13.a" CACHE FILEPATH "" FORCE)
  file(GLOB _python_extra_libs
    "${WASM_SYSROOT}/lib/libmpdec.a"
    "${WASM_SYSROOT}/lib/libHacl_Hash_*.a"
    "${WASM_SYSROOT}/lib/libexpat.a"
  )
  set(PYTHON_LIBRARIES "${PYTHON_LIBRARY};${_python_extra_libs};${ZLIB_LIBRARIES}" CACHE STRING "" FORCE)
  set(PYTHON_LIBPATH "${WASM_SYSROOT}/lib" CACHE PATH "" FORCE)
  set(PYTHON_LINKFLAGS "" CACHE STRING "" FORCE)
  set(PYTHON_EXECUTABLE "${CMAKE_SOURCE_DIR}/.wasm/host/python-build/python" CACHE FILEPATH "" FORCE)
  unset(_python_extra_libs)
else()
  find_program(PYTHON_EXECUTABLE "python3")
endif()

# ----------------------------------------------------------------------------
# Compiler & Linker Flags

set(PLATFORM_CFLAGS "-funsigned-char -fno-strict-aliasing -ffp-contract=off -fwasm-exceptions")
set(PLATFORM_LINKFLAGS "-fwasm-exceptions")
set(PLATFORM_LINKLIBS "${WASM_SYSROOT}/lib/libpugixml.a" -lm)
if(WITH_WEBGPU_BACKEND)
  string(APPEND PLATFORM_CFLAGS " --use-port=emdawnwebgpu")
  string(APPEND PLATFORM_LINKFLAGS " --use-port=emdawnwebgpu")
  list(APPEND PLATFORM_LINKLIBS
    "${WASM_SYSROOT}/lib/libSPIRV.a"
    "${WASM_SYSROOT}/lib/libglslang-default-resource-limits.a"
    "${WASM_SYSROOT}/lib/libglslang.a"
    "${WASM_SYSROOT}/lib/libnaga_c.a"
  )
endif()
set(PTHREADS_LIBRARIES "")

# Suppress unused env warnings in custom commands.
set(PLATFORM_ENV_BUILD "_DUMMY_ENV_VAR_=1")
set(PLATFORM_ENV_INSTALL "_DUMMY_ENV_VAR_=1")

add_definitions(-D_LARGEFILE_SOURCE -D_FILE_OFFSET_BITS=64)
