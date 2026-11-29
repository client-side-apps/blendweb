/* SPDX-FileCopyrightText: 2011-2025 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* TBB includes <windows.h>, do it ourselves first so we are sure
 * WIN32_LEAN_AND_MEAN and similar are defined beforehand. */
#ifdef _WIN32
#  include "util/windows.h"
#endif

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
#  include <vector>

CCL_NAMESPACE_BEGIN

template<typename T, typename Allocator = std::allocator<T>>
using concurrent_vector = std::vector<T, Allocator>;

CCL_NAMESPACE_END
#else
#  include <tbb/concurrent_vector.h>

CCL_NAMESPACE_BEGIN

using tbb::concurrent_vector;

CCL_NAMESPACE_END
#endif
