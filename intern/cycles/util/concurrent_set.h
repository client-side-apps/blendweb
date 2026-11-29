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
#  include <set>

CCL_NAMESPACE_BEGIN

template<typename Key, typename Compare = std::less<Key>, typename Allocator = std::allocator<Key>>
using concurrent_set = std::set<Key, Compare, Allocator>;

CCL_NAMESPACE_END
#else
#  include <tbb/concurrent_set.h>

CCL_NAMESPACE_BEGIN

using tbb::concurrent_set;

CCL_NAMESPACE_END
#endif
