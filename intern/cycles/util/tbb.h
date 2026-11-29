/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* TBB includes <windows.h>, do it ourselves first so we are sure
 * WIN32_LEAN_AND_MEAN and similar are defined beforehand. */
#ifdef _WIN32
#  include "util/windows.h"
#endif

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)

#  include <cstddef>
#  include <functional>
#  include <iterator>
#  include <type_traits>
#  include <utility>

namespace tbb {

inline bool &emscripten_task_group_canceling_flag()
{
  static bool canceling = false;
  return canceling;
}

inline bool is_current_task_group_canceling()
{
  return emscripten_task_group_canceling_flag();
}

struct simple_partitioner {};
struct auto_partitioner {};
struct static_partitioner {};

template<typename Value> class blocked_range {
 public:
  using const_iterator = Value;
  using size_type = size_t;

  blocked_range(Value begin, Value end, size_t grainsize = 1)
      : begin_(begin), end_(end), grainsize_(grainsize)
  {
  }

  Value begin() const
  {
    return begin_;
  }
  Value end() const
  {
    return end_;
  }
  size_type size() const
  {
    return size_type(end_ - begin_);
  }
  bool empty() const
  {
    return !(begin_ < end_);
  }
  size_t grainsize() const
  {
    return grainsize_;
  }

 private:
  Value begin_;
  Value end_;
  size_t grainsize_;
};

template<typename RowValue, typename ColValue = RowValue> class blocked_range2d {
 public:
  using row_range_type = blocked_range<RowValue>;
  using col_range_type = blocked_range<ColValue>;

  blocked_range2d(RowValue row_begin,
                  RowValue row_end,
                  size_t row_grainsize,
                  ColValue col_begin,
                  ColValue col_end,
                  size_t col_grainsize)
      : rows_(row_begin, row_end, row_grainsize), cols_(col_begin, col_end, col_grainsize)
  {
  }

  blocked_range2d(RowValue row_begin, RowValue row_end, ColValue col_begin, ColValue col_end)
      : rows_(row_begin, row_end, 1), cols_(col_begin, col_end, 1)
  {
  }

  const row_range_type &rows() const
  {
    return rows_;
  }
  const col_range_type &cols() const
  {
    return cols_;
  }
  bool empty() const
  {
    return rows_.empty() || cols_.empty();
  }

 private:
  row_range_type rows_;
  col_range_type cols_;
};

template<typename PageValue, typename RowValue = PageValue, typename ColValue = RowValue>
class blocked_range3d {
 public:
  using page_range_type = blocked_range<PageValue>;
  using row_range_type = blocked_range<RowValue>;
  using col_range_type = blocked_range<ColValue>;

  blocked_range3d(PageValue page_begin,
                  PageValue page_end,
                  size_t page_grainsize,
                  RowValue row_begin,
                  RowValue row_end,
                  size_t row_grainsize,
                  ColValue col_begin,
                  ColValue col_end,
                  size_t col_grainsize)
      : pages_(page_begin, page_end, page_grainsize),
        rows_(row_begin, row_end, row_grainsize),
        cols_(col_begin, col_end, col_grainsize)
  {
  }

  blocked_range3d(PageValue page_begin,
                  PageValue page_end,
                  RowValue row_begin,
                  RowValue row_end,
                  ColValue col_begin,
                  ColValue col_end)
      : pages_(page_begin, page_end, 1), rows_(row_begin, row_end, 1), cols_(col_begin, col_end, 1)
  {
  }

  const page_range_type &pages() const
  {
    return pages_;
  }
  const row_range_type &rows() const
  {
    return rows_;
  }
  const col_range_type &cols() const
  {
    return cols_;
  }
  bool empty() const
  {
    return pages_.empty() || rows_.empty() || cols_.empty();
  }

 private:
  page_range_type pages_;
  row_range_type rows_;
  col_range_type cols_;
};

template<typename T> class enumerable_thread_specific {
 public:
  using iterator = T *;
  using const_iterator = const T *;

  enumerable_thread_specific() : init_fn_([]() { return T(); }) {}
  explicit enumerable_thread_specific(const T &exemplar)
      : init_fn_([exemplar]() { return exemplar; })
  {
  }
  template<typename Finit,
           typename = std::enable_if_t<
               !std::is_same_v<std::decay_t<Finit>, T> &&
               !std::is_same_v<std::decay_t<Finit>, enumerable_thread_specific>>>
  explicit enumerable_thread_specific(Finit &&finit) : init_fn_(std::forward<Finit>(finit))
  {
  }

  T &local()
  {
    if (!initialized_) {
      value_ = init_fn_();
      initialized_ = true;
    }
    return value_;
  }

  T &local(bool &exists)
  {
    exists = initialized_;
    return local();
  }

  iterator begin()
  {
    return initialized_ ? &value_ : nullptr;
  }
  iterator end()
  {
    return initialized_ ? (&value_ + 1) : nullptr;
  }
  const_iterator begin() const
  {
    return initialized_ ? &value_ : nullptr;
  }
  const_iterator end() const
  {
    return initialized_ ? (&value_ + 1) : nullptr;
  }
  size_t size() const
  {
    return initialized_ ? 1 : 0;
  }
  bool empty() const
  {
    return !initialized_;
  }
  void clear()
  {
    initialized_ = false;
  }

  template<typename Combine> T combine(Combine && /*f*/)
  {
    return initialized_ ? value_ : T();
  }
  template<typename F> void combine_each(F &&f)
  {
    if (initialized_) {
      f(value_);
    }
  }

 private:
  std::function<T()> init_fn_;
  T value_{};
  bool initialized_ = false;
};

template<typename Range, typename Body> void parallel_for(const Range &range, const Body &body)
{
  if (!range.empty()) {
    body(range);
  }
}

template<typename Range, typename Body, typename Partitioner>
void parallel_for(const Range &range, const Body &body, const Partitioner & /*partitioner*/)
{
  if (!range.empty()) {
    body(range);
  }
}

template<typename Index, typename Func> void parallel_for(Index first, Index last, const Func &f)
{
  for (Index i = first; i < last; ++i) {
    f(i);
  }
}

template<typename Index, typename Func>
void parallel_for(Index first, Index last, Index step, const Func &f)
{
  for (Index i = first; i < last; i += step) {
    f(i);
  }
}

template<typename Iterator, typename Body>
void parallel_for_each(Iterator first, Iterator last, const Body &body)
{
  for (Iterator it = first; it != last; ++it) {
    body(*it);
  }
}

template<typename Container, typename Body>
void parallel_for_each(Container &c, const Body &body)
{
  for (auto &item : c) {
    body(item);
  }
}

template<typename Range, typename Value, typename Func, typename Reduction>
Value parallel_reduce(const Range &range,
                      const Value &identity,
                      const Func &func,
                      const Reduction & /*reduction*/)
{
  if (range.empty()) {
    return identity;
  }
  return func(range, identity);
}

template<typename Range, typename Body> void parallel_reduce(const Range &range, Body &body)
{
  if (!range.empty()) {
    body(range);
  }
}

class task_group {
 public:
  template<typename F> void run(F &&f)
  {
    if (!emscripten_task_group_canceling_flag()) {
      f();
    }
  }
  void wait()
  {
    emscripten_task_group_canceling_flag() = false;
  }
  void cancel()
  {
    emscripten_task_group_canceling_flag() = true;
  }
};

class task_arena {
 public:
  explicit task_arena(int /*max_concurrency*/ = 1, unsigned /*reserved_for_masters*/ = 1) {}
  template<typename F> auto execute(F &&f) -> decltype(f())
  {
    return f();
  }
  template<typename F> void enqueue(F &&f)
  {
    f();
  }
};

namespace this_task_arena {
inline int max_concurrency()
{
  return 1;
}
inline int current_thread_index()
{
  return 0;
}
template<typename F> auto isolate(F &&f) -> decltype(f())
{
  return f();
}
}  // namespace this_task_arena

class global_control {
 public:
  enum parameter { max_allowed_parallelism };
  global_control(parameter /*param*/, size_t /*value*/) {}
};

}  // namespace tbb

#  define WITH_TBB_GLOBAL_CONTROL

CCL_NAMESPACE_BEGIN

using tbb::blocked_range;
using tbb::blocked_range2d;
using tbb::blocked_range3d;
using tbb::enumerable_thread_specific;
using tbb::parallel_for;
using tbb::parallel_for_each;
using tbb::parallel_reduce;

static inline void thread_capture_fp_settings() {}

static inline void parallel_for_cancel()
{
  tbb::emscripten_task_group_canceling_flag() = true;
}

template<typename Function> static inline void isolate_task(const Function &function)
{
  function();
}

CCL_NAMESPACE_END

#else

#  include <tbb/blocked_range2d.h>
#  include <tbb/blocked_range3d.h>
#  include <tbb/enumerable_thread_specific.h>
#  include <tbb/parallel_for.h>
#  include <tbb/parallel_for_each.h>
#  include <tbb/parallel_reduce.h>
#  include <tbb/task_arena.h>
#  include <tbb/task_group.h>

#  if TBB_INTERFACE_VERSION_MAJOR >= 10
#    define WITH_TBB_GLOBAL_CONTROL
#    define TBB_PREVIEW_GLOBAL_CONTROL 1
#    include <tbb/global_control.h>
#  endif

CCL_NAMESPACE_BEGIN

using tbb::blocked_range;
using tbb::blocked_range2d;
using tbb::blocked_range3d;
using tbb::enumerable_thread_specific;
using tbb::parallel_for;
using tbb::parallel_for_each;
using tbb::parallel_reduce;

static inline void thread_capture_fp_settings()
{
#  if TBB_INTERFACE_VERSION_MAJOR >= 12
  tbb::task_group_context *ctx = tbb::task::current_context();
#  else
  tbb::task_group_context *ctx = tbb::task::self().group();
#  endif
  if (ctx) {
    ctx->capture_fp_settings();
  }
}

static inline void parallel_for_cancel()
{
#  if TBB_INTERFACE_VERSION_MAJOR >= 12
  tbb::task_group_context *ctx = tbb::task::current_context();
#  else
  tbb::task_group_context *ctx = tbb::task::self().group();
#  endif
  if (ctx) {
    ctx->cancel_group_execution();
  }
}

template<typename Function> static inline void isolate_task(const Function &function)
{
  tbb::this_task_arena::isolate(function);
}

CCL_NAMESPACE_END

#endif
