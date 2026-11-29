/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GPU_ray_tracing.hh"
#include "GPU_work_in_flight.hh"
#include "gpu_query.hh"
#include "gpu_state_private.hh"
#include "gpu_texture_private.hh"

#include <cstdlib>
#include <cstring>
#include <vector>

namespace blender::gpu {

class WGPUFence : public Fence {
 public:
  void signal() override
  {
    signalled_ = true;
  }
  void wait() override
  {
    signalled_ = false;
  }
};

class WGPUWorkInFlight : public WorkInFlight {
 public:
  explicit WGPUWorkInFlight(unsigned int /*max_in_flight*/) {}
  void reset() override {}
  void begin_work() override {}
  void end_work() override {}
};

class WGPUPixelBuffer : public PixelBuffer {
 public:
  explicit WGPUPixelBuffer(size_t size) : PixelBuffer(size), data_(size, 0) {}

  void *map() override
  {
    return data_.data();
  }
  void unmap() override {}
  GPUPixelBufferNativeHandle get_native_handle() override
  {
    GPUPixelBufferNativeHandle h = {};
    return h;
  }
  size_t get_size() override
  {
    return data_.size();
  }

  const void *raw_data() const
  {
    return data_.data();
  }

 private:
  std::vector<uint8_t> data_;
};

class WGPUQueryPool : public QueryPool {
 public:
  void init(GPUQueryType /*type*/) override {}
  void begin_query() override {}
  void end_query() override {}
  void get_occlusion_result(MutableSpan<uint32_t> r_values) override
  {
    r_values.fill(1);
  }
};

class WGPUBottomLevelAS : public BottomLevelAS {
 public:
  explicit WGPUBottomLevelAS(const char *name) : BottomLevelAS(name) {}
  void add_geometry(IndexBuf & /*index_buffer*/, VertBuf & /*vertex_buffer*/) override {}
  void build() override {}
};

class WGPUTopLevelAS : public TopLevelAS {
 public:
  explicit WGPUTopLevelAS(const char *name) : TopLevelAS(name) {}
  InstanceID add_instance(const BottomLevelAS & /*blas*/,
                          const float4x4 & /*mat*/,
                          uint8_t /*mask*/) override
  {
    return InstanceID{next_id_++};
  }
  void update_instance(InstanceID /*instance_id*/,
                       const float4x4 & /*mat*/,
                       uint8_t /*mask*/) override
  {
  }
  void build() override {}
  void bind(int /*slot*/) override {}

 private:
  int64_t next_id_ = 1;
};

}  // namespace blender::gpu
