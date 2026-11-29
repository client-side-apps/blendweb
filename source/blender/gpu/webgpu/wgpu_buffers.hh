/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GPU_index_buffer.hh"
#include "GPU_vertex_buffer.hh"
#include "gpu_storage_buffer_private.hh"
#include "gpu_uniform_buffer_private.hh"
#include "wgpu_common.hh"

#include <vector>

namespace blender::gpu {

class WGPUVertBuf : public VertBuf {
 public:
  WGPUVertBuf() = default;
  ~WGPUVertBuf() override;

  void bind_as_ssbo(uint binding) override;
  void bind_as_texture(uint binding) override;
  void wrap_handle(uint64_t handle) override;
  void update_sub(uint start, uint len, const void *data) override;
  void copy_sub(VertBuf &source_buf,
                uint source_first_vertex,
                uint dest_first_vertex,
                uint vertex_len) override;
  void read(void *data) const override;

  wgpu::Buffer wgpu_buffer();
  uint64_t wgpu_buffer_size() const
  {
    return gpu_size_;
  }

 protected:
  void acquire_data() override;
  void release_data() override;
  void upload_data() override;

 private:
  void ensure_gpu_buffer(uint64_t size);

  wgpu::Buffer buffer_;
  uint64_t gpu_size_ = 0;
};

class WGPUIndexBuf : public IndexBuf {
 public:
  WGPUIndexBuf() = default;
  ~WGPUIndexBuf() override;

  void upload_data() override;
  void bind_as_ssbo(uint binding) override;
  void read(uint32_t *data) const override;
  void update_sub(uint start, uint len, const void *data) override;
  void copy_sub(IndexBuf &source_buf,
                uint source_first_index,
                uint dest_first_index,
                uint index_len) override;

  wgpu::Buffer wgpu_buffer();
  uint64_t wgpu_buffer_size() const
  {
    return gpu_size_;
  }
  const std::vector<uint8_t> &cpu_copy() const
  {
    return cpu_copy_;
  }

 private:
  void strip_restart_indices() override;
  void ensure_gpu_buffer(uint64_t size);

  wgpu::Buffer buffer_;
  uint64_t gpu_size_ = 0;
  std::vector<uint8_t> cpu_copy_;
};

class WGPUUniformBuf : public UniformBuf {
 public:
  WGPUUniformBuf(size_t size, const char *name);
  ~WGPUUniformBuf() override;

  void update(const void *data) override;
  void clear_to_zero() override;
  void bind(int slot) override;
  void bind_as_ssbo(int slot) override;
  void unbind() override;

 private:
  void ensure_gpu_buffer();

  wgpu::Buffer buffer_;
  uint64_t gpu_size_ = 0;
};

class WGPUStorageBuf : public StorageBuf {
 public:
  WGPUStorageBuf(size_t size, GPUUsageType usage, const char *name);
  ~WGPUStorageBuf() override;

  void update(const void *data) override;
  void bind(int slot) override;
  void unbind() override;
  void clear(uint32_t clear_value) override;
  void copy_sub(VertBuf *src, uint dst_offset, uint src_offset, uint copy_size) override;
  void read(void *data) override;
  void async_flush_to_host() override;
  void sync_as_indirect_buffer() override;

  wgpu::Buffer wgpu_buffer();
  uint64_t wgpu_buffer_size() const
  {
    return gpu_size_;
  }

 private:
  void ensure_gpu_buffer();

  wgpu::Buffer buffer_;
  uint64_t gpu_size_ = 0;
};

}  // namespace blender::gpu
