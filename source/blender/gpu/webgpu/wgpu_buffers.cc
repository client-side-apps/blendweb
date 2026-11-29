/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_buffers.hh"

#include "wgpu_context.hh"
#include "wgpu_state.hh"

#include "MEM_guardedalloc.h"

#include <algorithm>
#include <cstring>

namespace blender::gpu {

/* -------------------------------------------------------------------- */
/** \name WGPUVertBuf
 * \{ */

WGPUVertBuf::~WGPUVertBuf()
{
  release_data();
  if (buffer_) {
    if (WGPUContext *ctx = WGPUContext::get()) {
      ctx->wgpu_state_manager().ssbo_unbind(buffer_);
    }
  }
}

void WGPUVertBuf::acquire_data()
{
  if (usage_ == GPU_USAGE_DEVICE_ONLY) {
    return;
  }
  const size_t alloc_size = size_alloc_get();
  if (alloc_size == 0) {
    return;
  }
  data_ = MEM_new_array_uninitialized<uchar>(alloc_size, __func__);
}

void WGPUVertBuf::release_data()
{
  MEM_SAFE_DELETE(data_);
}

void WGPUVertBuf::ensure_gpu_buffer(uint64_t size)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return;
  }
  const uint64_t aligned = std::max<uint64_t>(16, align_up(size, 4));
  if (buffer_ && gpu_size_ >= aligned) {
    return;
  }
  if (buffer_) {
    buffer_.Destroy();
  }
  wgpu::BufferDescriptor desc = {};
  desc.size = aligned;
  desc.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::Storage |
               wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
  buffer_ = ctx->device().CreateBuffer(&desc);
  gpu_size_ = aligned;
}

void WGPUVertBuf::upload_data()
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return;
  }
  const uint64_t used = size_used_get();
  const uint64_t alloc = size_alloc_get();
  const uint64_t target_size = std::max(used, alloc);
  if (target_size == 0) {
    ensure_gpu_buffer(16);
    flag &= ~GPU_VERTBUF_DATA_DIRTY;
    flag |= GPU_VERTBUF_DATA_UPLOADED;
    return;
  }

  if (buffer_ && ctx->has_pending_commands()) {
    /* Avoid clobbering vertex data still referenced by earlier draws in the same frame. */
    buffer_ = nullptr;
    gpu_size_ = 0;
  }
  ensure_gpu_buffer(target_size);
  if (data_ && buffer_ && used > 0) {
    const uint64_t write_size = align_up(used, 4);
    if (write_size <= alloc) {
      ctx->queue().WriteBuffer(buffer_, 0, data_, write_size);
    }
    else {
      std::vector<uint8_t> tmp(write_size, 0);
      memcpy(tmp.data(), data_, used);
      ctx->queue().WriteBuffer(buffer_, 0, tmp.data(), write_size);
    }
  }

  flag &= ~GPU_VERTBUF_DATA_DIRTY;
  flag |= GPU_VERTBUF_DATA_UPLOADED;
  if (usage_ == GPU_USAGE_STATIC) {
    release_data();
  }
}

wgpu::Buffer WGPUVertBuf::wgpu_buffer()
{
  if ((flag & GPU_VERTBUF_DATA_DIRTY) || !buffer_) {
    upload_data();
  }
  return buffer_;
}

void WGPUVertBuf::bind_as_ssbo(uint binding)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  wgpu::Buffer buf = wgpu_buffer();
  if (buf) {
    ctx->wgpu_state_manager().ssbo_bind(int(binding), buf, 0, gpu_size_);
  }
}

void WGPUVertBuf::bind_as_texture(uint /*binding*/) {}

void WGPUVertBuf::wrap_handle(uint64_t /*handle*/) {}

void WGPUVertBuf::update_sub(uint start, uint len, const void *data)
{
  if (!data || len == 0) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  if (buffer_ && ctx->has_pending_commands()) {
    /* Flush pending draws referencing this VBO (e.g. BLF font batch) before overwriting. */
    ctx->flush();
  }
  ensure_gpu_buffer(std::max<uint64_t>(size_alloc_get(), uint64_t(start) + len));
  if (!buffer_) {
    return;
  }
  if ((start % 4) == 0 && (len % 4) == 0) {
    ctx->queue().WriteBuffer(buffer_, start, data, len);
  }
  else {
    const uint aligned_start = start & ~3u;
    const uint end = uint(align_up(start + len, 4));
    std::vector<uint8_t> tmp(end - aligned_start, 0);
    memcpy(tmp.data() + (start - aligned_start), data, len);
    ctx->queue().WriteBuffer(buffer_, aligned_start, tmp.data(), tmp.size());
  }
}

void WGPUVertBuf::copy_sub(VertBuf &source_buf,
                           uint source_first_vertex,
                           uint dest_first_vertex,
                           uint vertex_len)
{
  WGPUContext *ctx = WGPUContext::get();
  auto &src = static_cast<WGPUVertBuf &>(source_buf);
  if (!ctx || vertex_len == 0) {
    return;
  }
  wgpu::Buffer src_b = src.wgpu_buffer();
  wgpu::Buffer dst_b = wgpu_buffer();
  if (!src_b || !dst_b) {
    return;
  }
  const uint64_t stride = format.stride;
  const uint64_t copy_bytes = align_up(uint64_t(vertex_len) * stride, 4);
  ctx->end_active_render_pass();
  ctx->command_encoder().CopyBufferToBuffer(
      src_b, uint64_t(source_first_vertex) * stride, dst_b, uint64_t(dest_first_vertex) * stride, copy_bytes);
}

void WGPUVertBuf::read(void *data) const
{
  if (data && data_) {
    memcpy(data, data_, size_used_get());
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name WGPUIndexBuf
 * \{ */

WGPUIndexBuf::~WGPUIndexBuf()
{
  if (buffer_) {
    if (WGPUContext *ctx = WGPUContext::get()) {
      ctx->wgpu_state_manager().ssbo_unbind(buffer_);
    }
  }
}

void WGPUIndexBuf::ensure_gpu_buffer(uint64_t size)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return;
  }
  const uint64_t aligned = std::max<uint64_t>(16, align_up(size, 4));
  if (buffer_ && gpu_size_ >= aligned) {
    return;
  }
  if (buffer_) {
    buffer_.Destroy();
  }
  wgpu::BufferDescriptor desc = {};
  desc.size = aligned;
  desc.usage = wgpu::BufferUsage::Index | wgpu::BufferUsage::Storage |
               wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
  buffer_ = ctx->device().CreateBuffer(&desc);
  gpu_size_ = aligned;
}

void WGPUIndexBuf::upload_data()
{
  if (is_subrange_) {
    if (src_) {
      src_->upload_data();
    }
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return;
  }
  const uint64_t sz = size_get();
  if (sz == 0) {
    ensure_gpu_buffer(16);
    MEM_SAFE_DELETE_VOID(data_);
    return;
  }

  ensure_gpu_buffer(sz);
  if (data_ && buffer_) {
    cpu_copy_.resize(sz);
    memcpy(cpu_copy_.data(), data_, sz);

    const uint64_t write_sz = align_up(sz, 4);
    if (write_sz == sz) {
      ctx->queue().WriteBuffer(buffer_, 0, data_, write_sz);
    }
    else {
      std::vector<uint8_t> tmp(write_sz, 0);
      memcpy(tmp.data(), data_, sz);
      ctx->queue().WriteBuffer(buffer_, 0, tmp.data(), write_sz);
    }
    MEM_SAFE_DELETE_VOID(data_);
  }
}

wgpu::Buffer WGPUIndexBuf::wgpu_buffer()
{
  if (is_subrange_ && src_) {
    return static_cast<WGPUIndexBuf *>(src_)->wgpu_buffer();
  }
  if (data_ != nullptr || !buffer_) {
    upload_data();
  }
  return buffer_;
}

void WGPUIndexBuf::bind_as_ssbo(uint binding)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  wgpu::Buffer buf = wgpu_buffer();
  if (buf) {
    const uint64_t sz = is_subrange_ && src_ ? static_cast<WGPUIndexBuf *>(src_)->gpu_size_ :
                                               gpu_size_;
    ctx->wgpu_state_manager().ssbo_bind(int(binding), buf, 0, sz);
  }
}

void WGPUIndexBuf::read(uint32_t *data) const
{
  if (!data || cpu_copy_.empty()) {
    return;
  }
  if (is_32bit()) {
    memcpy(data, cpu_copy_.data(), cpu_copy_.size());
  }
  else {
    const uint16_t *src = reinterpret_cast<const uint16_t *>(cpu_copy_.data());
    const size_t count = cpu_copy_.size() / sizeof(uint16_t);
    for (size_t i = 0; i < count; i++) {
      data[i] = src[i];
    }
  }
}

void WGPUIndexBuf::update_sub(uint start, uint len, const void *data)
{
  if (!data || len == 0) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  wgpu::Buffer buf = wgpu_buffer();
  if (!buf) {
    return;
  }
  const uint64_t write_sz = align_up(len, 4);
  if ((start % 4) == 0 && write_sz == len) {
    ctx->queue().WriteBuffer(buf, start, data, len);
  }
  else {
    const uint aligned_start = start & ~3u;
    const uint end = uint(align_up(start + len, 4));
    std::vector<uint8_t> tmp(end - aligned_start, 0);
    memcpy(tmp.data() + (start - aligned_start), data, len);
    ctx->queue().WriteBuffer(buf, aligned_start, tmp.data(), tmp.size());
  }
}

void WGPUIndexBuf::copy_sub(IndexBuf &source_buf,
                            uint source_first_index,
                            uint dest_first_index,
                            uint index_len)
{
  WGPUContext *ctx = WGPUContext::get();
  auto &src = static_cast<WGPUIndexBuf &>(source_buf);
  if (!ctx || index_len == 0) {
    return;
  }
  wgpu::Buffer src_b = src.wgpu_buffer();
  wgpu::Buffer dst_b = wgpu_buffer();
  if (!src_b || !dst_b) {
    return;
  }
  const uint64_t elem_sz = to_bytesize(index_type_);
  const uint64_t copy_bytes = align_up(uint64_t(index_len) * elem_sz, 4);
  ctx->end_active_render_pass();
  ctx->command_encoder().CopyBufferToBuffer(src_b,
                                            uint64_t(source_first_index) * elem_sz,
                                            dst_b,
                                            uint64_t(dest_first_index) * elem_sz,
                                            copy_bytes);
}

void WGPUIndexBuf::strip_restart_indices() {}

/** \} */

/* -------------------------------------------------------------------- */
/** \name WGPUUniformBuf
 * \{ */

WGPUUniformBuf::WGPUUniformBuf(size_t size, const char *name) : UniformBuf(size, name) {}

WGPUUniformBuf::~WGPUUniformBuf()
{
  if (buffer_) {
    if (WGPUContext *ctx = WGPUContext::get()) {
      ctx->wgpu_state_manager().ubo_unbind(buffer_);
      ctx->wgpu_state_manager().ssbo_unbind(buffer_);
    }
  }
}

void WGPUUniformBuf::ensure_gpu_buffer()
{
  if (buffer_) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return;
  }
  gpu_size_ = std::max<uint64_t>(256, align_up(size_in_bytes_, 16));
  wgpu::BufferDescriptor desc = {};
  desc.label = name_;
  desc.size = gpu_size_;
  desc.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::Storage |
               wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
  buffer_ = ctx->device().CreateBuffer(&desc);
}

void WGPUUniformBuf::update(const void *data)
{
  if (!data) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  if (buffer_ && ctx->has_pending_commands()) {
    /* Allocate a fresh GPU buffer so earlier draws in the same command buffer keep their UBO data. */
    buffer_ = nullptr;
    gpu_size_ = 0;
  }
  ensure_gpu_buffer();
  if (!buffer_) {
    return;
  }
  const uint64_t sz = align_up(size_in_bytes_, 4);
  if (sz == size_in_bytes_) {
    ctx->queue().WriteBuffer(buffer_, 0, data, sz);
  }
  else {
    std::vector<uint8_t> tmp(sz, 0);
    memcpy(tmp.data(), data, size_in_bytes_);
    ctx->queue().WriteBuffer(buffer_, 0, tmp.data(), sz);
  }
  MEM_SAFE_DELETE_VOID(data_);
}

void WGPUUniformBuf::clear_to_zero()
{
  ensure_gpu_buffer();
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !buffer_) {
    return;
  }
  ctx->end_active_render_pass();
  ctx->command_encoder().ClearBuffer(buffer_, 0, gpu_size_);
}

void WGPUUniformBuf::bind(int slot)
{
  ensure_gpu_buffer();
  if (data_) {
    update(data_);
  }
  WGPUContext *ctx = WGPUContext::get();
  if (ctx && buffer_) {
    ctx->wgpu_state_manager().ubo_bind(slot, buffer_, 0, gpu_size_);
  }
}

void WGPUUniformBuf::bind_as_ssbo(int slot)
{
  ensure_gpu_buffer();
  if (data_) {
    update(data_);
  }
  WGPUContext *ctx = WGPUContext::get();
  if (ctx && buffer_) {
    ctx->wgpu_state_manager().ssbo_bind(slot, buffer_, 0, gpu_size_);
  }
}

void WGPUUniformBuf::unbind()
{
  if (buffer_) {
    if (WGPUContext *ctx = WGPUContext::get()) {
      ctx->wgpu_state_manager().ubo_unbind(buffer_);
    }
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name WGPUStorageBuf
 * \{ */

WGPUStorageBuf::WGPUStorageBuf(size_t size, GPUUsageType /*usage*/, const char *name)
    : StorageBuf(size, name)
{
}

WGPUStorageBuf::~WGPUStorageBuf()
{
  if (buffer_) {
    if (WGPUContext *ctx = WGPUContext::get()) {
      ctx->wgpu_state_manager().ssbo_unbind(buffer_);
    }
  }
}

void WGPUStorageBuf::ensure_gpu_buffer()
{
  if (buffer_) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return;
  }
  gpu_size_ = std::max<uint64_t>(256, align_up(size_in_bytes_, 16));
  wgpu::BufferDescriptor desc = {};
  desc.label = name_;
  desc.size = gpu_size_;
  desc.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect |
               wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc;
  buffer_ = ctx->device().CreateBuffer(&desc);
}

wgpu::Buffer WGPUStorageBuf::wgpu_buffer()
{
  ensure_gpu_buffer();
  return buffer_;
}

void WGPUStorageBuf::update(const void *data)
{
  if (!data) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  if (buffer_ && ctx->has_pending_commands()) {
    ctx->flush();
  }
  ensure_gpu_buffer();
  if (!buffer_) {
    return;
  }
  const uint64_t sz = align_up(size_in_bytes_, 4);
  if (sz == size_in_bytes_) {
    ctx->queue().WriteBuffer(buffer_, 0, data, sz);
  }
  else {
    std::vector<uint8_t> tmp(sz, 0);
    memcpy(tmp.data(), data, size_in_bytes_);
    ctx->queue().WriteBuffer(buffer_, 0, tmp.data(), sz);
  }
  MEM_SAFE_DELETE_VOID(data_);
}

void WGPUStorageBuf::bind(int slot)
{
  ensure_gpu_buffer();
  if (data_) {
    update(data_);
  }
  WGPUContext *ctx = WGPUContext::get();
  if (ctx && buffer_) {
    ctx->wgpu_state_manager().ssbo_bind(slot, buffer_, 0, gpu_size_);
  }
}

void WGPUStorageBuf::unbind()
{
  if (buffer_) {
    if (WGPUContext *ctx = WGPUContext::get()) {
      ctx->wgpu_state_manager().ssbo_unbind(buffer_);
    }
  }
}

void WGPUStorageBuf::clear(uint32_t clear_value)
{
  ensure_gpu_buffer();
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !buffer_) {
    return;
  }
  if (clear_value == 0) {
    ctx->end_active_render_pass();
    ctx->command_encoder().ClearBuffer(buffer_, 0, gpu_size_);
  }
  else {
    std::vector<uint32_t> vals(gpu_size_ / 4, clear_value);
    ctx->queue().WriteBuffer(buffer_, 0, vals.data(), gpu_size_);
  }
}

void WGPUStorageBuf::copy_sub(VertBuf *src_, uint dst_offset, uint src_offset, uint copy_size)
{
  WGPUContext *ctx = WGPUContext::get();
  auto *src = static_cast<WGPUVertBuf *>(src_);
  if (!ctx || !src || copy_size == 0) {
    return;
  }
  ensure_gpu_buffer();
  wgpu::Buffer src_b = src->wgpu_buffer();
  if (!src_b || !buffer_) {
    return;
  }
  ctx->end_active_render_pass();
  ctx->command_encoder().CopyBufferToBuffer(
      src_b, src_offset, buffer_, dst_offset, align_up(copy_size, 4));
}

void WGPUStorageBuf::read(void *data)
{
  if (data && size_in_bytes_ > 0) {
    memset(data, 0, size_in_bytes_);
  }
}

void WGPUStorageBuf::async_flush_to_host() {}
void WGPUStorageBuf::sync_as_indirect_buffer() {}

/** \} */

}  // namespace blender::gpu
