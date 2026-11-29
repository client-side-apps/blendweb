/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_context.hh"

#include "wgpu_framebuffer.hh"
#include "wgpu_immediate.hh"
#include "wgpu_state.hh"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace blender::gpu {

static const char *WGPU_BLIT_WGSL = R"(
struct Params {
  flip_y: f32,
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_smp: sampler;
@group(0) @binding(2) var<uniform> params: Params;

struct VSOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VSOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  var out: VSOut;
  let p = positions[vid];
  out.pos = vec4<f32>(p, 0.0, 1.0);
  var u = p.x * 0.5 + 0.5;
  var v = 0.5 - p.y * 0.5;
  if (params.flip_y > 0.5) {
    v = 1.0 - v;
  }
  out.uv = vec2<f32>(u, v);
  return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
  return textureSample(src_tex, src_smp, in.uv);
}
)";

WGPUContext::WGPUContext(GHOST_IWindow *ghost_window, GHOST_IContext *ghost_context)
    : ghost_context_(ghost_context)
{
  ghost_window_ = ghost_window;
  state_manager = new WGPUStateManager();
  imm = new WGPUImmediate();

  GHOST_WebGPUHandles handles = {};
  if (ghost_context_ && ghost_context_->getWebGPUHandles(handles) == GHOST_kSuccess) {
    device_ = wgpu::Device::Acquire(static_cast<WGPUDevice>(handles.device));
    /* Acquire takes ownership of a ref; AddRef because GHOST still owns it. */
    if (handles.device) {
      wgpuDeviceAddRef(static_cast<WGPUDevice>(handles.device));
    }
    queue_ = wgpu::Queue::Acquire(static_cast<WGPUQueue>(handles.queue));
    if (handles.queue) {
      wgpuQueueAddRef(static_cast<WGPUQueue>(handles.queue));
    }
    if (device_) {
      has_depth32_stencil8_ = device_.HasFeature(wgpu::FeatureName::Depth32FloatStencil8);
    }
  }

  init_internal_resources();
  init_blit_resources();

  auto *back = new WGPUFrameBuffer("back_left", true);
  if (handles.width > 0 && handles.height > 0 && device_) {
    back->ensure_backbuffer_size(*this, handles.width, handles.height);
  }
  else if (device_) {
    back->ensure_backbuffer_size(*this, 1280, 720);
  }
  back_left = back;
  front_left = back;
  active_fb = back;
}

WGPUContext::~WGPUContext()
{
  end_active_render_pass();
  flush();

  /* Avoid double delete since front_left aliases back_left. */
  front_left = nullptr;
  free_resources();

  if (push_const_ring_) {
    push_const_ring_.Destroy();
  }
  if (temp_vert_ring_) {
    temp_vert_ring_.Destroy();
  }
  if (temp_idx_ring_) {
    temp_idx_ring_.Destroy();
  }
  if (dummy_buffer_) {
    dummy_buffer_.Destroy();
  }
  if (dummy_tex_1d_) {
    dummy_tex_1d_.Destroy();
  }
  if (dummy_tex_2d_) {
    dummy_tex_2d_.Destroy();
  }
  if (dummy_tex_3d_) {
    dummy_tex_3d_.Destroy();
  }
  if (dummy_tex_cube_) {
    dummy_tex_cube_.Destroy();
  }
  if (dummy_tex_depth_) {
    dummy_tex_depth_.Destroy();
  }
  if (dummy_tex_uint_2d_) {
    dummy_tex_uint_2d_.Destroy();
  }
  if (dummy_tex_sint_2d_) {
    dummy_tex_sint_2d_.Destroy();
  }
  if (blit_params_normal_) {
    blit_params_normal_.Destroy();
  }
  if (blit_params_flip_) {
    blit_params_flip_.Destroy();
  }
}

void WGPUContext::init_internal_resources()
{
  if (!device_) {
    return;
  }

  /* Ring buffers. */
  {
    wgpu::BufferDescriptor bd = {};
    bd.label = "PushConstRing";
    bd.size = push_const_ring_size_;
    bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
    push_const_ring_ = device_.CreateBuffer(&bd);
  }
  {
    wgpu::BufferDescriptor bd = {};
    bd.label = "TempVertRing";
    bd.size = temp_vert_ring_size_;
    bd.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::Storage |
               wgpu::BufferUsage::CopyDst;
    temp_vert_ring_ = device_.CreateBuffer(&bd);
  }
  {
    wgpu::BufferDescriptor bd = {};
    bd.label = "TempIdxRing";
    bd.size = temp_idx_ring_size_;
    bd.usage = wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst;
    temp_idx_ring_ = device_.CreateBuffer(&bd);
  }

  /* Dummy buffer (256 bytes; 4th float = 1.0 for safe default vertex attributes). */
  {
    wgpu::BufferDescriptor bd = {};
    bd.label = "DummyBuffer";
    bd.size = 256;
    bd.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::Uniform |
               wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
    dummy_buffer_ = device_.CreateBuffer(&bd);
    float zeros[64] = {};
    zeros[3] = 1.0f;
    queue_.WriteBuffer(dummy_buffer_, 0, zeros, sizeof(zeros));
  }

  /* Dummy textures. */
  auto make_tex = [&](wgpu::TextureDimension dim,
                      uint32_t w,
                      uint32_t h,
                      uint32_t d,
                      wgpu::TextureFormat fmt,
                      wgpu::TextureUsage usage) {
    wgpu::TextureDescriptor td = {};
    td.dimension = dim;
    td.size = {w, h, d};
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    td.format = fmt;
    td.usage = usage;
    return device_.CreateTexture(&td);
  };

  const wgpu::TextureUsage sample_usage = wgpu::TextureUsage::TextureBinding |
                                          wgpu::TextureUsage::CopyDst;
  dummy_tex_1d_ = make_tex(
      wgpu::TextureDimension::e1D, 1, 1, 1, wgpu::TextureFormat::RGBA8Unorm, sample_usage);
  dummy_view_1d_ = dummy_tex_1d_.CreateView();

  dummy_tex_2d_ = make_tex(wgpu::TextureDimension::e2D,
                           1,
                           1,
                           1,
                           wgpu::TextureFormat::RGBA8Unorm,
                           sample_usage | wgpu::TextureUsage::RenderAttachment |
                               wgpu::TextureUsage::StorageBinding);
  {
    wgpu::TextureViewDescriptor vd = {};
    vd.dimension = wgpu::TextureViewDimension::e2D;
    dummy_view_2d_ = dummy_tex_2d_.CreateView(&vd);
    vd.dimension = wgpu::TextureViewDimension::e2DArray;
    dummy_view_2d_array_ = dummy_tex_2d_.CreateView(&vd);
  }

  dummy_tex_3d_ = make_tex(
      wgpu::TextureDimension::e3D, 1, 1, 1, wgpu::TextureFormat::RGBA8Unorm, sample_usage);
  dummy_view_3d_ = dummy_tex_3d_.CreateView();

  dummy_tex_cube_ = make_tex(
      wgpu::TextureDimension::e2D, 1, 1, 6, wgpu::TextureFormat::RGBA8Unorm, sample_usage);
  {
    wgpu::TextureViewDescriptor vd = {};
    vd.dimension = wgpu::TextureViewDimension::Cube;
    vd.arrayLayerCount = 6;
    dummy_view_cube_ = dummy_tex_cube_.CreateView(&vd);
    vd.dimension = wgpu::TextureViewDimension::CubeArray;
    dummy_view_cube_array_ = dummy_tex_cube_.CreateView(&vd);
  }

  dummy_tex_depth_ = make_tex(wgpu::TextureDimension::e2D,
                              1,
                              1,
                              1,
                              wgpu::TextureFormat::Depth32Float,
                              wgpu::TextureUsage::TextureBinding |
                                  wgpu::TextureUsage::RenderAttachment);
  {
    wgpu::TextureViewDescriptor vd = {};
    vd.dimension = wgpu::TextureViewDimension::e2D;
    vd.aspect = wgpu::TextureAspect::DepthOnly;
    dummy_view_depth_ = dummy_tex_depth_.CreateView(&vd);
    vd.dimension = wgpu::TextureViewDimension::e2DArray;
    dummy_view_depth_array_ = dummy_tex_depth_.CreateView(&vd);
  }

  dummy_tex_uint_2d_ = make_tex(wgpu::TextureDimension::e2D,
                                1,
                                1,
                                1,
                                wgpu::TextureFormat::RGBA8Uint,
                                sample_usage | wgpu::TextureUsage::StorageBinding);
  {
    wgpu::TextureViewDescriptor vd = {};
    vd.dimension = wgpu::TextureViewDimension::e2D;
    dummy_view_uint_2d_ = dummy_tex_uint_2d_.CreateView(&vd);
    vd.dimension = wgpu::TextureViewDimension::e2DArray;
    dummy_view_uint_2d_array_ = dummy_tex_uint_2d_.CreateView(&vd);
  }

  dummy_tex_sint_2d_ = make_tex(wgpu::TextureDimension::e2D,
                                1,
                                1,
                                1,
                                wgpu::TextureFormat::RGBA8Sint,
                                sample_usage | wgpu::TextureUsage::StorageBinding);
  {
    wgpu::TextureViewDescriptor vd = {};
    vd.dimension = wgpu::TextureViewDimension::e2D;
    dummy_view_sint_2d_ = dummy_tex_sint_2d_.CreateView(&vd);
    vd.dimension = wgpu::TextureViewDimension::e2DArray;
    dummy_view_sint_2d_array_ = dummy_tex_sint_2d_.CreateView(&vd);
  }
}

void WGPUContext::init_blit_resources()
{
  if (!device_) {
    return;
  }

  wgpu::ShaderSourceWGSL wgsl = {};
  wgsl.code = WGPU_BLIT_WGSL;
  wgpu::ShaderModuleDescriptor sm = {};
  sm.label = "WGPUBlitShader";
  sm.nextInChain = &wgsl;
  blit_shader_ = device_.CreateShaderModule(&sm);

  wgpu::BindGroupLayoutEntry entries[3] = {};
  entries[0].binding = 0;
  entries[0].visibility = wgpu::ShaderStage::Fragment;
  entries[0].texture.sampleType = wgpu::TextureSampleType::Float;
  entries[0].texture.viewDimension = wgpu::TextureViewDimension::e2D;

  entries[1].binding = 1;
  entries[1].visibility = wgpu::ShaderStage::Fragment;
  entries[1].sampler.type = wgpu::SamplerBindingType::Filtering;

  entries[2].binding = 2;
  entries[2].visibility = wgpu::ShaderStage::Vertex;
  entries[2].buffer.type = wgpu::BufferBindingType::Uniform;

  wgpu::BindGroupLayoutDescriptor bgl_desc = {};
  bgl_desc.entryCount = 3;
  bgl_desc.entries = entries;
  blit_bgl_ = device_.CreateBindGroupLayout(&bgl_desc);

  wgpu::PipelineLayoutDescriptor pl_desc = {};
  pl_desc.bindGroupLayoutCount = 1;
  pl_desc.bindGroupLayouts = &blit_bgl_;
  blit_pl_ = device_.CreatePipelineLayout(&pl_desc);

  wgpu::SamplerDescriptor sd = {};
  sd.minFilter = wgpu::FilterMode::Linear;
  sd.magFilter = wgpu::FilterMode::Linear;
  sd.addressModeU = wgpu::AddressMode::ClampToEdge;
  sd.addressModeV = wgpu::AddressMode::ClampToEdge;
  blit_sampler_ = device_.CreateSampler(&sd);

  wgpu::BufferDescriptor bd = {};
  bd.size = 16;
  bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
  blit_params_normal_ = device_.CreateBuffer(&bd);
  blit_params_flip_ = device_.CreateBuffer(&bd);
  float p_norm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float p_flip[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  queue_.WriteBuffer(blit_params_normal_, 0, p_norm, sizeof(p_norm));
  queue_.WriteBuffer(blit_params_flip_, 0, p_flip, sizeof(p_flip));
}

void WGPUContext::activate()
{
  is_active_ = true;
  if (ghost_context_) {
    ghost_context_->activateDrawingContext();
  }
  immActivate();
}

void WGPUContext::deactivate()
{
  immDeactivate();
  end_active_render_pass();
  flush();
  is_active_ = false;
  if (ghost_context_) {
    ghost_context_->releaseDrawingContext();
  }
}

void WGPUContext::begin_frame()
{
  sync_backbuffer_size();
}

void WGPUContext::end_frame()
{
  end_active_render_pass();
  present_to_swapchain();
  flush();
}

void WGPUContext::flush()
{
  end_active_render_pass();
  if (active_encoder_ && queue_) {
    wgpu::CommandBuffer cmd = active_encoder_.Finish();
    active_encoder_ = nullptr;
    if (cmd) {
      queue_.Submit(1, &cmd);
    }
  }
  push_const_ring_offset_ = 0;
  temp_vert_ring_offset_ = 0;
  temp_idx_ring_offset_ = 0;
}

void WGPUContext::finish()
{
  flush();
}

void WGPUContext::memory_statistics_get(int *r_total_mem, int *r_free_mem)
{
  if (r_total_mem) {
    *r_total_mem = 512 * 1024;
  }
  if (r_free_mem) {
    *r_free_mem = 256 * 1024;
  }
}

bool WGPUContext::debug_capture_begin(const char * /*title*/)
{
  return false;
}
void WGPUContext::debug_capture_end() {}
void *WGPUContext::debug_capture_scope_create(const char * /*name*/)
{
  return nullptr;
}
bool WGPUContext::debug_capture_scope_begin(void * /*scope*/)
{
  return false;
}
void WGPUContext::debug_capture_scope_end(void * /*scope*/) {}

void WGPUContext::debug_unbind_all_ubo()
{
  wgpu_state_manager().ubo_unbind_all();
}

void WGPUContext::debug_unbind_all_ssbo()
{
  wgpu_state_manager().ssbo_unbind_all();
}

wgpu::CommandEncoder WGPUContext::command_encoder()
{
  if (!active_encoder_ && device_) {
    wgpu::CommandEncoderDescriptor desc = {};
    active_encoder_ = device_.CreateCommandEncoder(&desc);
  }
  return active_encoder_;
}

wgpu::RenderPassEncoder WGPUContext::ensure_render_pass()
{
  auto *fb = static_cast<WGPUFrameBuffer *>(active_fb);
  if (!fb) {
    return nullptr;
  }
  if (active_render_pass_ && active_pass_fb_ == fb) {
    fb->apply_viewport_and_scissor(active_render_pass_);
    return active_render_pass_;
  }
  end_active_render_pass();
  active_render_pass_ = fb->begin_render_pass(*this);
  active_pass_fb_ = active_render_pass_ ? fb : nullptr;
  return active_render_pass_;
}

void WGPUContext::end_active_render_pass()
{
  if (active_render_pass_) {
    active_render_pass_.End();
    active_render_pass_ = nullptr;
    active_pass_fb_ = nullptr;
  }
}

void WGPUContext::sync_backbuffer_size()
{
  if (!ghost_context_ || !back_left) {
    return;
  }
  GHOST_WebGPUHandles handles = {};
  if (ghost_context_->getWebGPUHandles(handles) == GHOST_kSuccess && handles.width > 0 &&
      handles.height > 0)
  {
    static_cast<WGPUFrameBuffer *>(back_left)->ensure_backbuffer_size(
        *this, handles.width, handles.height);
  }
}

void WGPUContext::present_to_swapchain()
{
  if (!ghost_context_ || !back_left || !device_) {
    return;
  }
  auto *back = static_cast<WGPUFrameBuffer *>(back_left);
  wgpu::TextureView src_view = back->backbuffer_sample_view();
  if (!src_view) {
    return;
  }

  GHOST_WebGPUHandles handles = {};
  if (ghost_context_->getWebGPUHandles(handles) != GHOST_kSuccess || !handles.current_texture_view)
  {
    return;
  }

  wgpuTextureViewAddRef(static_cast<WGPUTextureView>(handles.current_texture_view));
  wgpu::TextureView swap_view = wgpu::TextureView::Acquire(
      static_cast<WGPUTextureView>(handles.current_texture_view));
  wgpu::TextureFormat swap_fmt = static_cast<wgpu::TextureFormat>(handles.surface_format);

  /* Flip Y when presenting our OpenGL-oriented backbuffer onto the top-down WebGPU canvas. */
  blit_texture(src_view,
               swap_view,
               swap_fmt,
               0,
               0,
               int(handles.width),
               int(handles.height),
               int(handles.width),
               int(handles.height),
               true);
}

WGPUBufferBinding WGPUContext::alloc_push_constants(const void *data, size_t size)
{
  if (!push_const_ring_ || size == 0) {
    return {dummy_buffer_, 0, 256};
  }
  const uint64_t aligned = align_up(size, 256);
  if (push_const_ring_offset_ + aligned > push_const_ring_size_) {
    flush();
  }
  const uint64_t off = push_const_ring_offset_;
  push_const_ring_offset_ += aligned;
  const uint64_t write_sz = align_up(size, 4);
  if (data) {
    queue_.WriteBuffer(push_const_ring_, off, data, write_sz);
  }
  return {push_const_ring_, off, std::max<uint64_t>(16, write_sz)};
}

WGPUBufferBinding WGPUContext::alloc_temp_vertices(const void *data, size_t size)
{
  if (!temp_vert_ring_ || size == 0) {
    return {dummy_buffer_, 0, 256};
  }
  const uint64_t aligned = align_up(size, 256);
  if (aligned > temp_vert_ring_size_) {
    /* Oversized immediate draw: allocate a larger ring buffer. */
    flush();
    temp_vert_ring_.Destroy();
    temp_vert_ring_size_ = align_up(aligned * 2, 4096);
    wgpu::BufferDescriptor bd = {};
    bd.size = temp_vert_ring_size_;
    bd.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::Storage |
               wgpu::BufferUsage::CopyDst;
    temp_vert_ring_ = device_.CreateBuffer(&bd);
  }
  else if (temp_vert_ring_offset_ + aligned > temp_vert_ring_size_) {
    flush();
  }
  const uint64_t off = temp_vert_ring_offset_;
  temp_vert_ring_offset_ += aligned;
  const uint64_t write_sz = align_up(size, 4);
  if (data) {
    if (write_sz == size) {
      queue_.WriteBuffer(temp_vert_ring_, off, data, write_sz);
    }
    else {
      std::vector<uint8_t> tmp(write_sz, 0);
      memcpy(tmp.data(), data, size);
      queue_.WriteBuffer(temp_vert_ring_, off, tmp.data(), write_sz);
    }
  }
  return {temp_vert_ring_, off, write_sz};
}

WGPUBufferBinding WGPUContext::alloc_temp_indices(const void *data, size_t size)
{
  if (!temp_idx_ring_ || size == 0) {
    return {dummy_buffer_, 0, 16};
  }
  const uint64_t aligned = align_up(size, 256);
  if (aligned > temp_idx_ring_size_) {
    flush();
    temp_idx_ring_.Destroy();
    temp_idx_ring_size_ = align_up(aligned * 2, 4096);
    wgpu::BufferDescriptor bd = {};
    bd.size = temp_idx_ring_size_;
    bd.usage = wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst;
    temp_idx_ring_ = device_.CreateBuffer(&bd);
  }
  else if (temp_idx_ring_offset_ + aligned > temp_idx_ring_size_) {
    flush();
  }
  const uint64_t off = temp_idx_ring_offset_;
  temp_idx_ring_offset_ += aligned;
  const uint64_t write_sz = align_up(size, 4);
  if (data) {
    queue_.WriteBuffer(temp_idx_ring_, off, data, write_sz);
  }
  return {temp_idx_ring_, off, write_sz};
}

wgpu::TextureView WGPUContext::dummy_texture_view(shader::ImageType type)
{
  using shader::ImageType;
  switch (type) {
    case ImageType::Float1D:
    case ImageType::Int1D:
    case ImageType::Uint1D:
      return dummy_view_1d_;
    case ImageType::Float2DArray:
    case ImageType::Float1DArray:
      return dummy_view_2d_array_;
    case ImageType::Uint2DArray:
    case ImageType::Uint1DArray:
    case ImageType::AtomicUint2DArray:
      return dummy_view_uint_2d_array_;
    case ImageType::Int2DArray:
    case ImageType::Int1DArray:
    case ImageType::AtomicInt2DArray:
      return dummy_view_sint_2d_array_;
    case ImageType::Float3D:
    case ImageType::Int3D:
    case ImageType::Uint3D:
      return dummy_view_3d_;
    case ImageType::FloatCube:
    case ImageType::IntCube:
    case ImageType::UintCube:
    case ImageType::ShadowCube:
    case ImageType::DepthCube:
      return dummy_view_cube_;
    case ImageType::FloatCubeArray:
    case ImageType::IntCubeArray:
    case ImageType::UintCubeArray:
    case ImageType::ShadowCubeArray:
    case ImageType::DepthCubeArray:
      return dummy_view_cube_array_;
    case ImageType::Shadow2D:
    case ImageType::Depth2D:
      return dummy_view_depth_;
    case ImageType::Shadow2DArray:
    case ImageType::Depth2DArray:
      return dummy_view_depth_array_;
    case ImageType::Uint2D:
    case ImageType::AtomicUint2D:
      return dummy_view_uint_2d_;
    case ImageType::Int2D:
    case ImageType::AtomicInt2D:
      return dummy_view_sint_2d_;
    default:
      return dummy_view_2d_;
  }
}

wgpu::TextureView WGPUContext::dummy_storage_view(wgpu::TextureFormat fmt,
                                                  wgpu::TextureViewDimension dim)
{
  const uint64_t key = (uint64_t(fmt) << 8) | uint64_t(dim);
  auto it = dummy_storage_views_.find(key);
  if (it != dummy_storage_views_.end()) {
    return it->second;
  }
  wgpu::TextureDescriptor td = {};
  td.label = "DummyStorageTex";
  td.dimension = (dim == wgpu::TextureViewDimension::e1D) ? wgpu::TextureDimension::e1D :
                 (dim == wgpu::TextureViewDimension::e3D) ? wgpu::TextureDimension::e3D :
                                                            wgpu::TextureDimension::e2D;
  const uint32_t layers = (dim == wgpu::TextureViewDimension::Cube ||
                           dim == wgpu::TextureViewDimension::CubeArray) ?
                              6u :
                              1u;
  td.size = {1, 1, layers};
  td.mipLevelCount = 1;
  td.sampleCount = 1;
  td.format = fmt;
  td.usage = wgpu::TextureUsage::StorageBinding | wgpu::TextureUsage::TextureBinding |
             wgpu::TextureUsage::CopyDst;
  wgpu::Texture tex = device_.CreateTexture(&td);
  wgpu::TextureViewDescriptor vd = {};
  vd.format = fmt;
  vd.dimension = dim;
  vd.baseMipLevel = 0;
  vd.mipLevelCount = 1;
  vd.baseArrayLayer = 0;
  vd.arrayLayerCount = (td.dimension == wgpu::TextureDimension::e3D) ? 1u : layers;
  wgpu::TextureView view = tex ? tex.CreateView(&vd) : dummy_view_2d_;
  if (tex) {
    dummy_storage_textures_[key] = tex;
    dummy_storage_views_[key] = view;
  }
  return view;
}

wgpu::Sampler WGPUContext::get_sampler(GPUSamplerState state, bool compare, bool filterable)
{
  uint64_t key = (uint64_t(state.filtering) & 0xFF) |
                 ((uint64_t(state.extend_x) & 0xF) << 8) |
                 ((uint64_t(state.extend_yz) & 0xF) << 12) |
                 ((uint64_t(compare) & 1) << 16) |
                 ((uint64_t(filterable) & 1) << 17);
  auto it = sampler_cache_.find(key);
  if (it != sampler_cache_.end()) {
    return it->second;
  }

  wgpu::SamplerDescriptor sd = {};
  sd.addressModeU = to_wgpu_address_mode(state.extend_x);
  sd.addressModeV = to_wgpu_address_mode(state.extend_yz);
  sd.addressModeW = to_wgpu_address_mode(state.extend_yz);

  const bool linear = filterable && ((state.filtering & GPU_SAMPLER_FILTERING_LINEAR) != 0);
  sd.magFilter = linear ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
  sd.minFilter = linear ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
  sd.mipmapFilter = (filterable && (state.filtering & GPU_SAMPLER_FILTERING_MIPMAP)) ?
                        wgpu::MipmapFilterMode::Linear :
                        wgpu::MipmapFilterMode::Nearest;
  if (compare) {
    sd.compare = wgpu::CompareFunction::LessEqual;
  }
  wgpu::Sampler s = device_.CreateSampler(&sd);
  sampler_cache_[key] = s;
  return s;
}

void WGPUContext::blit_texture(wgpu::TextureView src_view,
                               wgpu::TextureView dst_view,
                               wgpu::TextureFormat dst_format,
                               int dst_x,
                               int dst_y,
                               int dst_w,
                               int dst_h,
                               int target_w,
                               int target_h,
                               bool flip_y)
{
  if (!device_ || !blit_shader_ || !src_view || !dst_view || dst_w <= 0 || dst_h <= 0) {
    return;
  }

  end_active_render_pass();

  uint32_t fmt_key = static_cast<uint32_t>(dst_format);
  wgpu::RenderPipeline pipeline;
  auto it = blit_pipelines_.find(fmt_key);
  if (it != blit_pipelines_.end()) {
    pipeline = it->second;
  }
  else {
    wgpu::ColorTargetState target = {};
    target.format = dst_format;
    target.writeMask = wgpu::ColorWriteMask::All;

    wgpu::FragmentState frag = {};
    frag.module = blit_shader_;
    frag.entryPoint = "fs_main";
    frag.targetCount = 1;
    frag.targets = &target;

    wgpu::RenderPipelineDescriptor rp = {};
    rp.label = "WGPUBlitPipeline";
    rp.layout = blit_pl_;
    rp.vertex.module = blit_shader_;
    rp.vertex.entryPoint = "vs_main";
    rp.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rp.fragment = &frag;
    rp.multisample.count = 1;
    rp.multisample.mask = 0xFFFFFFFFu;
    pipeline = device_.CreateRenderPipeline(&rp);
    blit_pipelines_[fmt_key] = pipeline;
  }

  if (!pipeline) {
    return;
  }

  wgpu::BindGroupEntry entries[3] = {};
  entries[0].binding = 0;
  entries[0].textureView = src_view;
  entries[1].binding = 1;
  entries[1].sampler = blit_sampler_;
  entries[2].binding = 2;
  entries[2].buffer = flip_y ? blit_params_flip_ : blit_params_normal_;
  entries[2].offset = 0;
  entries[2].size = 16;

  wgpu::BindGroupDescriptor bgd = {};
  bgd.layout = blit_bgl_;
  bgd.entryCount = 3;
  bgd.entries = entries;
  wgpu::BindGroup bg = device_.CreateBindGroup(&bgd);

  wgpu::RenderPassColorAttachment color = {};
  color.view = dst_view;
  color.loadOp = (dst_x == 0 && dst_y == 0 && dst_w == target_w && dst_h == target_h) ?
                     wgpu::LoadOp::Clear :
                     wgpu::LoadOp::Load;
  color.storeOp = wgpu::StoreOp::Store;
  color.clearValue = {0.0, 0.0, 0.0, 1.0};

  wgpu::RenderPassDescriptor rpd = {};
  rpd.label = flip_y ? "PresentBlit" : "FramebufferBlit";
  rpd.colorAttachmentCount = 1;
  rpd.colorAttachments = &color;

  wgpu::RenderPassEncoder pass = command_encoder().BeginRenderPass(&rpd);
  if (pass) {
    float vx = float(std::clamp(dst_x, 0, std::max(0, target_w - 1)));
    float vy = float(std::clamp(dst_y, 0, std::max(0, target_h - 1)));
    float vw = float(std::clamp(dst_w, 1, std::max(1, target_w - int(vx))));
    float vh = float(std::clamp(dst_h, 1, std::max(1, target_h - int(vy))));
    pass.SetViewport(vx, vy, vw, vh, 0.0f, 1.0f);
    pass.SetScissorRect(uint32_t(vx), uint32_t(vy), uint32_t(vw), uint32_t(vh));
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);
    pass.Draw(3, 1, 0, 0);
    pass.End();
  }
}

}  // namespace blender::gpu
