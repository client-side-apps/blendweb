/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_backend.hh"

#include "wgpu_batch.hh"
#include "wgpu_buffers.hh"
#include "wgpu_context.hh"
#include "wgpu_framebuffer.hh"
#include "wgpu_shader.hh"
#include "wgpu_stubs.hh"
#include "wgpu_texture.hh"

#include "GHOST_WebGPU.hh"
#include "gpu_capabilities_private.hh"
#include "gpu_platform_private.hh"
#include "gpu_shader_private.hh"
#include "gpu_texture_pool_private.hh"

#include <glslang/Public/ShaderLang.h>

namespace blender::gpu {

static bool g_glslang_initialized = false;

bool WGPUBackend::is_supported()
{
  return GHOST_WebGPU_IsReady();
}

WGPUBackend::WGPUBackend()
{
  if (!g_glslang_initialized) {
    glslang::InitializeProcess();
    g_glslang_initialized = true;
  }

  GPG.init(GPU_DEVICE_ANY,
           GPU_OS_UNIX,
           GPU_DRIVER_ANY,
           GPU_SUPPORT_LEVEL_SUPPORTED,
           GPU_BACKEND_WEBGPU,
           "WebGPU",
           "Browser WebGPU",
           "1.0",
           GPU_ARCHITECTURE_IMR);

  GCaps.max_texture_size = 8192;
  GCaps.max_texture_3d_size = 2048;
  GCaps.max_buffer_texture_size = 1 << 24;
  GCaps.max_texture_layers = 256;
  GCaps.max_textures = 16;
  GCaps.max_images = 8;
  GCaps.max_work_group_count[0] = 65535;
  GCaps.max_work_group_count[1] = 65535;
  GCaps.max_work_group_count[2] = 65535;
  GCaps.max_work_group_size[0] = 256;
  GCaps.max_work_group_size[1] = 256;
  GCaps.max_work_group_size[2] = 64;
  GCaps.max_uniforms_vert = 512;
  GCaps.max_uniforms_frag = 512;
  GCaps.max_batch_indices = 1 << 24;
  GCaps.max_batch_vertices = 1 << 24;
  GCaps.max_vertex_attribs = 16;
  GCaps.max_varying_floats = 64;
  GCaps.max_shader_storage_buffer_bindings = 16;
  GCaps.max_compute_shader_storage_blocks = 8;
  GCaps.max_uniform_buffer_size = 65536;
  GCaps.max_storage_buffer_size = 128 * 1024 * 1024;
  GCaps.storage_buffer_alignment = 256;

  GCaps.mem_stats_support = false;
  GCaps.geometry_shader_support = false;
  GCaps.hdr_viewport_support = false;
  GCaps.multi_viewport_support = false;
  GCaps.stencil_export_support = false;
  GCaps.ray_query_support = false;
  GCaps.vertex_pipeline_stores_and_atomics_support = false;
  GCaps.srgb_write_direct_support = false;
  GCaps.srgb_write_view_support = false;

  GCaps.max_parallel_compilations = 0;
  GCaps.use_main_context_workaround = true;
  GCaps.use_subprocess_shader_compilations = false;
  GCaps.frontbuffer_read_workaround = true;
  GCaps.minimum_per_vertex_stride = 4;

  compiler_ = new ShaderCompiler(0, GPUWorker::ContextType::Main, false);
}

WGPUBackend::~WGPUBackend()
{
  delete compiler_;
  compiler_ = nullptr;
}

void WGPUBackend::init_resources() {}
void WGPUBackend::delete_resources() {}

void WGPUBackend::compute_dispatch(int groups_x_len, int groups_y_len, int groups_z_len)
{
  if (groups_x_len <= 0 || groups_y_len <= 0 || groups_z_len <= 0) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->shader) {
    return;
  }
  auto *sh = static_cast<WGPUShader *>(ctx->shader);
  if (!sh->is_valid() || !sh->is_compute()) {
    return;
  }

  wgpu::ComputePipeline pipeline = sh->get_or_create_compute_pipeline(*ctx);
  wgpu::BindGroup bg = sh->create_bind_group(*ctx);
  if (!pipeline || !bg) {
    return;
  }

  ctx->end_active_render_pass();
  wgpu::ComputePassDescriptor cpd = {};
  wgpu::ComputePassEncoder pass = ctx->command_encoder().BeginComputePass(&cpd);
  if (pass) {
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);
    pass.DispatchWorkgroups(uint32_t(groups_x_len), uint32_t(groups_y_len), uint32_t(groups_z_len));
    pass.End();
  }
}

void WGPUBackend::compute_dispatch_indirect(StorageBuf *indirect_buf)
{
  if (!indirect_buf) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->shader) {
    return;
  }
  auto *sh = static_cast<WGPUShader *>(ctx->shader);
  if (!sh->is_valid() || !sh->is_compute()) {
    return;
  }
  auto *ssbo = static_cast<WGPUStorageBuf *>(indirect_buf);
  wgpu::Buffer ibuf = ssbo->wgpu_buffer();
  wgpu::ComputePipeline pipeline = sh->get_or_create_compute_pipeline(*ctx);
  wgpu::BindGroup bg = sh->create_bind_group(*ctx);
  if (!ibuf || !pipeline || !bg) {
    return;
  }

  ctx->end_active_render_pass();
  wgpu::ComputePassDescriptor cpd = {};
  wgpu::ComputePassEncoder pass = ctx->command_encoder().BeginComputePass(&cpd);
  if (pass) {
    pass.SetPipeline(pipeline);
    pass.SetBindGroup(0, bg);
    pass.DispatchWorkgroupsIndirect(ibuf, 0);
    pass.End();
  }
}

Context *WGPUBackend::context_alloc(GHOST_IWindow *ghost_window, GHOST_IContext *ghost_context)
{
  return new WGPUContext(ghost_window, ghost_context);
}

Batch *WGPUBackend::batch_alloc()
{
  return new WGPUBatch();
}

Fence *WGPUBackend::fence_alloc()
{
  return new WGPUFence();
}

WorkInFlight *WGPUBackend::work_in_flight_alloc(unsigned int max_in_flight)
{
  return new WGPUWorkInFlight(max_in_flight);
}

FrameBuffer *WGPUBackend::framebuffer_alloc(const char *name)
{
  return new WGPUFrameBuffer(name, false);
}

IndexBuf *WGPUBackend::indexbuf_alloc()
{
  return new WGPUIndexBuf();
}

PixelBuffer *WGPUBackend::pixelbuf_alloc(size_t size)
{
  return new WGPUPixelBuffer(size);
}

QueryPool *WGPUBackend::querypool_alloc()
{
  return new WGPUQueryPool();
}

Shader *WGPUBackend::shader_alloc(const char *name)
{
  return new WGPUShader(name);
}

Texture *WGPUBackend::texture_alloc(const char *name)
{
  return new WGPUTexture(name);
}

TexturePool *WGPUBackend::texturepool_alloc()
{
  return new TexturePoolImpl();
}

UniformBuf *WGPUBackend::uniformbuf_alloc(size_t size, const char *name)
{
  return new WGPUUniformBuf(size, name);
}

StorageBuf *WGPUBackend::storagebuf_alloc(size_t size, GPUUsageType usage, const char *name)
{
  return new WGPUStorageBuf(size, usage, name);
}

VertBuf *WGPUBackend::vertbuf_alloc()
{
  return new WGPUVertBuf();
}

TopLevelAS *WGPUBackend::tlas_alloc(const char *name)
{
  return new WGPUTopLevelAS(name);
}

BottomLevelAS *WGPUBackend::blas_alloc(const char *name)
{
  return new WGPUBottomLevelAS(name);
}

void WGPUBackend::shader_cache_dir_clear_old() {}
void WGPUBackend::render_begin() {}
void WGPUBackend::render_end() {}
void WGPUBackend::render_step(bool /*force_resource_release*/)
{
  if (WGPUContext *ctx = WGPUContext::get()) {
    ctx->flush();
  }
}

}  // namespace blender::gpu
