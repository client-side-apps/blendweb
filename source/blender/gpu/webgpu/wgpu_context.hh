/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GHOST_IContext.hh"
#include "GHOST_WebGPU.hh"
#include "gpu_context_private.hh"
#include "gpu_shader_create_info.hh"
#include "wgpu_common.hh"
#include "wgpu_state.hh"

#include <unordered_map>

namespace blender::gpu {

class WGPUFrameBuffer;

class WGPUContext : public Context {
 public:
  WGPUContext(GHOST_IWindow *ghost_window, GHOST_IContext *ghost_context);
  ~WGPUContext() override;

  static WGPUContext *get()
  {
    return static_cast<WGPUContext *>(Context::get());
  }

  void activate() override;
  void deactivate() override;
  void begin_frame() override;
  void end_frame() override;

  void flush() override;
  void finish() override;

  void memory_statistics_get(int *r_total_mem, int *r_free_mem) override;

  bool debug_capture_begin(const char *title) override;
  void debug_capture_end() override;
  void *debug_capture_scope_create(const char *name) override;
  bool debug_capture_scope_begin(void *scope) override;
  void debug_capture_scope_end(void *scope) override;

  void debug_unbind_all_ubo() override;
  void debug_unbind_all_ssbo() override;

  wgpu::Device device() const
  {
    return device_;
  }
  wgpu::Queue queue() const
  {
    return queue_;
  }
  bool has_depth32_stencil8() const
  {
    return has_depth32_stencil8_;
  }

  WGPUStateManager &wgpu_state_manager()
  {
    return *static_cast<WGPUStateManager *>(state_manager);
  }

  wgpu::CommandEncoder command_encoder();
  wgpu::RenderPassEncoder ensure_render_pass();
  void end_active_render_pass();
  bool has_pending_commands() const
  {
    return bool(active_encoder_);
  }

  void sync_backbuffer_size();
  void present_to_swapchain();

  WGPUBufferBinding alloc_push_constants(const void *data, size_t size);
  WGPUBufferBinding alloc_temp_vertices(const void *data, size_t size);
  WGPUBufferBinding alloc_temp_indices(const void *data, size_t size);

  wgpu::Buffer dummy_buffer() const
  {
    return dummy_buffer_;
  }
  wgpu::TextureView dummy_texture_view(shader::ImageType type);
  wgpu::TextureView dummy_storage_view(wgpu::TextureFormat fmt, wgpu::TextureViewDimension dim);
  wgpu::Sampler get_sampler(GPUSamplerState state, bool compare, bool filterable);

  void blit_texture(wgpu::TextureView src_view,
                    wgpu::TextureView dst_view,
                    wgpu::TextureFormat dst_format,
                    int dst_x,
                    int dst_y,
                    int dst_w,
                    int dst_h,
                    int target_w,
                    int target_h,
                    bool flip_y);

 private:
  void init_internal_resources();
  void init_blit_resources();

  GHOST_IContext *ghost_context_ = nullptr;
  wgpu::Device device_;
  wgpu::Queue queue_;
  bool has_depth32_stencil8_ = false;

  wgpu::CommandEncoder active_encoder_;
  wgpu::RenderPassEncoder active_render_pass_;
  WGPUFrameBuffer *active_pass_fb_ = nullptr;

  /* Ring buffers for per-draw push constants, immediate vertices, and expanded indices. */
  wgpu::Buffer push_const_ring_;
  uint64_t push_const_ring_size_ = 4 * 1024 * 1024;
  uint64_t push_const_ring_offset_ = 0;

  wgpu::Buffer temp_vert_ring_;
  uint64_t temp_vert_ring_size_ = 8 * 1024 * 1024;
  uint64_t temp_vert_ring_offset_ = 0;

  wgpu::Buffer temp_idx_ring_;
  uint64_t temp_idx_ring_size_ = 2 * 1024 * 1024;
  uint64_t temp_idx_ring_offset_ = 0;

  /* Dummy resources to keep bind groups valid when a slot is unbound. */
  wgpu::Buffer dummy_buffer_;
  wgpu::Texture dummy_tex_1d_;
  wgpu::TextureView dummy_view_1d_;
  wgpu::Texture dummy_tex_2d_;
  wgpu::TextureView dummy_view_2d_;
  wgpu::TextureView dummy_view_2d_array_;
  wgpu::Texture dummy_tex_3d_;
  wgpu::TextureView dummy_view_3d_;
  wgpu::Texture dummy_tex_cube_;
  wgpu::TextureView dummy_view_cube_;
  wgpu::TextureView dummy_view_cube_array_;
  wgpu::Texture dummy_tex_depth_;
  wgpu::TextureView dummy_view_depth_;
  wgpu::TextureView dummy_view_depth_array_;
  wgpu::Texture dummy_tex_uint_2d_;
  wgpu::TextureView dummy_view_uint_2d_;
  wgpu::TextureView dummy_view_uint_2d_array_;
  wgpu::Texture dummy_tex_sint_2d_;
  wgpu::TextureView dummy_view_sint_2d_;
  wgpu::TextureView dummy_view_sint_2d_array_;
  std::unordered_map<uint64_t, wgpu::Texture> dummy_storage_textures_;
  std::unordered_map<uint64_t, wgpu::TextureView> dummy_storage_views_;

  std::unordered_map<uint64_t, wgpu::Sampler> sampler_cache_;

  /* Builtin WGSL blit / swapchain present pipeline. */
  wgpu::ShaderModule blit_shader_;
  wgpu::BindGroupLayout blit_bgl_;
  wgpu::PipelineLayout blit_pl_;
  wgpu::Sampler blit_sampler_;
  wgpu::Buffer blit_params_normal_;
  wgpu::Buffer blit_params_flip_;
  std::unordered_map<uint32_t, wgpu::RenderPipeline> blit_pipelines_;
};

}  // namespace blender::gpu
