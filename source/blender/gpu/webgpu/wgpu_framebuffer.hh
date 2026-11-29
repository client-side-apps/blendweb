/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_framebuffer_private.hh"
#include "wgpu_common.hh"

#include <array>

namespace blender::gpu {

class WGPUContext;
class WGPUTexture;

class WGPUFrameBuffer : public FrameBuffer {
 public:
  explicit WGPUFrameBuffer(const char *name, bool is_backbuffer = false);
  ~WGPUFrameBuffer() override;

  void bind(bool enabled_srgb) override;
  bool check(char err_out[256]) override;
  void clear(GPUFrameBufferBits buffers,
             const double4 clear_color,
             float clear_depth,
             uint clear_stencil) override;
  void clear_multi(Span<double4> clear_cols) override;
  void clear_attachment(GPUAttachmentType type, const double4 clear_value) override;
  void attachment_set_loadstore_op(GPUAttachmentType type, GPULoadStore ls) override;

  void read(GPUFrameBufferBits planes,
            eGPUDataFormat format,
            const int area[4],
            int channel_len,
            int slot,
            void *r_data) override;

  void blit_to(GPUFrameBufferBits planes,
               int src_slot,
               FrameBuffer *dst,
               int dst_slot,
               int dst_offset_x,
               int dst_offset_y) override;

  bool is_backbuffer() const
  {
    return is_backbuffer_;
  }

  void ensure_backbuffer_size(WGPUContext &ctx, uint32_t width, uint32_t height);
  wgpu::TextureView backbuffer_sample_view() const
  {
    return backbuffer_color_view_;
  }

  /* Prepare a RenderPassEncoder for drawing into this framebuffer. */
  wgpu::RenderPassEncoder begin_render_pass(WGPUContext &ctx);
  void apply_viewport_and_scissor(wgpu::RenderPassEncoder &pass);

  void fill_pipeline_formats(uint32_t &r_color_count,
                             std::array<wgpu::TextureFormat, 8> &r_color_formats,
                             wgpu::TextureFormat &r_depth_format) const;

 protected:
  void subpass_transition_impl(const GPUAttachmentState depth_attachment_state,
                               Span<GPUAttachmentState> color_attachment_states) override;

 private:
  bool is_backbuffer_ = false;
  bool srgb_enabled_ = false;

  /* Persistent internal textures for the default window backbuffer. */
  wgpu::Texture backbuffer_color_;
  wgpu::TextureView backbuffer_color_view_;
  wgpu::Texture backbuffer_depth_;
  wgpu::TextureView backbuffer_depth_view_;
  wgpu::TextureFormat backbuffer_depth_format_ = wgpu::TextureFormat::Depth24PlusStencil8;

  /* Lazy dummy color attachment for attachment-less framebuffers (e.g. shadow tag update). */
  wgpu::Texture dummy_color_;
  wgpu::TextureView dummy_color_view_;
  uint32_t dummy_color_w_ = 0;
  uint32_t dummy_color_h_ = 0;

  /* Pending clear state applied on the next render pass. */
  std::array<bool, GPU_FB_MAX_COLOR_ATTACHMENT> pending_color_clear_ = {};
  std::array<double4, GPU_FB_MAX_COLOR_ATTACHMENT> pending_color_value_ = {};
  bool pending_depth_clear_ = false;
  float pending_depth_value_ = 1.0f;
  bool pending_stencil_clear_ = false;
  uint32_t pending_stencil_value_ = 0;
  std::array<GPULoadStore, GPU_FB_MAX_ATTACHMENT> load_store_ = {};

  /* Active subpass attachment transition state (reset on bind/clear). */
  bool has_subpass_override_ = false;
  std::array<GPUAttachmentState, GPU_FB_MAX_COLOR_ATTACHMENT> subpass_color_states_ = {};
};

}  // namespace blender::gpu
