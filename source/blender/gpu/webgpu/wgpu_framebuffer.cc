/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_framebuffer.hh"

#include "GPU_state.hh"
#include "GPU_texture.hh"

#include "wgpu_context.hh"
#include "wgpu_texture.hh"

#include <algorithm>
#include <cstring>

namespace blender::gpu {

WGPUFrameBuffer::WGPUFrameBuffer(const char *name, bool is_backbuffer)
    : FrameBuffer(name), is_backbuffer_(is_backbuffer)
{
  pending_color_clear_.fill(false);
  pending_color_value_.fill(double4(0.0));
  for (GPULoadStore &ls : load_store_) {
    ls = {GPU_LOADACTION_LOAD, GPU_STOREACTION_STORE};
  }
}

WGPUFrameBuffer::~WGPUFrameBuffer()
{
  if (backbuffer_color_) {
    backbuffer_color_.Destroy();
  }
  if (backbuffer_depth_) {
    backbuffer_depth_.Destroy();
  }
  if (dummy_color_) {
    dummy_color_.Destroy();
  }
}

void WGPUFrameBuffer::ensure_backbuffer_size(WGPUContext &ctx, uint32_t width, uint32_t height)
{
  if (!is_backbuffer_) {
    return;
  }
  width = std::max(1u, width);
  height = std::max(1u, height);
  if (backbuffer_color_ && width_ == int(width) && height_ == int(height)) {
    return;
  }

  ctx.end_active_render_pass();
  if (backbuffer_color_) {
    backbuffer_color_.Destroy();
    backbuffer_color_ = nullptr;
    backbuffer_color_view_ = nullptr;
  }
  if (backbuffer_depth_) {
    backbuffer_depth_.Destroy();
    backbuffer_depth_ = nullptr;
    backbuffer_depth_view_ = nullptr;
  }

  wgpu::TextureDescriptor cdesc = {};
  cdesc.label = "BackBufferColor";
  cdesc.dimension = wgpu::TextureDimension::e2D;
  cdesc.size = {width, height, 1};
  cdesc.mipLevelCount = 1;
  cdesc.sampleCount = 1;
  cdesc.format = wgpu::TextureFormat::RGBA8Unorm;
  cdesc.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding |
                wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst;
  backbuffer_color_ = ctx.device().CreateTexture(&cdesc);
  backbuffer_color_view_ = backbuffer_color_.CreateView();

  backbuffer_depth_format_ = ctx.has_depth32_stencil8() ?
                                 wgpu::TextureFormat::Depth32FloatStencil8 :
                                 wgpu::TextureFormat::Depth24PlusStencil8;
  wgpu::TextureDescriptor ddesc = {};
  ddesc.label = "BackBufferDepthStencil";
  ddesc.dimension = wgpu::TextureDimension::e2D;
  ddesc.size = {width, height, 1};
  ddesc.mipLevelCount = 1;
  ddesc.sampleCount = 1;
  ddesc.format = backbuffer_depth_format_;
  ddesc.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
  backbuffer_depth_ = ctx.device().CreateTexture(&ddesc);
  backbuffer_depth_view_ = backbuffer_depth_.CreateView();

  size_set(int(width), int(height));
  viewport_reset();
  scissor_reset();

  /* Initial clear to dark Blender background so uninitialized pixels never show. */
  pending_color_clear_[0] = true;
  pending_color_value_[0] = double4(0.18, 0.18, 0.18, 1.0);
  pending_depth_clear_ = true;
  pending_depth_value_ = 1.0f;
  pending_stencil_clear_ = true;
  pending_stencil_value_ = 0;
}

void WGPUFrameBuffer::bind(bool enabled_srgb)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  ctx->end_active_render_pass();

  if (is_backbuffer_) {
    ctx->sync_backbuffer_size();
  }
  else {
    /* Update dimensions from first valid attachment. */
    int new_w = width_;
    int new_h = height_;
    for (int i = 0; i < GPU_FB_MAX_ATTACHMENT; i++) {
      if (attachments_[i].tex) {
        int3 sz = attachments_[i].tex->mip_size_get(attachments_[i].mip);
        new_w = std::max(1, sz.x);
        new_h = std::max(1, sz.y);
        break;
      }
    }
    const bool size_changed = (new_w != width_ || new_h != height_);
    width_ = new_w;
    height_ = new_h;
    if (dirty_attachments_ || size_changed || viewport_[0][2] <= 0 || viewport_[0][3] <= 0) {
      this->viewport_reset();
      this->scissor_reset();
      dirty_attachments_ = false;
    }
  }

  bool fb_is_srgb = false;
  if (!is_backbuffer_) {
    for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT; i++) {
      if (attachments_[GPU_FB_COLOR_ATTACHMENT0 + i].tex) {
        fb_is_srgb = (attachments_[GPU_FB_COLOR_ATTACHMENT0 + i].tex->format_flag_get() &
                      GPU_FORMAT_SRGB) != 0;
        break;
      }
    }
  }

  srgb_enabled_ = enabled_srgb;
  has_subpass_override_ = false;
  ctx->active_fb = this;
  ctx->shader_builtin_srgb_transform = (enabled_srgb && fb_is_srgb) ? 1 : 0;
  ctx->shader_builtin_srgb_is_dirty = true;
  dirty_state_ = true;
}

bool WGPUFrameBuffer::check(char err_out[256])
{
  if (err_out) {
    err_out[0] = '\0';
  }
  return true;
}

void WGPUFrameBuffer::clear(GPUFrameBufferBits buffers,
                            const double4 clear_color,
                            float clear_depth,
                            uint clear_stencil)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  ctx->end_active_render_pass();

  if (buffers & GPU_COLOR_BIT) {
    if (is_backbuffer_) {
      pending_color_clear_[0] = true;
      pending_color_value_[0] = clear_color;
    }
    else {
      for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT; i++) {
        if (attachments_[GPU_FB_COLOR_ATTACHMENT0 + i].tex) {
          pending_color_clear_[i] = true;
          pending_color_value_[i] = clear_color;
        }
      }
    }
  }
  if (buffers & GPU_DEPTH_BIT) {
    pending_depth_clear_ = true;
    pending_depth_value_ = clear_depth;
  }
  if (buffers & GPU_STENCIL_BIT) {
    pending_stencil_clear_ = true;
    pending_stencil_value_ = clear_stencil;
  }

  /* Execute the clear render pass immediately so clears are never lost if no draw follows. */
  wgpu::RenderPassEncoder pass = begin_render_pass(*ctx);
  if (pass) {
    pass.End();
  }
}

void WGPUFrameBuffer::clear_multi(Span<double4> clear_cols)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  ctx->end_active_render_pass();

  for (int i = 0; i < int(clear_cols.size()) && i < GPU_FB_MAX_COLOR_ATTACHMENT; i++) {
    if (is_backbuffer_ ? (i == 0) : (attachments_[GPU_FB_COLOR_ATTACHMENT0 + i].tex != nullptr)) {
      pending_color_clear_[i] = true;
      pending_color_value_[i] = clear_cols[i];
    }
  }
  wgpu::RenderPassEncoder pass = begin_render_pass(*ctx);
  if (pass) {
    pass.End();
  }
}

void WGPUFrameBuffer::clear_attachment(GPUAttachmentType type, const double4 clear_value)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx) {
    return;
  }
  ctx->end_active_render_pass();

  if (type >= GPU_FB_COLOR_ATTACHMENT0) {
    int slot = type - GPU_FB_COLOR_ATTACHMENT0;
    if (slot >= 0 && slot < GPU_FB_MAX_COLOR_ATTACHMENT) {
      pending_color_clear_[slot] = true;
      pending_color_value_[slot] = clear_value;
    }
  }
  else {
    pending_depth_clear_ = true;
    pending_depth_value_ = float(clear_value.x);
  }
  wgpu::RenderPassEncoder pass = begin_render_pass(*ctx);
  if (pass) {
    pass.End();
  }
}

void WGPUFrameBuffer::attachment_set_loadstore_op(GPUAttachmentType type, GPULoadStore ls)
{
  if (type >= 0 && type < GPU_FB_MAX_ATTACHMENT) {
    load_store_[type] = ls;
  }
}

void WGPUFrameBuffer::read(GPUFrameBufferBits /*planes*/,
                           eGPUDataFormat /*format*/,
                           const int area[4],
                           int channel_len,
                           int /*slot*/,
                           void *r_data)
{
  if (r_data && area[2] > 0 && area[3] > 0) {
    memset(r_data, 0, size_t(area[2]) * area[3] * channel_len);
  }
}

void WGPUFrameBuffer::blit_to(GPUFrameBufferBits planes,
                              int src_slot,
                              FrameBuffer *dst_,
                              int dst_slot,
                              int dst_offset_x,
                              int dst_offset_y)
{
  WGPUContext *ctx = WGPUContext::get();
  WGPUFrameBuffer *dst = static_cast<WGPUFrameBuffer *>(dst_);
  if (!ctx || !dst) {
    return;
  }
  if (!(planes & GPU_COLOR_BIT)) {
    return;
  }

  wgpu::TextureView src_view;
  int src_w = width_;
  int src_h = height_;
  if (is_backbuffer_) {
    src_view = backbuffer_color_view_;
  }
  else if (src_slot >= 0 && src_slot < GPU_FB_MAX_COLOR_ATTACHMENT &&
           attachments_[GPU_FB_COLOR_ATTACHMENT0 + src_slot].tex)
  {
    const GPUAttachment &att = attachments_[GPU_FB_COLOR_ATTACHMENT0 + src_slot];
    WGPUTexture *tex = static_cast<WGPUTexture *>(att.tex);
    src_view = tex->default_view_for_sampling();
    int3 sz = tex->mip_size_get(att.mip);
    src_w = sz.x;
    src_h = sz.y;
  }

  wgpu::TextureView dst_view;
  wgpu::TextureFormat dst_fmt = wgpu::TextureFormat::RGBA8Unorm;
  int dst_w = dst->width_;
  int dst_h = dst->height_;
  if (dst->is_backbuffer_) {
    dst->ensure_backbuffer_size(*ctx, uint32_t(dst->width_), uint32_t(dst->height_));
    dst_view = dst->backbuffer_color_view_;
    dst_fmt = wgpu::TextureFormat::RGBA8Unorm;
    dst_w = dst->width_;
    dst_h = dst->height_;
  }
  else if (dst_slot >= 0 && dst_slot < GPU_FB_MAX_COLOR_ATTACHMENT &&
           dst->attachments_[GPU_FB_COLOR_ATTACHMENT0 + dst_slot].tex)
  {
    const GPUAttachment &att = dst->attachments_[GPU_FB_COLOR_ATTACHMENT0 + dst_slot];
    WGPUTexture *tex = static_cast<WGPUTexture *>(att.tex);
    dst_view = tex->create_attachment_view(att.mip, att.layer);
    dst_fmt = tex->wgpu_format();
    int3 sz = tex->mip_size_get(att.mip);
    dst_w = sz.x;
    dst_h = sz.y;
  }

  if (!src_view || !dst_view || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
    return;
  }

  ctx->blit_texture(src_view,
                    dst_view,
                    dst_fmt,
                    dst_offset_x,
                    dst_offset_y,
                    std::min(src_w, dst_w - dst_offset_x),
                    std::min(src_h, dst_h - dst_offset_y),
                    dst_w,
                    dst_h,
                    false);
}

void WGPUFrameBuffer::subpass_transition_impl(
    const GPUAttachmentState depth_attachment_state,
    Span<GPUAttachmentState> color_attachment_states)
{
  WGPUContext *ctx = WGPUContext::get();
  if (ctx) {
    ctx->end_active_render_pass();
  }

  GPU_depth_mask(depth_attachment_state == GPU_ATTACHMENT_WRITE);

  has_subpass_override_ = true;
  subpass_color_states_.fill(GPU_ATTACHMENT_IGNORE);
  for (int i = 0; i < int(color_attachment_states.size()) && i < GPU_FB_MAX_COLOR_ATTACHMENT; i++)
  {
    subpass_color_states_[i] = color_attachment_states[i];
    if (color_attachment_states[i] == GPU_ATTACHMENT_READ) {
      gpu::Texture *attach_tex = attachments_[GPU_FB_COLOR_ATTACHMENT0 + i].tex;
      if (attach_tex) {
        GPU_texture_bind_ex(attach_tex, GPUSamplerState::default_sampler(), i);
      }
    }
  }
}

void WGPUFrameBuffer::fill_pipeline_formats(uint32_t &r_color_count,
                                            std::array<wgpu::TextureFormat, 8> &r_color_formats,
                                            wgpu::TextureFormat &r_depth_format) const
{
  r_color_formats.fill(wgpu::TextureFormat::Undefined);
  r_depth_format = wgpu::TextureFormat::Undefined;

  if (is_backbuffer_) {
    r_color_count = 1;
    r_color_formats[0] = wgpu::TextureFormat::RGBA8Unorm;
    r_depth_format = backbuffer_depth_format_;
    return;
  }

  r_color_count = 0;
  for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT; i++) {
    const bool enabled = !has_subpass_override_ ||
                         subpass_color_states_[i] == GPU_ATTACHMENT_WRITE;
    if (enabled && attachments_[GPU_FB_COLOR_ATTACHMENT0 + i].tex) {
      r_color_count = uint32_t(i + 1);
    }
  }
  for (uint32_t i = 0; i < r_color_count; i++) {
    const bool enabled = !has_subpass_override_ ||
                         subpass_color_states_[i] == GPU_ATTACHMENT_WRITE;
    if (enabled && attachments_[GPU_FB_COLOR_ATTACHMENT0 + int(i)].tex) {
      auto *tex = static_cast<WGPUTexture *>(attachments_[GPU_FB_COLOR_ATTACHMENT0 + int(i)].tex);
      r_color_formats[i] = tex->wgpu_format();
    }
    else {
      r_color_formats[i] = wgpu::TextureFormat::Undefined;
    }
  }

  const GPUAttachment &d_att = depth_attachment();
  if (d_att.tex) {
    auto *dtex = static_cast<WGPUTexture *>(d_att.tex);
    r_depth_format = dtex->wgpu_format();
  }

  /* WebGPU forbids render passes/pipelines with zero color and zero depth attachments
   * (used by attachment-less rasterizers such as eevee_shadow_tag_update). */
  if (r_color_count == 0 && r_depth_format == wgpu::TextureFormat::Undefined) {
    r_color_count = 1;
    r_color_formats[0] = wgpu::TextureFormat::R8Unorm;
  }
}

wgpu::RenderPassEncoder WGPUFrameBuffer::begin_render_pass(WGPUContext &ctx)
{
  if (is_backbuffer_) {
    ctx.sync_backbuffer_size();
    if (!backbuffer_color_view_) {
      return nullptr;
    }
  }

  wgpu::RenderPassDescriptor desc = {};
  desc.label = name_;

  std::array<wgpu::RenderPassColorAttachment, GPU_FB_MAX_COLOR_ATTACHMENT> color_atts = {};
  uint32_t color_count = 0;

  if (is_backbuffer_) {
    color_count = 1;
    color_atts[0].view = backbuffer_color_view_;
    color_atts[0].loadOp = pending_color_clear_[0] ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
    color_atts[0].storeOp = wgpu::StoreOp::Store;
    color_atts[0].clearValue = {pending_color_value_[0].x,
                                pending_color_value_[0].y,
                                pending_color_value_[0].z,
                                pending_color_value_[0].w};
    pending_color_clear_[0] = false;
  }
  else {
    for (int i = 0; i < GPU_FB_MAX_COLOR_ATTACHMENT; i++) {
      const bool enabled = !has_subpass_override_ ||
                           subpass_color_states_[i] == GPU_ATTACHMENT_WRITE;
      if (enabled && attachments_[GPU_FB_COLOR_ATTACHMENT0 + i].tex) {
        color_count = uint32_t(i + 1);
      }
    }
    for (uint32_t i = 0; i < color_count; i++) {
      const bool enabled = !has_subpass_override_ ||
                           subpass_color_states_[i] == GPU_ATTACHMENT_WRITE;
      const GPUAttachment &att = attachments_[GPU_FB_COLOR_ATTACHMENT0 + int(i)];
      if (!enabled || !att.tex) {
        continue;
      }
      auto *tex = static_cast<WGPUTexture *>(att.tex);
      color_atts[i].view = tex->create_attachment_view(att.mip, att.layer);
      color_atts[i].loadOp = pending_color_clear_[i] ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
      color_atts[i].storeOp = wgpu::StoreOp::Store;
      color_atts[i].clearValue = {pending_color_value_[i].x,
                                  pending_color_value_[i].y,
                                  pending_color_value_[i].z,
                                  pending_color_value_[i].w};
      pending_color_clear_[i] = false;
    }
  }

  wgpu::RenderPassDepthStencilAttachment ds_att = {};
  bool has_ds = false;
  if (is_backbuffer_ && backbuffer_depth_view_) {
    has_ds = true;
    ds_att.view = backbuffer_depth_view_;
    ds_att.depthLoadOp = pending_depth_clear_ ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
    ds_att.depthStoreOp = wgpu::StoreOp::Store;
    ds_att.depthClearValue = pending_depth_value_;
    if (wgpu_format_has_stencil(backbuffer_depth_format_)) {
      ds_att.stencilLoadOp = pending_stencil_clear_ ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
      ds_att.stencilStoreOp = wgpu::StoreOp::Store;
      ds_att.stencilClearValue = pending_stencil_value_;
    }
    pending_depth_clear_ = false;
    pending_stencil_clear_ = false;
  }
  else if (!is_backbuffer_) {
    const GPUAttachment &d_att = depth_attachment();
    if (d_att.tex) {
      auto *dtex = static_cast<WGPUTexture *>(d_att.tex);
      has_ds = true;
      ds_att.view = dtex->create_attachment_view(d_att.mip, d_att.layer);
      ds_att.depthLoadOp = pending_depth_clear_ ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
      ds_att.depthStoreOp = wgpu::StoreOp::Store;
      ds_att.depthClearValue = pending_depth_value_;
      if (wgpu_format_has_stencil(dtex->wgpu_format())) {
        ds_att.stencilLoadOp = pending_stencil_clear_ ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
        ds_att.stencilStoreOp = wgpu::StoreOp::Store;
        ds_att.stencilClearValue = pending_stencil_value_;
      }
      pending_depth_clear_ = false;
      pending_stencil_clear_ = false;
    }
  }

  if (color_count == 0 && !has_ds) {
    const uint32_t dw = uint32_t(std::max(1, width_));
    const uint32_t dh = uint32_t(std::max(1, height_));
    if (!dummy_color_view_ || dummy_color_w_ != dw || dummy_color_h_ != dh) {
      if (dummy_color_) {
        dummy_color_.Destroy();
      }
      wgpu::TextureDescriptor tdesc = {};
      tdesc.label = "wgpu_fb_empty_dummy_color";
      tdesc.dimension = wgpu::TextureDimension::e2D;
      tdesc.size = {dw, dh, 1};
      tdesc.mipLevelCount = 1;
      tdesc.sampleCount = 1;
      tdesc.format = wgpu::TextureFormat::R8Unorm;
      tdesc.usage = wgpu::TextureUsage::RenderAttachment;
      dummy_color_ = ctx.device().CreateTexture(&tdesc);
      dummy_color_view_ = dummy_color_ ? dummy_color_.CreateView() : nullptr;
      dummy_color_w_ = dw;
      dummy_color_h_ = dh;
    }
    if (!dummy_color_view_) {
      return nullptr;
    }
    color_count = 1;
    color_atts[0].view = dummy_color_view_;
    color_atts[0].loadOp = wgpu::LoadOp::Clear;
    color_atts[0].storeOp = wgpu::StoreOp::Discard;
    color_atts[0].clearValue = {0.0, 0.0, 0.0, 0.0};
  }

  desc.colorAttachmentCount = color_count;
  desc.colorAttachments = color_count > 0 ? color_atts.data() : nullptr;
  desc.depthStencilAttachment = has_ds ? &ds_att : nullptr;

  wgpu::RenderPassEncoder pass = ctx.command_encoder().BeginRenderPass(&desc);
  if (pass) {
    apply_viewport_and_scissor(pass);
  }
  return pass;
}

void WGPUFrameBuffer::apply_viewport_and_scissor(wgpu::RenderPassEncoder &pass)
{
  const int fb_w = std::max(1, width_);
  const int fb_h = std::max(1, height_);

  float vx = float(viewport_[0][0]);
  float vy = float(viewport_[0][1]);
  float vw = float(viewport_[0][2] > 0 ? viewport_[0][2] : fb_w);
  float vh = float(viewport_[0][3] > 0 ? viewport_[0][3] : fb_h);

  /* Clamp viewport strictly within [0, fb_w] x [0, fb_h] (required by WebGPU validation). */
  if (vx < 0.0f) {
    vw += vx;
    vx = 0.0f;
  }
  if (vy < 0.0f) {
    vh += vy;
    vy = 0.0f;
  }
  if (vx >= float(fb_w)) {
    vx = 0.0f;
    vw = 1.0f;
  }
  if (vy >= float(fb_h)) {
    vy = 0.0f;
    vh = 1.0f;
  }
  vw = std::clamp(vw, 1.0f, float(fb_w) - vx);
  vh = std::clamp(vh, 1.0f, float(fb_h) - vy);
  pass.SetViewport(vx, vy, vw, vh, 0.0f, 1.0f);

  uint32_t sx = 0, sy = 0, sw = uint32_t(fb_w), sh = uint32_t(fb_h);
  if (scissor_test_) {
    int x0 = std::clamp(scissor_[0], 0, fb_w);
    int y0 = std::clamp(scissor_[1], 0, fb_h);
    int x1 = std::clamp(scissor_[0] + scissor_[2], x0, fb_w);
    int y1 = std::clamp(scissor_[1] + scissor_[3], y0, fb_h);
    sx = uint32_t(x0);
    sy = uint32_t(y0);
    sw = uint32_t(x1 - x0);
    sh = uint32_t(y1 - y0);
  }
  pass.SetScissorRect(sx, sy, sw, sh);
  dirty_state_ = false;
}

}  // namespace blender::gpu
