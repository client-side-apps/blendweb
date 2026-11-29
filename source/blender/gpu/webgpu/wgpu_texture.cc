/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_texture.hh"

#include "wgpu_context.hh"
#include "wgpu_stubs.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace blender::gpu {

WGPUTexture::WGPUTexture(const char *name) : Texture(name) {}

WGPUTexture::~WGPUTexture()
{
  if (WGPUContext *ctx = WGPUContext::get()) {
    ctx->wgpu_state_manager().texture_unbind(this);
    ctx->wgpu_state_manager().image_unbind(this);
  }
  /* Do not call texture_.Destroy() synchronously: pending command buffers in the current frame
   * may still reference this texture; dropping the wgpu::Texture handle lets Dawn release it
   * safely once the GPU completes any submitted work. */
}

static uint16_t float_to_half(float f)
{
  uint32_t x;
  memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    return uint16_t(sign);
  }
  if (exp >= 31) {
    return uint16_t(sign | 0x7C00u);
  }
  return uint16_t(sign | (uint32_t(exp) << 10) | (mant >> 13));
}

static uint8_t float_to_unorm8(float v)
{
  if (v <= 0.0f) {
    return 0;
  }
  if (v >= 1.0f) {
    return 255;
  }
  return uint8_t(v * 255.0f + 0.5f);
}

static uint32_t texture_channel_count(TextureFormat fmt)
{
  switch (fmt) {
    case TextureFormat::UINT_8:
    case TextureFormat::SINT_8:
    case TextureFormat::UNORM_8:
    case TextureFormat::SNORM_8:
    case TextureFormat::UINT_16:
    case TextureFormat::SINT_16:
    case TextureFormat::SFLOAT_16:
    case TextureFormat::UNORM_16:
    case TextureFormat::SNORM_16:
    case TextureFormat::UINT_32:
    case TextureFormat::SINT_32:
    case TextureFormat::SFLOAT_32:
    case TextureFormat::SFLOAT_32_DEPTH:
    case TextureFormat::UNORM_16_DEPTH:
    case TextureFormat::SFLOAT_32_DEPTH_UINT_8:
      return 1;
    case TextureFormat::UINT_8_8:
    case TextureFormat::SINT_8_8:
    case TextureFormat::UNORM_8_8:
    case TextureFormat::SNORM_8_8:
    case TextureFormat::UINT_16_16:
    case TextureFormat::SINT_16_16:
    case TextureFormat::SFLOAT_16_16:
    case TextureFormat::UNORM_16_16:
    case TextureFormat::SNORM_16_16:
    case TextureFormat::UINT_32_32:
    case TextureFormat::SINT_32_32:
    case TextureFormat::SFLOAT_32_32:
      return 2;
    case TextureFormat::UNORM_8_8_8:
    case TextureFormat::SNORM_8_8_8:
    case TextureFormat::UINT_8_8_8:
    case TextureFormat::SINT_8_8_8:
    case TextureFormat::SRGBA_8_8_8:
    case TextureFormat::SFLOAT_16_16_16:
    case TextureFormat::UNORM_16_16_16:
    case TextureFormat::SNORM_16_16_16:
    case TextureFormat::UINT_16_16_16:
    case TextureFormat::SINT_16_16_16:
    case TextureFormat::SFLOAT_32_32_32:
    case TextureFormat::UINT_32_32_32:
    case TextureFormat::SINT_32_32_32:
      return 3;
    default:
      return 4;
  }
}

static uint32_t wgpu_channel_count(wgpu::TextureFormat fmt)
{
  switch (fmt) {
    case wgpu::TextureFormat::R8Unorm:
    case wgpu::TextureFormat::R8Snorm:
    case wgpu::TextureFormat::R8Uint:
    case wgpu::TextureFormat::R8Sint:
    case wgpu::TextureFormat::R16Uint:
    case wgpu::TextureFormat::R16Sint:
    case wgpu::TextureFormat::R16Float:
    case wgpu::TextureFormat::R32Uint:
    case wgpu::TextureFormat::R32Sint:
    case wgpu::TextureFormat::R32Float:
    case wgpu::TextureFormat::Depth16Unorm:
    case wgpu::TextureFormat::Depth32Float:
      return 1;
    case wgpu::TextureFormat::RG8Unorm:
    case wgpu::TextureFormat::RG8Snorm:
    case wgpu::TextureFormat::RG8Uint:
    case wgpu::TextureFormat::RG8Sint:
    case wgpu::TextureFormat::RG16Uint:
    case wgpu::TextureFormat::RG16Sint:
    case wgpu::TextureFormat::RG16Float:
    case wgpu::TextureFormat::RG32Uint:
    case wgpu::TextureFormat::RG32Sint:
    case wgpu::TextureFormat::RG32Float:
      return 2;
    default:
      return 4;
  }
}

bool WGPUTexture::init_internal()
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return false;
  }

  if (gpu_image_usage_flags_ & GPU_TEXTURE_USAGE_SHADER_WRITE) {
    /* Promote texture formats that core WebGPU forbids for StorageBinding to storage-compatible,
     * renderable, filterable equivalents (matching to_wgpu_storage_texture_format in wgpu_shader.cc). */
    switch (format_) {
      case TextureFormat::SFLOAT_16:
      case TextureFormat::UNORM_16:
      case TextureFormat::SNORM_16:
        wgpu_format_ = wgpu::TextureFormat::R32Float;
        break;
      case TextureFormat::SFLOAT_16_16:
      case TextureFormat::UNORM_16_16:
      case TextureFormat::SNORM_16_16:
      case TextureFormat::UFLOAT_11_11_10:
      case TextureFormat::UFLOAT_9_9_9_EXP_5:
      case TextureFormat::UNORM_10_10_10_2:
        wgpu_format_ = wgpu::TextureFormat::RGBA16Float;
        break;
      case TextureFormat::UNORM_8:
      case TextureFormat::UNORM_8_8:
        wgpu_format_ = wgpu::TextureFormat::RGBA8Unorm;
        break;
      case TextureFormat::SNORM_8:
      case TextureFormat::SNORM_8_8:
        wgpu_format_ = wgpu::TextureFormat::RGBA8Snorm;
        break;
      case TextureFormat::UINT_8:
      case TextureFormat::UINT_16:
        wgpu_format_ = wgpu::TextureFormat::R32Uint;
        break;
      case TextureFormat::SINT_8:
      case TextureFormat::SINT_16:
        wgpu_format_ = wgpu::TextureFormat::R32Sint;
        break;
      case TextureFormat::UINT_8_8:
      case TextureFormat::UINT_16_16:
        wgpu_format_ = wgpu::TextureFormat::RG32Uint;
        break;
      case TextureFormat::SINT_8_8:
      case TextureFormat::SINT_16_16:
        wgpu_format_ = wgpu::TextureFormat::RG32Sint;
        break;
      default:
        wgpu_format_ = to_wgpu_texture_format(format_, ctx->has_depth32_stencil8());
        break;
    }
  }
  else {
    wgpu_format_ = to_wgpu_texture_format(format_, ctx->has_depth32_stencil8());
  }

  uint32_t width = uint32_t(std::max(1, w_));
  uint32_t height = uint32_t(std::max(1, h_));
  uint32_t depth_or_layers = uint32_t(std::max(1, d_));

  switch (type_) {
    case GPU_TEXTURE_1D:
      wgpu_dim_ = wgpu::TextureDimension::e1D;
      wgpu_view_dim_ = wgpu::TextureViewDimension::e1D;
      height = 1;
      depth_or_layers = 1;
      break;
    case GPU_TEXTURE_1D_ARRAY:
      /* WebGPU lacks 1D array textures; represent as 2D array with height=1. */
      wgpu_dim_ = wgpu::TextureDimension::e2D;
      wgpu_view_dim_ = wgpu::TextureViewDimension::e2DArray;
      depth_or_layers = uint32_t(std::max(1, h_));
      height = 1;
      break;
    case GPU_TEXTURE_2D:
      wgpu_dim_ = wgpu::TextureDimension::e2D;
      wgpu_view_dim_ = wgpu::TextureViewDimension::e2D;
      depth_or_layers = 1;
      break;
    case GPU_TEXTURE_2D_ARRAY:
      wgpu_dim_ = wgpu::TextureDimension::e2D;
      wgpu_view_dim_ = wgpu::TextureViewDimension::e2DArray;
      break;
    case GPU_TEXTURE_3D:
      wgpu_dim_ = wgpu::TextureDimension::e3D;
      wgpu_view_dim_ = wgpu::TextureViewDimension::e3D;
      break;
    case GPU_TEXTURE_CUBE:
      wgpu_dim_ = wgpu::TextureDimension::e2D;
      wgpu_view_dim_ = wgpu::TextureViewDimension::Cube;
      depth_or_layers = 6;
      break;
    case GPU_TEXTURE_CUBE_ARRAY:
      wgpu_dim_ = wgpu::TextureDimension::e2D;
      wgpu_view_dim_ = wgpu::TextureViewDimension::CubeArray;
      depth_or_layers = uint32_t(std::max(6, d_));
      break;
    default:
      wgpu_dim_ = wgpu::TextureDimension::e2D;
      wgpu_view_dim_ = wgpu::TextureViewDimension::e2D;
      depth_or_layers = 1;
      break;
  }

  /* Compute valid mip count for WebGPU. */
  uint32_t max_dim = width;
  if (wgpu_dim_ != wgpu::TextureDimension::e1D) {
    max_dim = std::max(max_dim, height);
  }
  if (wgpu_dim_ == wgpu::TextureDimension::e3D) {
    max_dim = std::max(max_dim, depth_or_layers);
  }
  uint32_t max_mips = 1;
  while ((max_dim >> max_mips) > 0) {
    max_mips++;
  }
  uint32_t mip_count = (mipmaps_ > 0) ? std::min(uint32_t(mipmaps_), max_mips) : 1u;
  if (wgpu_dim_ == wgpu::TextureDimension::e1D) {
    mip_count = 1;
  }

  wgpu::TextureUsage usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::CopySrc |
                             wgpu::TextureUsage::TextureBinding;
  const bool is_compressed = (format_flag_ & GPU_FORMAT_COMPRESSED) != 0;
  const bool is_snorm = (wgpu_format_ == wgpu::TextureFormat::R8Snorm ||
                         wgpu_format_ == wgpu::TextureFormat::RG8Snorm ||
                         wgpu_format_ == wgpu::TextureFormat::RGBA8Snorm);
  const bool is_rgb9e5 = (wgpu_format_ == wgpu::TextureFormat::RGB9E5Ufloat);
  if (!is_compressed && !is_snorm && !is_rgb9e5 && wgpu_dim_ == wgpu::TextureDimension::e2D) {
    usage |= wgpu::TextureUsage::RenderAttachment;
  }
  has_storage_binding_ = false;
  if ((gpu_image_usage_flags_ & GPU_TEXTURE_USAGE_SHADER_WRITE) && !is_compressed &&
      !wgpu_format_is_depth(wgpu_format_) && wgpu_format_ != wgpu::TextureFormat::RGBA8UnormSrgb &&
      wgpu_format_ != wgpu::TextureFormat::RGB10A2Unorm &&
      wgpu_format_ != wgpu::TextureFormat::RG11B10Ufloat && !is_rgb9e5 &&
      wgpu_format_ != wgpu::TextureFormat::R8Unorm &&
      wgpu_format_ != wgpu::TextureFormat::R8Snorm &&
      wgpu_format_ != wgpu::TextureFormat::R8Uint &&
      wgpu_format_ != wgpu::TextureFormat::R8Sint &&
      wgpu_format_ != wgpu::TextureFormat::RG8Unorm &&
      wgpu_format_ != wgpu::TextureFormat::RG8Snorm &&
      wgpu_format_ != wgpu::TextureFormat::RG8Uint &&
      wgpu_format_ != wgpu::TextureFormat::RG8Sint &&
      wgpu_format_ != wgpu::TextureFormat::R16Float &&
      wgpu_format_ != wgpu::TextureFormat::R16Uint &&
      wgpu_format_ != wgpu::TextureFormat::R16Sint &&
      wgpu_format_ != wgpu::TextureFormat::RG16Float &&
      wgpu_format_ != wgpu::TextureFormat::RG16Uint &&
      wgpu_format_ != wgpu::TextureFormat::RG16Sint)
  {
    usage |= wgpu::TextureUsage::StorageBinding;
    has_storage_binding_ = true;
  }

  wgpu::TextureDescriptor desc = {};
  desc.label = name_.c_str();
  desc.dimension = wgpu_dim_;
  desc.size = {width, height, depth_or_layers};
  desc.mipLevelCount = mip_count;
  desc.sampleCount = 1;
  desc.format = wgpu_format_;
  desc.usage = usage;

  texture_ = ctx->device().CreateTexture(&desc);
  if (!texture_) {
    return false;
  }

  owns_texture_ = true;
  view_mip_start_ = 0;
  view_mip_len_ = int(mip_count);
  view_layer_len_ = int(depth_or_layers);

  wgpu::TextureViewDescriptor vdesc = {};
  vdesc.format = wgpu_format_;
  vdesc.dimension = wgpu_view_dim_;
  vdesc.baseMipLevel = 0;
  vdesc.mipLevelCount = mip_count;
  vdesc.baseArrayLayer = 0;
  vdesc.arrayLayerCount = (wgpu_dim_ == wgpu::TextureDimension::e3D) ? 1u : depth_or_layers;
  vdesc.aspect = wgpu::TextureAspect::All;
  default_view_ = texture_.CreateView(&vdesc);

  if (has_storage_binding_) {
    wgpu::TextureViewDescriptor stdesc = vdesc;
    stdesc.baseMipLevel = 0;
    stdesc.mipLevelCount = 1;
    storage_view_ = texture_.CreateView(&stdesc);
  }
  else {
    storage_view_ = nullptr;
  }

  if (wgpu_format_is_depth(wgpu_format_)) {
    wgpu::TextureViewDescriptor sdesc = vdesc;
    sdesc.format = wgpu::TextureFormat::Undefined;
    sdesc.aspect = wgpu::TextureAspect::DepthOnly;
    sample_view_ = texture_.CreateView(&sdesc);
  }
  else {
    sample_view_ = default_view_;
  }

  return bool(default_view_);
}

bool WGPUTexture::init_internal(VertBuf * /*vbo*/)
{
  /* Buffer textures are not natively in WebGPU; keep minimal 1D placeholder. */
  w_ = std::max(1, w_);
  h_ = 1;
  d_ = 1;
  type_ = GPU_TEXTURE_1D;
  return init_internal();
}

bool WGPUTexture::init_internal(gpu::Texture *src_, bool use_stencil)
{
  WGPUTexture *src = static_cast<WGPUTexture *>(src_);
  if (!src || !src->texture_) {
    return false;
  }
  texture_ = src->texture_;
  owns_texture_ = false;
  has_storage_binding_ = src->has_storage_binding_;
  wgpu_format_ = src->wgpu_format_;
  wgpu_dim_ = src->wgpu_dim_;

  switch (type_) {
    case GPU_TEXTURE_1D:
      wgpu_view_dim_ = wgpu::TextureViewDimension::e1D;
      break;
    case GPU_TEXTURE_1D_ARRAY:
    case GPU_TEXTURE_2D_ARRAY:
      wgpu_view_dim_ = wgpu::TextureViewDimension::e2DArray;
      break;
    case GPU_TEXTURE_3D:
      wgpu_view_dim_ = wgpu::TextureViewDimension::e3D;
      break;
    case GPU_TEXTURE_CUBE:
      wgpu_view_dim_ = wgpu::TextureViewDimension::Cube;
      break;
    case GPU_TEXTURE_CUBE_ARRAY:
      wgpu_view_dim_ = wgpu::TextureViewDimension::CubeArray;
      break;
    default:
      wgpu_view_dim_ = wgpu::TextureViewDimension::e2D;
      break;
  }

  view_mip_start_ = mip_min_;
  view_mip_len_ = std::max(1, mip_max_ - mip_min_ + 1);
  view_layer_len_ = std::max(1, layer_count());

  wgpu::TextureViewDescriptor vdesc = {};
  vdesc.format = wgpu_format_;
  vdesc.dimension = wgpu_view_dim_;
  vdesc.baseMipLevel = uint32_t(view_mip_start_);
  vdesc.mipLevelCount = uint32_t(view_mip_len_);
  vdesc.baseArrayLayer = uint32_t(view_layer_start_);
  vdesc.arrayLayerCount = (wgpu_dim_ == wgpu::TextureDimension::e3D) ? 1u :
                                                                       uint32_t(view_layer_len_);
  is_stencil_view_ = false;
  if (use_stencil && wgpu_format_has_stencil(wgpu_format_)) {
    vdesc.format = wgpu::TextureFormat::Undefined;
    vdesc.aspect = wgpu::TextureAspect::StencilOnly;
    is_stencil_view_ = true;
  }
  else if (wgpu_format_is_depth(wgpu_format_)) {
    vdesc.format = wgpu::TextureFormat::Undefined;
    vdesc.aspect = wgpu::TextureAspect::DepthOnly;
  }
  else {
    vdesc.aspect = wgpu::TextureAspect::All;
  }

  default_view_ = texture_.CreateView(&vdesc);
  sample_view_ = default_view_;
  if (has_storage_binding_) {
    wgpu::TextureViewDescriptor stdesc = vdesc;
    stdesc.mipLevelCount = 1;
    stdesc.aspect = wgpu::TextureAspect::All;
    stdesc.format = wgpu_format_;
    storage_view_ = texture_.CreateView(&stdesc);
  }
  else {
    storage_view_ = nullptr;
  }
  return bool(default_view_);
}

wgpu::TextureView WGPUTexture::create_attachment_view(int mip, int layer) const
{
  if (!texture_) {
    return nullptr;
  }
  wgpu::TextureViewDescriptor vdesc = {};
  vdesc.format = wgpu_format_;
  vdesc.dimension = wgpu::TextureViewDimension::e2D;
  vdesc.baseMipLevel = uint32_t(view_mip_start_ + std::max(0, mip));
  vdesc.mipLevelCount = 1;
  vdesc.baseArrayLayer = uint32_t(view_layer_start_ + std::max(0, layer));
  vdesc.arrayLayerCount = 1;
  vdesc.aspect = wgpu::TextureAspect::All;
  return texture_.CreateView(&vdesc);
}

void WGPUTexture::generate_mipmap()
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !texture_ || wgpu_dim_ != wgpu::TextureDimension::e2D || view_mip_len_ <= 1) {
    return;
  }
  if ((format_flag_ & GPU_FORMAT_COMPRESSED) != 0 || wgpu_format_is_depth(wgpu_format_)) {
    return;
  }
  /* Only float/unorm renderable formats can be downsampled with the linear blit shader. */
  switch (wgpu_format_) {
    case wgpu::TextureFormat::R8Unorm:
    case wgpu::TextureFormat::RG8Unorm:
    case wgpu::TextureFormat::RGBA8Unorm:
    case wgpu::TextureFormat::RGBA8UnormSrgb:
    case wgpu::TextureFormat::BGRA8Unorm:
    case wgpu::TextureFormat::RGB10A2Unorm:
    case wgpu::TextureFormat::RG11B10Ufloat:
    case wgpu::TextureFormat::R16Float:
    case wgpu::TextureFormat::RG16Float:
    case wgpu::TextureFormat::RGBA16Float:
      break;
    default:
      return;
  }

  const int layers = std::max(1, view_layer_len_);
  for (int mip = 1; mip < view_mip_len_; mip++) {
    int3 dst_sz = mip_size_get(mip);
    const int dst_w = std::max(1, dst_sz.x);
    const int dst_h = std::max(1, dst_sz.y);
    for (int layer = 0; layer < layers; layer++) {
      wgpu::TextureView src_view = create_attachment_view(mip - 1, layer);
      wgpu::TextureView dst_view = create_attachment_view(mip, layer);
      if (src_view && dst_view) {
        ctx->blit_texture(
            src_view, dst_view, wgpu_format_, 0, 0, dst_w, dst_h, dst_w, dst_h, false);
      }
    }
  }
}

void WGPUTexture::copy_to(Texture *tex_, IndexRange mip_levels)
{
  WGPUTexture *dst = static_cast<WGPUTexture *>(tex_);
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !texture_ || !dst || !dst->texture_) {
    return;
  }
  if (wgpu_format_ != dst->wgpu_format_) {
    return;
  }
  ctx->end_active_render_pass();
  wgpu::CommandEncoder encoder = ctx->command_encoder();

  for (int64_t mip : mip_levels) {
    int3 sz = mip_size_get(int(mip));
    wgpu::TexelCopyTextureInfo src_info = {};
    src_info.texture = texture_;
    src_info.mipLevel = uint32_t(mip);

    wgpu::TexelCopyTextureInfo dst_info = {};
    dst_info.texture = dst->texture_;
    dst_info.mipLevel = uint32_t(mip);

    wgpu::Extent3D extent = {uint32_t(std::max(1, sz.x)),
                             uint32_t(std::max(1, sz.y)),
                             uint32_t(std::max(1, sz.z))};
    encoder.CopyTextureToTexture(&src_info, &dst_info, &extent);
  }
}

void WGPUTexture::clear(const double4 data)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !texture_ || wgpu_dim_ != wgpu::TextureDimension::e2D) {
    return;
  }
  if ((format_flag_ & GPU_FORMAT_COMPRESSED) != 0) {
    return;
  }

  ctx->end_active_render_pass();
  wgpu::CommandEncoder encoder = ctx->command_encoder();

  const int layers = std::max(1, layer_count());
  for (int layer = 0; layer < layers; layer++) {
    wgpu::TextureView view = create_attachment_view(0, layer);
    if (!view) {
      continue;
    }
    wgpu::RenderPassDescriptor rp = {};
    wgpu::RenderPassColorAttachment color = {};
    wgpu::RenderPassDepthStencilAttachment ds = {};

    if (wgpu_format_is_depth(wgpu_format_)) {
      ds.view = view;
      ds.depthLoadOp = wgpu::LoadOp::Clear;
      ds.depthStoreOp = wgpu::StoreOp::Store;
      ds.depthClearValue = float(data.x);
      if (wgpu_format_has_stencil(wgpu_format_)) {
        ds.stencilLoadOp = wgpu::LoadOp::Clear;
        ds.stencilStoreOp = wgpu::StoreOp::Store;
        ds.stencilClearValue = 0;
      }
      rp.depthStencilAttachment = &ds;
    }
    else {
      color.view = view;
      color.loadOp = wgpu::LoadOp::Clear;
      color.storeOp = wgpu::StoreOp::Store;
      color.clearValue = {data.x, data.y, data.z, data.w};
      rp.colorAttachmentCount = 1;
      rp.colorAttachments = &color;
    }

    wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rp);
    pass.End();
  }
}

void WGPUTexture::swizzle_set(const char /*swizzle_mask*/[4]) {}

void WGPUTexture::read(int /*mip*/, eGPUDataFormat /*format*/, void *dst)
{
  /* Synchronous GPU->CPU readback is not available in WebGPU main thread; zero output safely. */
  if (dst) {
    memset(dst, 0, read_size_get(0, GPU_DATA_UBYTE));
  }
}

void WGPUTexture::update_sub(int mip,
                             int offset[3],
                             int extent[3],
                             eGPUDataFormat data_format,
                             const void *data,
                             uint unpack_row_length)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !texture_ || !data || wgpu_format_is_depth(wgpu_format_)) {
    return;
  }

  uint32_t ox = uint32_t(std::max(0, offset[0]));
  uint32_t oy = uint32_t(std::max(0, offset[1]));
  uint32_t oz = uint32_t(std::max(0, offset[2]));
  uint32_t w = uint32_t(std::max(1, extent[0]));
  uint32_t h = uint32_t(std::max(1, extent[1]));
  uint32_t d = uint32_t(std::max(1, extent[2]));

  if (type_ == GPU_TEXTURE_1D) {
    oy = 0;
    oz = 0;
    h = 1;
    d = 1;
  }
  else if (type_ == GPU_TEXTURE_1D_ARRAY) {
    oz = oy;
    d = h;
    oy = 0;
    h = 1;
  }
  else if (type_ == GPU_TEXTURE_2D) {
    oz = 0;
    d = 1;
  }

  const uint32_t src_ch = texture_channel_count(format_);
  const uint32_t dst_ch = wgpu_channel_count(wgpu_format_);
  const uint32_t dst_bpp = wgpu_format_bytes_per_pixel(wgpu_format_);
  const uint32_t row_pixels = (unpack_row_length > 0) ? unpack_row_length : w;

  /* Determine if we can upload directly without format conversion. */
  bool direct_copy = (src_ch == dst_ch) && (unpack_row_length == 0 || unpack_row_length == w);
  if (direct_copy) {
    switch (data_format) {
      case GPU_DATA_UBYTE:
        direct_copy = (dst_bpp == dst_ch * 1);
        break;
      case GPU_DATA_FLOAT:
        direct_copy = (dst_bpp == dst_ch * 4) &&
                      (wgpu_format_ == wgpu::TextureFormat::R32Float ||
                       wgpu_format_ == wgpu::TextureFormat::RG32Float ||
                       wgpu_format_ == wgpu::TextureFormat::RGBA32Float ||
                       wgpu_format_ == wgpu::TextureFormat::Depth32Float);
        break;
      case GPU_DATA_HALF_FLOAT:
        direct_copy = (dst_bpp == dst_ch * 2) &&
                      (wgpu_format_ == wgpu::TextureFormat::R16Float ||
                       wgpu_format_ == wgpu::TextureFormat::RG16Float ||
                       wgpu_format_ == wgpu::TextureFormat::RGBA16Float);
        break;
      case GPU_DATA_INT:
      case GPU_DATA_UINT:
        direct_copy = (dst_bpp == dst_ch * 4);
        break;
      case GPU_DATA_UINT_24_8_DEPRECATED:
      case GPU_DATA_10_11_11_REV:
      case GPU_DATA_2_10_10_10_REV:
        direct_copy = (dst_bpp == 4);
        break;
      default:
        direct_copy = false;
        break;
    }
  }

  std::vector<uint8_t> converted;
  const void *upload_ptr = data;
  uint32_t bytes_per_row = w * dst_bpp;

  if (!direct_copy) {
    const size_t total_pixels = size_t(w) * h * d;
    converted.resize(total_pixels * dst_bpp, 0);

    auto read_float_pixel = [&](size_t src_idx, float out[4]) {
      out[0] = out[1] = out[2] = 0.0f;
      out[3] = 1.0f;
      if (data_format == GPU_DATA_FLOAT) {
        const float *p = static_cast<const float *>(data) + src_idx * src_ch;
        for (uint32_t c = 0; c < src_ch; c++) {
          out[c] = p[c];
        }
      }
      else if (data_format == GPU_DATA_UBYTE) {
        const uint8_t *p = static_cast<const uint8_t *>(data) + src_idx * src_ch;
        for (uint32_t c = 0; c < src_ch; c++) {
          out[c] = float(p[c]) / 255.0f;
        }
      }
      else if (data_format == GPU_DATA_INT) {
        const int32_t *p = static_cast<const int32_t *>(data) + src_idx * src_ch;
        for (uint32_t c = 0; c < src_ch; c++) {
          out[c] = float(p[c]);
        }
      }
      else if (data_format == GPU_DATA_UINT) {
        const uint32_t *p = static_cast<const uint32_t *>(data) + src_idx * src_ch;
        for (uint32_t c = 0; c < src_ch; c++) {
          out[c] = float(p[c]);
        }
      }
    };

    for (uint32_t z = 0; z < d; z++) {
      for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
          const size_t src_idx = (size_t(z) * h + y) * row_pixels + x;
          const size_t dst_idx = (size_t(z) * h + y) * w + x;
          uint8_t *dst_px = converted.data() + dst_idx * dst_bpp;

          float rgba[4];
          read_float_pixel(src_idx, rgba);

          switch (wgpu_format_) {
            case wgpu::TextureFormat::R8Unorm:
              dst_px[0] = float_to_unorm8(rgba[0]);
              break;
            case wgpu::TextureFormat::RG8Unorm:
              dst_px[0] = float_to_unorm8(rgba[0]);
              dst_px[1] = float_to_unorm8(rgba[1]);
              break;
            case wgpu::TextureFormat::RGBA8Unorm:
            case wgpu::TextureFormat::RGBA8UnormSrgb:
              dst_px[0] = float_to_unorm8(rgba[0]);
              dst_px[1] = float_to_unorm8(rgba[1]);
              dst_px[2] = float_to_unorm8(rgba[2]);
              dst_px[3] = float_to_unorm8(rgba[3]);
              break;
            case wgpu::TextureFormat::R16Float: {
              uint16_t v = float_to_half(rgba[0]);
              memcpy(dst_px, &v, 2);
              break;
            }
            case wgpu::TextureFormat::RG16Float: {
              uint16_t v[2] = {float_to_half(rgba[0]), float_to_half(rgba[1])};
              memcpy(dst_px, v, 4);
              break;
            }
            case wgpu::TextureFormat::RGBA16Float: {
              uint16_t v[4] = {float_to_half(rgba[0]),
                               float_to_half(rgba[1]),
                               float_to_half(rgba[2]),
                               float_to_half(rgba[3])};
              memcpy(dst_px, v, 8);
              break;
            }
            case wgpu::TextureFormat::R32Float:
            case wgpu::TextureFormat::Depth32Float:
              memcpy(dst_px, rgba, 4);
              break;
            case wgpu::TextureFormat::RG32Float:
              memcpy(dst_px, rgba, 8);
              break;
            case wgpu::TextureFormat::RGBA32Float:
              memcpy(dst_px, rgba, 16);
              break;
            case wgpu::TextureFormat::R8Uint:
            case wgpu::TextureFormat::R8Sint:
              dst_px[0] = uint8_t(rgba[0]);
              break;
            case wgpu::TextureFormat::RGBA8Uint:
            case wgpu::TextureFormat::RGBA8Sint:
              for (uint32_t c = 0; c < 4; c++) {
                dst_px[c] = uint8_t(rgba[c]);
              }
              break;
            case wgpu::TextureFormat::R32Uint:
            case wgpu::TextureFormat::R32Sint: {
              int32_t v = int32_t(rgba[0]);
              memcpy(dst_px, &v, 4);
              break;
            }
            case wgpu::TextureFormat::RGBA32Uint:
            case wgpu::TextureFormat::RGBA32Sint: {
              int32_t v[4] = {
                  int32_t(rgba[0]), int32_t(rgba[1]), int32_t(rgba[2]), int32_t(rgba[3])};
              memcpy(dst_px, v, 16);
              break;
            }
            default:
              dst_px[0] = float_to_unorm8(rgba[0]);
              if (dst_bpp >= 4) {
                dst_px[1] = float_to_unorm8(rgba[1]);
                dst_px[2] = float_to_unorm8(rgba[2]);
                dst_px[3] = float_to_unorm8(rgba[3]);
              }
              break;
          }
        }
      }
    }
    upload_ptr = converted.data();
  }

  wgpu::TexelCopyTextureInfo dst_info = {};
  dst_info.texture = texture_;
  dst_info.mipLevel = uint32_t(mip);
  dst_info.origin = {ox, oy, oz};
  dst_info.aspect = wgpu_format_is_depth(wgpu_format_) ? wgpu::TextureAspect::DepthOnly :
                                                         wgpu::TextureAspect::All;

  wgpu::TexelCopyBufferLayout layout = {};
  layout.offset = 0;
  layout.bytesPerRow = bytes_per_row;
  layout.rowsPerImage = h;

  wgpu::Extent3D write_size = {w, h, d};
  const size_t total_bytes = size_t(bytes_per_row) * h * d;
  ctx->queue().WriteTexture(&dst_info, upload_ptr, total_bytes, &layout, &write_size);
}

void WGPUTexture::update_sub(int offset[3],
                             int extent[3],
                             eGPUDataFormat format,
                             GPUPixelBuffer *pixbuf)
{
  WGPUPixelBuffer *pb = static_cast<WGPUPixelBuffer *>(unwrap(pixbuf));
  if (!pb) {
    return;
  }
  update_sub(0, offset, extent, format, pb->raw_data(), 0);
}

}  // namespace blender::gpu
