/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <webgpu/webgpu_cpp.h>

#include "GPU_common_types.hh"
#include "GPU_primitive.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"
#include "GPU_vertex_format.hh"

#include "gpu_texture_private.hh"

namespace blender::gpu {

static constexpr uint32_t WGPU_MAX_UBO_SLOTS = 32;
static constexpr uint32_t WGPU_MAX_SSBO_SLOTS = 32;
static constexpr uint32_t WGPU_MAX_TEX_SLOTS = 64;

inline wgpu::TextureFormat to_wgpu_texture_format(TextureFormat format,
                                                  bool has_depth32_stencil8 = true)
{
  switch (format) {
    case TextureFormat::UINT_8_8_8_8:
      return wgpu::TextureFormat::RGBA8Uint;
    case TextureFormat::SINT_8_8_8_8:
      return wgpu::TextureFormat::RGBA8Sint;
    case TextureFormat::UNORM_8_8_8_8:
      return wgpu::TextureFormat::RGBA8Unorm;
    case TextureFormat::SNORM_8_8_8_8:
      return wgpu::TextureFormat::RGBA8Snorm;
    case TextureFormat::SRGBA_8_8_8_8:
      return wgpu::TextureFormat::RGBA8UnormSrgb;
    case TextureFormat::UINT_32_32_32_32:
      return wgpu::TextureFormat::RGBA32Uint;
    case TextureFormat::SINT_32_32_32_32:
      return wgpu::TextureFormat::RGBA32Sint;
    case TextureFormat::SFLOAT_32_32_32_32:
      return wgpu::TextureFormat::RGBA32Float;
    case TextureFormat::UINT_16_16_16_16:
      return wgpu::TextureFormat::RGBA16Uint;
    case TextureFormat::SINT_16_16_16_16:
      return wgpu::TextureFormat::RGBA16Sint;
    case TextureFormat::SFLOAT_16_16_16_16:
      return wgpu::TextureFormat::RGBA16Float;
    case TextureFormat::UNORM_16_16_16_16:
    case TextureFormat::SNORM_16_16_16_16:
      /* WebGPU core lacks RGBA16Unorm; promote to RGBA16Float for renderability & filtering. */
      return wgpu::TextureFormat::RGBA16Float;

    /* 3-channel formats -> promote to 4-channel (WebGPU has no 3-channel texture formats). */
    case TextureFormat::UNORM_8_8_8:
      return wgpu::TextureFormat::RGBA8Unorm;
    case TextureFormat::SNORM_8_8_8:
      return wgpu::TextureFormat::RGBA8Snorm;
    case TextureFormat::UINT_8_8_8:
      return wgpu::TextureFormat::RGBA8Uint;
    case TextureFormat::SINT_8_8_8:
      return wgpu::TextureFormat::RGBA8Sint;
    case TextureFormat::SRGBA_8_8_8:
      return wgpu::TextureFormat::RGBA8UnormSrgb;
    case TextureFormat::SFLOAT_16_16_16:
    case TextureFormat::UNORM_16_16_16:
    case TextureFormat::SNORM_16_16_16:
      return wgpu::TextureFormat::RGBA16Float;
    case TextureFormat::UINT_16_16_16:
      return wgpu::TextureFormat::RGBA16Uint;
    case TextureFormat::SINT_16_16_16:
      return wgpu::TextureFormat::RGBA16Sint;
    case TextureFormat::SFLOAT_32_32_32:
      return wgpu::TextureFormat::RGBA32Float;
    case TextureFormat::UINT_32_32_32:
      return wgpu::TextureFormat::RGBA32Uint;
    case TextureFormat::SINT_32_32_32:
      return wgpu::TextureFormat::RGBA32Sint;

    case TextureFormat::UINT_8_8:
      return wgpu::TextureFormat::RG8Uint;
    case TextureFormat::SINT_8_8:
      return wgpu::TextureFormat::RG8Sint;
    case TextureFormat::UNORM_8_8:
      return wgpu::TextureFormat::RG8Unorm;
    case TextureFormat::SNORM_8_8:
      return wgpu::TextureFormat::RG8Snorm;
    case TextureFormat::UINT_32_32:
      return wgpu::TextureFormat::RG32Uint;
    case TextureFormat::SINT_32_32:
      return wgpu::TextureFormat::RG32Sint;
    case TextureFormat::SFLOAT_32_32:
      return wgpu::TextureFormat::RG32Float;
    case TextureFormat::UINT_16_16:
      return wgpu::TextureFormat::RG16Uint;
    case TextureFormat::SINT_16_16:
      return wgpu::TextureFormat::RG16Sint;
    case TextureFormat::SFLOAT_16_16:
    case TextureFormat::UNORM_16_16:
    case TextureFormat::SNORM_16_16:
      return wgpu::TextureFormat::RG16Float;

    case TextureFormat::UINT_8:
      return wgpu::TextureFormat::R8Uint;
    case TextureFormat::SINT_8:
      return wgpu::TextureFormat::R8Sint;
    case TextureFormat::UNORM_8:
      return wgpu::TextureFormat::R8Unorm;
    case TextureFormat::SNORM_8:
      return wgpu::TextureFormat::R8Snorm;
    case TextureFormat::UINT_32:
      return wgpu::TextureFormat::R32Uint;
    case TextureFormat::SINT_32:
      return wgpu::TextureFormat::R32Sint;
    case TextureFormat::SFLOAT_32:
      return wgpu::TextureFormat::R32Float;
    case TextureFormat::UINT_16:
      return wgpu::TextureFormat::R16Uint;
    case TextureFormat::SINT_16:
      return wgpu::TextureFormat::R16Sint;
    case TextureFormat::SFLOAT_16:
    case TextureFormat::UNORM_16:
    case TextureFormat::SNORM_16:
      return wgpu::TextureFormat::R16Float;

    case TextureFormat::UFLOAT_11_11_10:
      return wgpu::TextureFormat::RG11B10Ufloat;
    case TextureFormat::UFLOAT_9_9_9_EXP_5:
      return wgpu::TextureFormat::RGB9E5Ufloat;
    case TextureFormat::UNORM_10_10_10_2:
      return wgpu::TextureFormat::RGB10A2Unorm;

    case TextureFormat::SFLOAT_32_DEPTH:
      return wgpu::TextureFormat::Depth32Float;
    case TextureFormat::UNORM_16_DEPTH:
      return wgpu::TextureFormat::Depth16Unorm;
    case TextureFormat::SFLOAT_32_DEPTH_UINT_8:
      return has_depth32_stencil8 ? wgpu::TextureFormat::Depth32FloatStencil8 :
                                    wgpu::TextureFormat::Depth24PlusStencil8;

    case TextureFormat::SRGB_DXT1:
      return wgpu::TextureFormat::BC1RGBAUnormSrgb;
    case TextureFormat::SRGB_DXT3:
      return wgpu::TextureFormat::BC2RGBAUnormSrgb;
    case TextureFormat::SRGB_DXT5:
      return wgpu::TextureFormat::BC3RGBAUnormSrgb;
    case TextureFormat::SNORM_DXT1:
      return wgpu::TextureFormat::BC1RGBAUnorm;
    case TextureFormat::SNORM_DXT3:
      return wgpu::TextureFormat::BC2RGBAUnorm;
    case TextureFormat::SNORM_DXT5:
      return wgpu::TextureFormat::BC3RGBAUnorm;

    default:
      return wgpu::TextureFormat::RGBA8Unorm;
  }
}

inline uint32_t wgpu_format_bytes_per_pixel(wgpu::TextureFormat fmt)
{
  switch (fmt) {
    case wgpu::TextureFormat::R8Unorm:
    case wgpu::TextureFormat::R8Snorm:
    case wgpu::TextureFormat::R8Uint:
    case wgpu::TextureFormat::R8Sint:
      return 1;
    case wgpu::TextureFormat::R16Uint:
    case wgpu::TextureFormat::R16Sint:
    case wgpu::TextureFormat::R16Float:
    case wgpu::TextureFormat::RG8Unorm:
    case wgpu::TextureFormat::RG8Snorm:
    case wgpu::TextureFormat::RG8Uint:
    case wgpu::TextureFormat::RG8Sint:
    case wgpu::TextureFormat::Depth16Unorm:
      return 2;
    case wgpu::TextureFormat::R32Uint:
    case wgpu::TextureFormat::R32Sint:
    case wgpu::TextureFormat::R32Float:
    case wgpu::TextureFormat::RG16Uint:
    case wgpu::TextureFormat::RG16Sint:
    case wgpu::TextureFormat::RG16Float:
    case wgpu::TextureFormat::RGBA8Unorm:
    case wgpu::TextureFormat::RGBA8UnormSrgb:
    case wgpu::TextureFormat::RGBA8Snorm:
    case wgpu::TextureFormat::RGBA8Uint:
    case wgpu::TextureFormat::RGBA8Sint:
    case wgpu::TextureFormat::BGRA8Unorm:
    case wgpu::TextureFormat::BGRA8UnormSrgb:
    case wgpu::TextureFormat::RGB10A2Unorm:
    case wgpu::TextureFormat::RG11B10Ufloat:
    case wgpu::TextureFormat::RGB9E5Ufloat:
    case wgpu::TextureFormat::Depth32Float:
    case wgpu::TextureFormat::Depth24PlusStencil8:
      return 4;
    case wgpu::TextureFormat::RG32Uint:
    case wgpu::TextureFormat::RG32Sint:
    case wgpu::TextureFormat::RG32Float:
    case wgpu::TextureFormat::RGBA16Uint:
    case wgpu::TextureFormat::RGBA16Sint:
    case wgpu::TextureFormat::RGBA16Float:
    case wgpu::TextureFormat::Depth32FloatStencil8:
      return 8;
    case wgpu::TextureFormat::RGBA32Uint:
    case wgpu::TextureFormat::RGBA32Sint:
    case wgpu::TextureFormat::RGBA32Float:
      return 16;
    default:
      return 4;
  }
}

inline bool wgpu_format_is_depth(wgpu::TextureFormat fmt)
{
  return fmt == wgpu::TextureFormat::Depth16Unorm ||
         fmt == wgpu::TextureFormat::Depth24Plus ||
         fmt == wgpu::TextureFormat::Depth24PlusStencil8 ||
         fmt == wgpu::TextureFormat::Depth32Float ||
         fmt == wgpu::TextureFormat::Depth32FloatStencil8;
}

inline bool wgpu_format_has_stencil(wgpu::TextureFormat fmt)
{
  return fmt == wgpu::TextureFormat::Depth24PlusStencil8 ||
         fmt == wgpu::TextureFormat::Depth32FloatStencil8 ||
         fmt == wgpu::TextureFormat::Stencil8;
}

inline wgpu::VertexFormat to_wgpu_vertex_format(const GPUVertAttr &attr)
{
  const VertAttrType type = attr.type.format;
  switch (type) {
    case VertAttrType::SFLOAT_32:
      return wgpu::VertexFormat::Float32;
    case VertAttrType::SFLOAT_32_32:
      return wgpu::VertexFormat::Float32x2;
    case VertAttrType::SFLOAT_32_32_32:
      return wgpu::VertexFormat::Float32x3;
    case VertAttrType::SFLOAT_32_32_32_32:
      return wgpu::VertexFormat::Float32x4;

    case VertAttrType::SFLOAT_16_16:
      return wgpu::VertexFormat::Float16x2;
    case VertAttrType::SFLOAT_16_16_16_16:
      return wgpu::VertexFormat::Float16x4;

    case VertAttrType::SINT_32:
      return wgpu::VertexFormat::Sint32;
    case VertAttrType::SINT_32_32:
      return wgpu::VertexFormat::Sint32x2;
    case VertAttrType::SINT_32_32_32:
      return wgpu::VertexFormat::Sint32x3;
    case VertAttrType::SINT_32_32_32_32:
      return wgpu::VertexFormat::Sint32x4;

    case VertAttrType::UINT_32:
      return wgpu::VertexFormat::Uint32;
    case VertAttrType::UINT_32_32:
      return wgpu::VertexFormat::Uint32x2;
    case VertAttrType::UINT_32_32_32:
      return wgpu::VertexFormat::Uint32x3;
    case VertAttrType::UINT_32_32_32_32:
      return wgpu::VertexFormat::Uint32x4;

    case VertAttrType::SINT_16_16:
      return wgpu::VertexFormat::Sint16x2;
    case VertAttrType::SINT_16_16_16_16:
      return wgpu::VertexFormat::Sint16x4;
    case VertAttrType::UINT_16_16:
      return wgpu::VertexFormat::Uint16x2;
    case VertAttrType::UINT_16_16_16_16:
      return wgpu::VertexFormat::Uint16x4;
    case VertAttrType::SNORM_16_16:
      return wgpu::VertexFormat::Snorm16x2;
    case VertAttrType::SNORM_16_16_16_16:
      return wgpu::VertexFormat::Snorm16x4;
    case VertAttrType::UNORM_16_16:
      return wgpu::VertexFormat::Unorm16x2;
    case VertAttrType::UNORM_16_16_16_16:
      return wgpu::VertexFormat::Unorm16x4;

    case VertAttrType::SINT_8_8_8_8:
      return wgpu::VertexFormat::Sint8x4;
    case VertAttrType::UINT_8_8_8_8:
      return wgpu::VertexFormat::Uint8x4;
    case VertAttrType::SNORM_8_8_8_8:
      return wgpu::VertexFormat::Snorm8x4;
    case VertAttrType::UNORM_8_8_8_8:
      return wgpu::VertexFormat::Unorm8x4;

    case VertAttrType::UNORM_10_10_10_2:
    case VertAttrType::SNORM_10_10_10_2:
      return wgpu::VertexFormat::Unorm10_10_10_2;

    default:
      return wgpu::VertexFormat::Float32x4;
  }
}

inline wgpu::PrimitiveTopology to_wgpu_topology(GPUPrimType prim)
{
  switch (prim) {
    case GPU_PRIM_POINTS:
      return wgpu::PrimitiveTopology::PointList;
    case GPU_PRIM_LINES:
    case GPU_PRIM_LINES_ADJ:
      return wgpu::PrimitiveTopology::LineList;
    case GPU_PRIM_LINE_STRIP:
    case GPU_PRIM_LINE_LOOP:
    case GPU_PRIM_LINE_STRIP_ADJ:
      return wgpu::PrimitiveTopology::LineStrip;
    case GPU_PRIM_TRIS:
    case GPU_PRIM_TRI_FAN:
    case GPU_PRIM_TRIS_ADJ:
      return wgpu::PrimitiveTopology::TriangleList;
    case GPU_PRIM_TRI_STRIP:
      return wgpu::PrimitiveTopology::TriangleStrip;
    default:
      return wgpu::PrimitiveTopology::TriangleList;
  }
}

inline wgpu::CompareFunction to_wgpu_depth_compare(GPUDepthTest test)
{
  switch (test) {
    case GPU_DEPTH_NONE:
    case GPU_DEPTH_ALWAYS:
      return wgpu::CompareFunction::Always;
    case GPU_DEPTH_LESS:
      return wgpu::CompareFunction::Less;
    case GPU_DEPTH_LESS_EQUAL:
      return wgpu::CompareFunction::LessEqual;
    case GPU_DEPTH_EQUAL:
      return wgpu::CompareFunction::Equal;
    case GPU_DEPTH_GREATER:
      return wgpu::CompareFunction::Greater;
    case GPU_DEPTH_GREATER_EQUAL:
      return wgpu::CompareFunction::GreaterEqual;
    default:
      return wgpu::CompareFunction::Always;
  }
}

inline wgpu::CompareFunction to_wgpu_stencil_compare(GPUStencilTest test)
{
  switch (test) {
    case GPU_STENCIL_EQUAL:
      return wgpu::CompareFunction::Equal;
    case GPU_STENCIL_NEQUAL:
      return wgpu::CompareFunction::NotEqual;
    case GPU_STENCIL_ALWAYS:
    case GPU_STENCIL_NONE:
    default:
      return wgpu::CompareFunction::Always;
  }
}

inline void fill_wgpu_stencil_faces(GPUStencilTest test,
                                    GPUStencilOp op,
                                    wgpu::StencilFaceState &front,
                                    wgpu::StencilFaceState &back)
{
  const wgpu::CompareFunction cmp = to_wgpu_stencil_compare(test);
  front.compare = cmp;
  front.failOp = wgpu::StencilOperation::Keep;
  front.depthFailOp = wgpu::StencilOperation::Keep;
  front.passOp = wgpu::StencilOperation::Keep;

  switch (op) {
    case GPU_STENCIL_OP_REPLACE:
      front.passOp = wgpu::StencilOperation::Replace;
      back = front;
      break;
    case GPU_STENCIL_OP_COUNT_DEPTH_PASS:
      front.passOp = wgpu::StencilOperation::DecrementWrap;
      back = front;
      back.passOp = wgpu::StencilOperation::IncrementWrap;
      break;
    case GPU_STENCIL_OP_COUNT_DEPTH_FAIL:
      front.depthFailOp = wgpu::StencilOperation::IncrementWrap;
      back = front;
      back.depthFailOp = wgpu::StencilOperation::DecrementWrap;
      break;
    case GPU_STENCIL_OP_NONE:
    default:
      back = front;
      break;
  }
}

inline wgpu::CullMode to_wgpu_cull_mode(GPUFaceCullTest cull)
{
  switch (cull) {
    case GPU_CULL_FRONT:
      return wgpu::CullMode::Front;
    case GPU_CULL_BACK:
      return wgpu::CullMode::Back;
    case GPU_CULL_NONE:
    default:
      return wgpu::CullMode::None;
  }
}

inline wgpu::AddressMode to_wgpu_address_mode(GPUSamplerExtendMode mode)
{
  switch (mode) {
    case GPU_SAMPLER_EXTEND_MODE_REPEAT:
      return wgpu::AddressMode::Repeat;
    case GPU_SAMPLER_EXTEND_MODE_MIRRORED_REPEAT:
      return wgpu::AddressMode::MirrorRepeat;
    case GPU_SAMPLER_EXTEND_MODE_EXTEND:
    case GPU_SAMPLER_EXTEND_MODE_CLAMP_TO_BORDER:
    default:
      return wgpu::AddressMode::ClampToEdge;
  }
}

inline bool to_wgpu_blend_state(GPUBlend blend, wgpu::BlendState &out)
{
  out = {};
  switch (blend) {
    case GPU_BLEND_NONE:
      return false;
    case GPU_BLEND_ALPHA:
      out.color = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::SrcAlpha,
                   wgpu::BlendFactor::OneMinusSrcAlpha};
      out.alpha = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::One,
                   wgpu::BlendFactor::OneMinusSrcAlpha};
      return true;
    case GPU_BLEND_ALPHA_PREMULT:
      out.color = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::One,
                   wgpu::BlendFactor::OneMinusSrcAlpha};
      out.alpha = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::One,
                   wgpu::BlendFactor::OneMinusSrcAlpha};
      return true;
    case GPU_BLEND_ADDITIVE:
      out.color = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::SrcAlpha,
                   wgpu::BlendFactor::One};
      out.alpha = {wgpu::BlendOperation::Add, wgpu::BlendFactor::Zero, wgpu::BlendFactor::One};
      return true;
    case GPU_BLEND_ADDITIVE_PREMULT:
      out.color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::One};
      out.alpha = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::One};
      return true;
    case GPU_BLEND_MULTIPLY:
      out.color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::Dst, wgpu::BlendFactor::Zero};
      out.alpha = {wgpu::BlendOperation::Add, wgpu::BlendFactor::DstAlpha, wgpu::BlendFactor::Zero};
      return true;
    case GPU_BLEND_SUBTRACT:
      out.color = {wgpu::BlendOperation::ReverseSubtract,
                   wgpu::BlendFactor::One,
                   wgpu::BlendFactor::One};
      out.alpha = {wgpu::BlendOperation::ReverseSubtract,
                   wgpu::BlendFactor::One,
                   wgpu::BlendFactor::One};
      return true;
    case GPU_BLEND_INVERT:
      out.color = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::OneMinusDst,
                   wgpu::BlendFactor::Zero};
      out.alpha = {wgpu::BlendOperation::Add, wgpu::BlendFactor::Zero, wgpu::BlendFactor::One};
      return true;
    case GPU_BLEND_OIT:
      out.color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::One};
      out.alpha = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::Zero,
                   wgpu::BlendFactor::OneMinusSrcAlpha};
      return true;
    case GPU_BLEND_BACKGROUND:
      out.color = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::OneMinusDstAlpha,
                   wgpu::BlendFactor::SrcAlpha};
      out.alpha = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::Zero,
                   wgpu::BlendFactor::SrcAlpha};
      return true;
    case GPU_BLEND_ALPHA_UNDER_PREMUL:
      out.color = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::OneMinusDstAlpha,
                   wgpu::BlendFactor::One};
      out.alpha = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::OneMinusDstAlpha,
                   wgpu::BlendFactor::One};
      return true;
    case GPU_BLEND_CUSTOM:
      out.color = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::One,
                   wgpu::BlendFactor::SrcAlpha};
      out.alpha = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::One,
                   wgpu::BlendFactor::SrcAlpha};
      return true;
    case GPU_BLEND_OVERLAY_MASK_FROM_ALPHA:
      out.color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::Zero, wgpu::BlendFactor::One};
      out.alpha = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::Zero,
                   wgpu::BlendFactor::OneMinusSrcAlpha};
      return true;
    case GPU_BLEND_TRANSPARENCY:
      out.color = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::One,
                   wgpu::BlendFactor::SrcAlpha};
      out.alpha = {wgpu::BlendOperation::Add,
                   wgpu::BlendFactor::Zero,
                   wgpu::BlendFactor::SrcAlpha};
      return true;
    default:
      return false;
  }
}

inline uint64_t align_up(uint64_t value, uint64_t alignment)
{
  return (value + alignment - 1) & ~(alignment - 1);
}

}  // namespace blender::gpu
