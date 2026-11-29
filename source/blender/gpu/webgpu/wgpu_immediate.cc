/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_immediate.hh"

#include "wgpu_context.hh"
#include "wgpu_framebuffer.hh"
#include "wgpu_shader.hh"
#include "wgpu_state.hh"
#include "wgpu_texture.hh"

#include "GPU_matrix.hh"
#include "GPU_shader_shared.hh"
#include "gpu_matrix_private.hh"

#include <vector>

namespace blender::gpu {

static wgpu::VertexFormat dummy_imm_format_for_attr_type(uint8_t attr_type_u8)
{
  using namespace blender::gpu::shader;
  const Type t = static_cast<Type>(attr_type_u8);
  switch (t) {
    case Type::int_t:
    case Type::int2_t:
    case Type::int3_t:
    case Type::int4_t:
    case Type::bool_t:
      return wgpu::VertexFormat::Sint32x4;
    case Type::uint_t:
    case Type::uint2_t:
    case Type::uint3_t:
    case Type::uint4_t:
      return wgpu::VertexFormat::Uint32x4;
    default:
      return wgpu::VertexFormat::Float32x4;
  }
}

uchar *WGPUImmediate::begin()
{
  const size_t needed = size_t(vertex_len) * size_t(vertex_format.stride);
  staging_.resize(std::max<size_t>(16, needed));
  return staging_.data();
}

void WGPUImmediate::end()
{
  if (vertex_idx == 0) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !shader || !ctx->active_fb) {
    return;
  }
  auto *wgpu_shader = static_cast<WGPUShader *>(shader);
  if (!wgpu_shader->is_valid() || wgpu_shader->is_compute()) {
    return;
  }

  const size_t data_bytes = size_t(vertex_idx) * size_t(vertex_format.stride);
  if (data_bytes == 0) {
    return;
  }

  WGPUBufferBinding vslice = ctx->alloc_temp_vertices(staging_.data(), data_bytes);
  if (!vslice.buffer) {
    return;
  }

  if (shader->is_polyline) {
    ctx->wgpu_state_manager().ssbo_bind(
        GPU_SSBO_POLYLINE_POS_BUF_SLOT, vslice.buffer, vslice.offset, vslice.size);
    this->polyline_draw_workaround(0);
    return;
  }

  GPU_matrix_bind(shader);
  Shader::set_srgb_uniform(ctx, shader);

  auto *fb = static_cast<WGPUFrameBuffer *>(ctx->active_fb);
  const WGPUShaderInterface &iface = wgpu_shader->wgpu_interface();

  WGPUPipelineKey key = {};
  key.state_data = ctx->state_manager->state.data;
  key.stencil_compare_mask = ctx->state_manager->mutable_state.stencil_compare_mask;
  key.stencil_write_mask = ctx->state_manager->mutable_state.stencil_write_mask;
  fb->fill_pipeline_formats(key.color_count, key.color_formats, key.depth_format);

  WGPUVertexBufferKey vb_key = {};
  vb_key.array_stride = vertex_format.stride;
  vb_key.step_mode = wgpu::VertexStepMode::Vertex;

  uint32_t matched_mask = 0;
  for (uint a_idx = 0; a_idx < vertex_format.attr_len; a_idx++) {
    const GPUVertAttr &attr = vertex_format.attrs[a_idx];
    for (uint n_idx = 0; n_idx < attr.name_len; n_idx++) {
      const char *aname = GPU_vertformat_attr_name_get(&vertex_format, &attr, n_idx);
      const ShaderInput *sin = iface.attr_get(aname);
      if (!sin || sin->location < 0 || sin->location >= GPU_VERT_ATTR_MAX_LEN) {
        continue;
      }
      if (matched_mask & (1u << sin->location)) {
        continue;
      }
      if (vb_key.attr_count < 16) {
        vb_key.attrs[vb_key.attr_count++] = {
            uint32_t(sin->location), attr.offset, to_wgpu_vertex_format(attr)};
        matched_mask |= (1u << sin->location);
      }
    }
  }

  uint32_t vb_count = 0;
  std::array<wgpu::Buffer, 2> vbs = {};
  std::array<uint64_t, 2> vb_offs = {};
  if (vb_key.attr_count > 0) {
    key.vbs[vb_count] = vb_key;
    vbs[vb_count] = vslice.buffer;
    vb_offs[vb_count] = vslice.offset;
    vb_count++;
  }

  const uint32_t missing_mask = iface.enabled_attr_mask_ & ~matched_mask;
  if (missing_mask != 0 && vb_count < 2) {
    WGPUVertexBufferKey dummy_key = {};
    dummy_key.array_stride = 0;
    dummy_key.step_mode = wgpu::VertexStepMode::Vertex;
    for (uint32_t loc = 0; loc < GPU_VERT_ATTR_MAX_LEN; loc++) {
      if ((missing_mask & (1u << loc)) && dummy_key.attr_count < 16) {
        dummy_key.attrs[dummy_key.attr_count++] = {
            loc, 0, dummy_imm_format_for_attr_type(iface.attr_types_[loc])};
      }
    }
    if (dummy_key.attr_count > 0) {
      key.vbs[vb_count] = dummy_key;
      vbs[vb_count] = ctx->dummy_buffer();
      vb_offs[vb_count] = 0;
      vb_count++;
    }
  }
  key.vb_count = vb_count;

  bool use_indexed = false;
  WGPUBufferBinding islice = {};
  uint32_t draw_count = vertex_idx;

  if (prim_type == GPU_PRIM_TRI_FAN) {
    if (vertex_idx < 3) {
      return;
    }
    key.topology = wgpu::PrimitiveTopology::TriangleList;
    key.strip_index_format = wgpu::IndexFormat::Undefined;
    std::vector<uint32_t> expanded;
    expanded.reserve(size_t(vertex_idx - 2) * 3);
    for (uint i = 1; i + 1 < vertex_idx; i++) {
      expanded.push_back(0);
      expanded.push_back(i);
      expanded.push_back(i + 1);
    }
    islice = ctx->alloc_temp_indices(expanded.data(), expanded.size() * sizeof(uint32_t));
    use_indexed = true;
    draw_count = uint32_t(expanded.size());
  }
  else if (prim_type == GPU_PRIM_LINE_LOOP) {
    if (vertex_idx < 2) {
      return;
    }
    key.topology = wgpu::PrimitiveTopology::LineStrip;
    key.strip_index_format = wgpu::IndexFormat::Uint32;
    std::vector<uint32_t> expanded;
    expanded.reserve(size_t(vertex_idx) + 1);
    for (uint i = 0; i < vertex_idx; i++) {
      expanded.push_back(i);
    }
    expanded.push_back(0);
    islice = ctx->alloc_temp_indices(expanded.data(), expanded.size() * sizeof(uint32_t));
    use_indexed = true;
    draw_count = uint32_t(expanded.size());
  }
  else {
    key.topology = to_wgpu_topology(prim_type);
    key.strip_index_format = wgpu::IndexFormat::Undefined;
  }

  wgpu::RenderPipeline pipeline = wgpu_shader->get_or_create_render_pipeline(*ctx, key);
  if (!pipeline) {
    return;
  }
  wgpu::BindGroup bg = wgpu_shader->create_bind_group(*ctx);
  if (!bg) {
    return;
  }
  wgpu::RenderPassEncoder pass = ctx->ensure_render_pass();
  if (!pass) {
    return;
  }
  pass.SetPipeline(pipeline);
  pass.SetStencilReference(uint32_t(ctx->state_manager->mutable_state.stencil_reference));
  pass.SetBindGroup(0, bg);
  for (uint32_t i = 0; i < vb_count; i++) {
    pass.SetVertexBuffer(i, vbs[i], vb_offs[i]);
  }
  if (use_indexed) {
    pass.SetIndexBuffer(islice.buffer, wgpu::IndexFormat::Uint32, islice.offset);
    pass.DrawIndexed(draw_count, 1, 0, 0, 0);
  }
  else {
    pass.Draw(draw_count, 1, 0, 0);
  }
}

}  // namespace blender::gpu
