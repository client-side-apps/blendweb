/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_batch.hh"

#include "wgpu_buffers.hh"
#include "wgpu_context.hh"
#include "wgpu_framebuffer.hh"
#include "wgpu_shader.hh"
#include "wgpu_state.hh"

#include "GPU_matrix.hh"
#include "gpu_matrix_private.hh"

#include <cstring>
#include <vector>

namespace blender::gpu {

static wgpu::VertexFormat dummy_vertex_format_for_attr_type(uint8_t attr_type_u8)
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

void WGPUBatch::draw(int v_first, int v_count, int i_first, int i_count)
{
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->shader || !ctx->active_fb) {
    return;
  }
  auto *wgpu_shader = static_cast<WGPUShader *>(ctx->shader);
  if (!wgpu_shader->is_valid() || wgpu_shader->is_compute()) {
    return;
  }

  if (v_count <= 0) {
    v_count = int(vertex_count_get());
  }
  if (i_count <= 0) {
    i_count = 1;
  }
  if (v_count <= 0) {
    return;
  }

  GPU_matrix_bind(ctx->shader);
  Shader::set_srgb_uniform(ctx, ctx->shader);

  auto *fb = static_cast<WGPUFrameBuffer *>(ctx->active_fb);
  const WGPUShaderInterface &iface = wgpu_shader->wgpu_interface();

  /* Build vertex buffer layouts matching shader attributes. */
  WGPUPipelineKey key = {};
  key.state_data = ctx->state_manager->state.data;
  key.stencil_compare_mask = ctx->state_manager->mutable_state.stencil_compare_mask;
  key.stencil_write_mask = ctx->state_manager->mutable_state.stencil_write_mask;
  fb->fill_pipeline_formats(key.color_count, key.color_formats, key.depth_format);

  std::array<wgpu::Buffer, 8> bound_vbs = {};
  std::array<uint64_t, 8> bound_vb_offsets = {};
  uint32_t vb_slot_count = 0;

  uint32_t matched_attr_mask = 0;

  for (int v_idx = 0; v_idx < GPU_BATCH_VBO_MAX_LEN && vb_slot_count < 7; v_idx++) {
    auto *vbo = static_cast<WGPUVertBuf *>(verts[v_idx]);
    if (!vbo) {
      continue;
    }
    wgpu::Buffer buf = vbo->wgpu_buffer();
    if (!buf) {
      continue;
    }
    const GPUVertFormat &fmt = vbo->format;
    WGPUVertexBufferKey vb_key = {};
    vb_key.array_stride = fmt.stride;
    vb_key.step_mode = wgpu::VertexStepMode::Vertex;

    for (uint a_idx = 0; a_idx < fmt.attr_len; a_idx++) {
      const GPUVertAttr &attr = fmt.attrs[a_idx];
      for (uint n_idx = 0; n_idx < attr.name_len; n_idx++) {
        const char *aname = GPU_vertformat_attr_name_get(&fmt, &attr, n_idx);
        const ShaderInput *sin = iface.attr_get(aname);
        if (!sin || sin->location < 0 || sin->location >= GPU_VERT_ATTR_MAX_LEN) {
          continue;
        }
        if (matched_attr_mask & (1u << sin->location)) {
          continue;
        }
        if (vb_key.attr_count < 16) {
          vb_key.attrs[vb_key.attr_count++] = {
              uint32_t(sin->location), attr.offset, to_wgpu_vertex_format(attr)};
          matched_attr_mask |= (1u << sin->location);
        }
      }
    }

    if (vb_key.attr_count > 0) {
      key.vbs[vb_slot_count] = vb_key;
      bound_vbs[vb_slot_count] = buf;
      bound_vb_offsets[vb_slot_count] = 0;
      vb_slot_count++;
    }
  }

  /* Supply dummy vertex buffer for any shader attribute not provided by VBOs. */
  const uint32_t missing_mask = iface.enabled_attr_mask_ & ~matched_attr_mask;
  if (missing_mask != 0 && vb_slot_count < 8) {
    WGPUVertexBufferKey dummy_key = {};
    dummy_key.array_stride = 0;
    dummy_key.step_mode = wgpu::VertexStepMode::Vertex;
    for (uint32_t loc = 0; loc < GPU_VERT_ATTR_MAX_LEN; loc++) {
      if ((missing_mask & (1u << loc)) && dummy_key.attr_count < 16) {
        dummy_key.attrs[dummy_key.attr_count++] = {
            loc, 0, dummy_vertex_format_for_attr_type(iface.attr_types_[loc])};
      }
    }
    if (dummy_key.attr_count > 0) {
      key.vbs[vb_slot_count] = dummy_key;
      bound_vbs[vb_slot_count] = ctx->dummy_buffer();
      bound_vb_offsets[vb_slot_count] = 0;
      vb_slot_count++;
    }
  }
  key.vb_count = vb_slot_count;

  /* Handle index buffer and unsupported topologies (TRI_FAN, LINE_LOOP). */
  auto *wgpu_elem = static_cast<WGPUIndexBuf *>(elem);
  bool use_indexed = (wgpu_elem != nullptr);
  wgpu::Buffer index_buf;
  uint64_t index_offset = 0;
  wgpu::IndexFormat index_fmt = wgpu::IndexFormat::Uint32;
  uint32_t draw_count = uint32_t(v_count);
  uint32_t first_idx_or_vert = uint32_t(v_first);
  int32_t base_vertex = 0;

  if (prim_type == GPU_PRIM_TRI_FAN) {
    key.topology = wgpu::PrimitiveTopology::TriangleList;
    key.strip_index_format = wgpu::IndexFormat::Undefined;
    if (v_count < 3) {
      return;
    }
    std::vector<uint32_t> expanded;
    expanded.reserve(size_t(v_count - 2) * 3);
    if (wgpu_elem && !wgpu_elem->cpu_copy().empty()) {
      const auto &raw = wgpu_elem->cpu_copy();
      auto get_idx = [&](int k) -> uint32_t {
        int pos = int(wgpu_elem->index_start_get()) + v_first + k;
        if (wgpu_elem->is_32bit()) {
          const uint32_t *p = reinterpret_cast<const uint32_t *>(raw.data());
          return (size_t(pos) < raw.size() / 4) ? p[pos] : 0;
        }
        const uint16_t *p = reinterpret_cast<const uint16_t *>(raw.data());
        return (size_t(pos) < raw.size() / 2) ? p[pos] : 0;
      };
      uint32_t v0 = get_idx(0);
      for (int i = 1; i + 1 < v_count; i++) {
        expanded.push_back(v0);
        expanded.push_back(get_idx(i));
        expanded.push_back(get_idx(i + 1));
      }
      base_vertex = int32_t(wgpu_elem->index_base_get());
    }
    else {
      for (int i = 1; i + 1 < v_count; i++) {
        expanded.push_back(uint32_t(v_first));
        expanded.push_back(uint32_t(v_first + i));
        expanded.push_back(uint32_t(v_first + i + 1));
      }
    }
    WGPUBufferBinding slice = ctx->alloc_temp_indices(expanded.data(),
                                                      expanded.size() * sizeof(uint32_t));
    use_indexed = true;
    index_buf = slice.buffer;
    index_offset = slice.offset;
    index_fmt = wgpu::IndexFormat::Uint32;
    draw_count = uint32_t(expanded.size());
    first_idx_or_vert = 0;
  }
  else if (prim_type == GPU_PRIM_LINE_LOOP) {
    key.topology = wgpu::PrimitiveTopology::LineStrip;
    key.strip_index_format = wgpu::IndexFormat::Uint32;
    if (v_count < 2) {
      return;
    }
    std::vector<uint32_t> expanded;
    expanded.reserve(size_t(v_count) + 1);
    for (int i = 0; i < v_count; i++) {
      expanded.push_back(uint32_t(v_first + i));
    }
    expanded.push_back(uint32_t(v_first));
    WGPUBufferBinding slice = ctx->alloc_temp_indices(expanded.data(),
                                                      expanded.size() * sizeof(uint32_t));
    use_indexed = true;
    index_buf = slice.buffer;
    index_offset = slice.offset;
    index_fmt = wgpu::IndexFormat::Uint32;
    draw_count = uint32_t(expanded.size());
    first_idx_or_vert = 0;
  }
  else {
    key.topology = to_wgpu_topology(prim_type);
    if (use_indexed) {
      index_buf = wgpu_elem->wgpu_buffer();
      if (!index_buf) {
        return;
      }
      index_fmt = wgpu_elem->is_32bit() ? wgpu::IndexFormat::Uint32 : wgpu::IndexFormat::Uint16;
      first_idx_or_vert = wgpu_elem->index_start_get() + uint32_t(v_first);
      base_vertex = int32_t(wgpu_elem->index_base_get());
      if (key.topology == wgpu::PrimitiveTopology::LineStrip ||
          key.topology == wgpu::PrimitiveTopology::TriangleStrip)
      {
        key.strip_index_format = index_fmt;
      }
    }
    else {
      key.strip_index_format = wgpu::IndexFormat::Undefined;
    }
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
  for (uint32_t i = 0; i < vb_slot_count; i++) {
    pass.SetVertexBuffer(i, bound_vbs[i], bound_vb_offsets[i]);
  }

  if (use_indexed) {
    pass.SetIndexBuffer(index_buf, index_fmt, index_offset);
    pass.DrawIndexed(draw_count, uint32_t(i_count), first_idx_or_vert, base_vertex, uint32_t(i_first));
  }
  else {
    pass.Draw(draw_count, uint32_t(i_count), first_idx_or_vert, uint32_t(i_first));
  }
}

void WGPUBatch::draw_indirect(gpu::StorageBuf *indirect_buf, intptr_t offset)
{
  if (!indirect_buf) {
    return;
  }
  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->shader || !ctx->active_fb) {
    return;
  }
  auto *wgpu_shader = static_cast<WGPUShader *>(ctx->shader);
  if (!wgpu_shader->is_valid() || wgpu_shader->is_compute()) {
    return;
  }
  auto *ssbo = static_cast<WGPUStorageBuf *>(indirect_buf);
  wgpu::Buffer ind_buf = ssbo->wgpu_buffer();
  if (!ind_buf) {
    return;
  }

  GPU_matrix_bind(ctx->shader);
  Shader::set_srgb_uniform(ctx, ctx->shader);

  auto *fb = static_cast<WGPUFrameBuffer *>(ctx->active_fb);
  const WGPUShaderInterface &iface = wgpu_shader->wgpu_interface();

  WGPUPipelineKey key = {};
  key.state_data = ctx->state_manager->state.data;
  key.stencil_compare_mask = ctx->state_manager->mutable_state.stencil_compare_mask;
  key.stencil_write_mask = ctx->state_manager->mutable_state.stencil_write_mask;
  fb->fill_pipeline_formats(key.color_count, key.color_formats, key.depth_format);
  key.topology = to_wgpu_topology(prim_type);

  std::array<wgpu::Buffer, 8> bound_vbs = {};
  uint32_t vb_slot_count = 0;
  uint32_t matched_attr_mask = 0;

  for (int v_idx = 0; v_idx < GPU_BATCH_VBO_MAX_LEN && vb_slot_count < 7; v_idx++) {
    auto *vbo = static_cast<WGPUVertBuf *>(verts[v_idx]);
    if (!vbo) {
      continue;
    }
    wgpu::Buffer buf = vbo->wgpu_buffer();
    if (!buf) {
      continue;
    }
    const GPUVertFormat &fmt = vbo->format;
    WGPUVertexBufferKey vb_key = {};
    vb_key.array_stride = fmt.stride;
    vb_key.step_mode = wgpu::VertexStepMode::Vertex;
    for (uint a_idx = 0; a_idx < fmt.attr_len; a_idx++) {
      const GPUVertAttr &attr = fmt.attrs[a_idx];
      for (uint n_idx = 0; n_idx < attr.name_len; n_idx++) {
        const char *aname = GPU_vertformat_attr_name_get(&fmt, &attr, n_idx);
        const ShaderInput *sin = iface.attr_get(aname);
        if (!sin || sin->location < 0 || sin->location >= GPU_VERT_ATTR_MAX_LEN ||
            (matched_attr_mask & (1u << sin->location)))
        {
          continue;
        }
        if (vb_key.attr_count < 16) {
          vb_key.attrs[vb_key.attr_count++] = {
              uint32_t(sin->location), attr.offset, to_wgpu_vertex_format(attr)};
          matched_attr_mask |= (1u << sin->location);
        }
      }
    }
    if (vb_key.attr_count > 0) {
      key.vbs[vb_slot_count] = vb_key;
      bound_vbs[vb_slot_count] = buf;
      vb_slot_count++;
    }
  }
  const uint32_t missing_mask = iface.enabled_attr_mask_ & ~matched_attr_mask;
  if (missing_mask != 0 && vb_slot_count < 8) {
    WGPUVertexBufferKey dummy_key = {};
    dummy_key.array_stride = 0;
    dummy_key.step_mode = wgpu::VertexStepMode::Vertex;
    for (uint32_t loc = 0; loc < GPU_VERT_ATTR_MAX_LEN; loc++) {
      if ((missing_mask & (1u << loc)) && dummy_key.attr_count < 16) {
        dummy_key.attrs[dummy_key.attr_count++] = {
            loc, 0, dummy_vertex_format_for_attr_type(iface.attr_types_[loc])};
      }
    }
    if (dummy_key.attr_count > 0) {
      key.vbs[vb_slot_count] = dummy_key;
      bound_vbs[vb_slot_count] = ctx->dummy_buffer();
      vb_slot_count++;
    }
  }
  key.vb_count = vb_slot_count;

  auto *wgpu_elem = static_cast<WGPUIndexBuf *>(elem);
  if (wgpu_elem && (key.topology == wgpu::PrimitiveTopology::LineStrip ||
                    key.topology == wgpu::PrimitiveTopology::TriangleStrip))
  {
    key.strip_index_format = wgpu_elem->is_32bit() ? wgpu::IndexFormat::Uint32 :
                                                     wgpu::IndexFormat::Uint16;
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
  for (uint32_t i = 0; i < vb_slot_count; i++) {
    pass.SetVertexBuffer(i, bound_vbs[i], 0);
  }
  if (wgpu_elem) {
    wgpu::Buffer ib = wgpu_elem->wgpu_buffer();
    if (ib) {
      pass.SetIndexBuffer(
          ib,
          wgpu_elem->is_32bit() ? wgpu::IndexFormat::Uint32 : wgpu::IndexFormat::Uint16,
          0);
      pass.DrawIndexedIndirect(ind_buf, uint64_t(offset));
    }
  }
  else {
    pass.DrawIndirect(ind_buf, uint64_t(offset));
  }
}

void WGPUBatch::multi_draw_indirect(gpu::StorageBuf *indirect_buf,
                                    int count,
                                    intptr_t offset,
                                    intptr_t stride)
{
  for (int i = 0; i < count; i++) {
    draw_indirect(indirect_buf, offset + i * stride);
  }
}

}  // namespace blender::gpu
