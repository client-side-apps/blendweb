/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_shader_interface.hh"

#include <cstring>

namespace blender::gpu {

using namespace blender::gpu::shader;

static void std140_type_layout(Type type,
                               int array_size,
                               uint32_t &r_align,
                               uint32_t &r_size,
                               uint32_t &r_stride)
{
  uint32_t base_align = 4;
  uint32_t base_size = 4;
  switch (type) {
    case Type::float_t:
    case Type::int_t:
    case Type::uint_t:
    case Type::bool_t:
      base_align = 4;
      base_size = 4;
      break;
    case Type::float2_t:
    case Type::int2_t:
    case Type::uint2_t:
      base_align = 8;
      base_size = 8;
      break;
    case Type::float3_t:
    case Type::int3_t:
    case Type::uint3_t:
      base_align = 16;
      base_size = 12;
      break;
    case Type::float4_t:
    case Type::int4_t:
    case Type::uint4_t:
      base_align = 16;
      base_size = 16;
      break;
    case Type::float3x3_t:
      /* In std140, mat3 is 3 columns of vec4 (48 bytes). */
      base_align = 16;
      base_size = 48;
      break;
    case Type::float4x4_t:
      base_align = 16;
      base_size = 64;
      break;
    default:
      base_align = 16;
      base_size = 16;
      break;
  }

  if (array_size > 0) {
    /* In std140, array element stride is rounded up to multiple of 16 bytes. */
    r_align = (base_align < 16) ? 16 : base_align;
    r_stride = uint32_t(align_up(base_size, 16));
    r_size = r_stride * uint32_t(array_size);
  }
  else {
    r_align = base_align;
    r_stride = base_size;
    r_size = base_size;
  }
}

void WGPUShaderInterface::init(const ShaderCreateInfo &info)
{
  is_compute_ = !info.compute_source_.is_empty() || !info.compute_source_generated.empty();

  attr_len_ = info.vertex_inputs_.size();
  uniform_len_ = info.push_constants_.size() + info.subpass_inputs_.size();
  constant_len_ = info.specialization_constants_.size();
  ubo_len_ = 0;
  ssbo_len_ = 0;
  tlas_len_ = 0;

  Vector<ShaderCreateInfo::Resource> all_resources;
  all_resources.extend(info.pass_resources_);
  all_resources.extend(info.batch_resources_);
  all_resources.extend(info.geometry_resources_);

  for (const ShaderCreateInfo::Resource &res : all_resources) {
    switch (res.bind_type) {
      case ShaderCreateInfo::Resource::BindType::SAMPLER:
      case ShaderCreateInfo::Resource::BindType::IMAGE:
        uniform_len_++;
        break;
      case ShaderCreateInfo::Resource::BindType::UNIFORM_BUFFER:
        ubo_len_++;
        break;
      case ShaderCreateInfo::Resource::BindType::STORAGE_BUFFER:
        ssbo_len_++;
        break;
      case ShaderCreateInfo::Resource::BindType::ACCELERATION_STRUCTURE:
        tlas_len_++;
        break;
    }
  }

  const bool has_push_constants = !info.push_constants_.is_empty();
  static const char PUSH_NAME[] = "wgpu_push_constants";
  size_t names_size = info.interface_names_size_ + 64 + info.subpass_inputs_.size() * 24;
  if (has_push_constants) {
    ubo_len_++;
    names_size += sizeof(PUSH_NAME);
  }

  const int32_t input_tot_len = attr_len_ + ubo_len_ + uniform_len_ + ssbo_len_ + constant_len_ +
                                tlas_len_;
  inputs_ = MEM_new_array_zeroed<ShaderInput>(input_tot_len, __func__);
  name_buffer_ = MEM_new_array_uninitialized<char>(names_size, "wgpu_name_buffer");

  ShaderInput *input_ptr = inputs_;
  uint32_t name_offset = 0;

  /* 1. Vertex attributes. */
  for (const ShaderCreateInfo::VertIn &attr : info.vertex_inputs_) {
    copy_input_name(input_ptr, attr.name, name_buffer_, name_offset);
    input_ptr->location = input_ptr->binding = attr.index;
    if (input_ptr->location >= 0 && input_ptr->location < GPU_VERT_ATTR_MAX_LEN) {
      enabled_attr_mask_ |= (1u << input_ptr->location);
      attr_types_[input_ptr->location] = uint8_t(attr.type);
    }
    input_ptr++;
  }

  /* 2. Uniform buffers. */
  for (const ShaderCreateInfo::Resource &res : all_resources) {
    if (res.bind_type == ShaderCreateInfo::Resource::BindType::UNIFORM_BUFFER) {
      copy_input_name(input_ptr, res.uniformbuf.name, name_buffer_, name_offset);
      input_ptr->location = input_ptr->binding = res.slot;
      if (res.slot >= 0 && res.slot < 16) {
        enabled_ubo_mask_ |= (1u << res.slot);
      }
      input_ptr++;
    }
  }
  if (has_push_constants) {
    copy_input_name(input_ptr, PUSH_NAME, name_buffer_, name_offset);
    input_ptr->location = input_ptr->binding = -1;
    input_ptr++;
  }

  /* 3. Uniforms: subpass inputs, samplers, images, push constants. */
  for (const ShaderCreateInfo::SubpassIn &sub : info.subpass_inputs_) {
    std::string sname = "gpu_subpass_img_" + std::to_string(sub.index);
    copy_input_name(input_ptr, sname.c_str(), name_buffer_, name_offset);
    input_ptr->location = input_ptr->binding = sub.index;
    input_ptr++;
  }
  for (const ShaderCreateInfo::Resource &res : all_resources) {
    if (res.bind_type == ShaderCreateInfo::Resource::BindType::SAMPLER) {
      copy_input_name(input_ptr, res.sampler.name, name_buffer_, name_offset);
      input_ptr->location = input_ptr->binding = res.slot;
      if (res.slot >= 0 && res.slot < 64) {
        enabled_tex_mask_ |= (uint64_t(1) << res.slot);
      }
      input_ptr++;
    }
    else if (res.bind_type == ShaderCreateInfo::Resource::BindType::IMAGE) {
      copy_input_name(input_ptr, res.image.name, name_buffer_, name_offset);
      input_ptr->location = input_ptr->binding = res.slot;
      if (res.slot >= 0 && res.slot < 8) {
        enabled_ima_mask_ |= (1u << res.slot);
      }
      input_ptr++;
    }
  }
  set_image_formats_from_info(info);

  /* Push constants get location starting at 1024. */
  uint32_t pc_offset = 0;
  int32_t pc_loc = 1024;
  for (const ShaderCreateInfo::PushConst &pc : info.push_constants_) {
    copy_input_name(input_ptr, pc.name, name_buffer_, name_offset);
    input_ptr->location = pc_loc;
    input_ptr->binding = -1;
    input_ptr++;

    uint32_t align = 4, size = 4, stride = 4;
    std140_type_layout(pc.type, pc.array_size, align, size, stride);
    pc_offset = uint32_t(align_up(pc_offset, align));

    WGPUPushConstField field = {};
    field.location = pc_loc;
    field.type = pc.type;
    field.array_size = pc.array_size;
    field.offset = pc_offset;
    field.size = size;
    field.array_stride = stride;
    push_const_fields_.append(field);

    pc_offset += size;
    pc_loc++;
  }
  if (has_push_constants) {
    push_const_size_ = uint32_t(align_up(pc_offset, 16));
    if (push_const_size_ == 0) {
      push_const_size_ = 16;
    }
  }

  /* 4. Storage buffers. */
  for (const ShaderCreateInfo::Resource &res : all_resources) {
    if (res.bind_type == ShaderCreateInfo::Resource::BindType::STORAGE_BUFFER) {
      copy_input_name(input_ptr, res.storagebuf.name, name_buffer_, name_offset);
      input_ptr->location = input_ptr->binding = res.slot;
      if (res.slot >= 0 && res.slot < 16) {
        enabled_ssbo_mask_ |= (1u << res.slot);
      }
      input_ptr++;
    }
  }
  for (const ShaderCreateInfo::Resource &res : info.geometry_resources_) {
    if (res.bind_type == ShaderCreateInfo::Resource::BindType::STORAGE_BUFFER) {
      ssbo_attr_mask_ |= (1u << res.slot);
    }
  }

  /* 5. Acceleration structures (unused on WebGPU, kept for ShaderInterface bookkeeping). */
  for (const ShaderCreateInfo::Resource &res : all_resources) {
    if (res.bind_type == ShaderCreateInfo::Resource::BindType::ACCELERATION_STRUCTURE) {
      copy_input_name(input_ptr, res.acceleration_structure.name, name_buffer_, name_offset);
      input_ptr->location = input_ptr->binding = res.slot;
      input_ptr++;
    }
  }

  /* 6. Specialization constants. */
  int constant_id = 0;
  for (const SpecializationConstant &sc : info.specialization_constants_) {
    copy_input_name(input_ptr, sc.name, name_buffer_, name_offset);
    input_ptr->location = constant_id++;
    input_ptr++;
  }

  sort_inputs();

  /* Populate builtin lookups. */
  for (int32_t u_int = 0; u_int < GPU_NUM_UNIFORMS; u_int++) {
    GPUUniformBuiltin u = static_cast<GPUUniformBuiltin>(u_int);
    const ShaderInput *uni = this->uniform_get(builtin_uniform_name(u));
    builtins_[u] = (uni != nullptr) ? uni->location : -1;
  }
  for (int32_t u_int = 0; u_int < GPU_NUM_UNIFORM_BLOCKS; u_int++) {
    GPUUniformBlockBuiltin u = static_cast<GPUUniformBlockBuiltin>(u_int);
    const ShaderInput *block = this->ubo_get(builtin_uniform_block_name(u));
    builtin_blocks_[u] = (block != nullptr) ? block->binding : -1;
  }

  /* Assign flat @group(0) WebGPU bindings. */
  uint32_t next_binding = 0;
  if (has_push_constants) {
    push_const_binding_ = int32_t(next_binding++);
    WGPUBindingDesc bd = {};
    bd.kind = WGPUBindingKind::PUSH_CONSTANTS;
    bd.wgpu_binding = uint32_t(push_const_binding_);
    bd.blender_slot = -1;
    bd.name = "wgpu_push_constants";
    bindings_.append(bd);
  }

  /* Subpass inputs as separate texture + sampler pairs. */
  for (const ShaderCreateInfo::SubpassIn &sub : info.subpass_inputs_) {
    const uint32_t tex_b = next_binding++;
    const uint32_t smp_b = next_binding++;
    WGPUBindingDesc td = {};
    td.kind = WGPUBindingKind::SAMPLER_TEXTURE;
    td.wgpu_binding = tex_b;
    td.blender_slot = sub.index;
    td.image_type = sub.img_type;
    td.name = "gpu_subpass_img_" + std::to_string(sub.index);
    bindings_.append(td);

    WGPUBindingDesc sd = {};
    sd.kind = WGPUBindingKind::SAMPLER_STATE;
    sd.wgpu_binding = smp_b;
    sd.blender_slot = sub.index;
    sd.image_type = sub.img_type;
    sd.name = td.name;
    bindings_.append(sd);
  }

  for (const ShaderCreateInfo::Resource &res : all_resources) {
    switch (res.bind_type) {
      case ShaderCreateInfo::Resource::BindType::UNIFORM_BUFFER: {
        WGPUBindingDesc bd = {};
        bd.kind = WGPUBindingKind::UNIFORM_BUFFER;
        bd.wgpu_binding = next_binding++;
        bd.blender_slot = res.slot;
        bd.name = res.uniformbuf.name;
        bindings_.append(bd);
        break;
      }
      case ShaderCreateInfo::Resource::BindType::STORAGE_BUFFER: {
        WGPUBindingDesc bd = {};
        bd.kind = WGPUBindingKind::STORAGE_BUFFER;
        bd.wgpu_binding = next_binding++;
        bd.blender_slot = res.slot;
        bd.qualifiers = res.storagebuf.qualifiers;
        bd.read_only = !flag_is_set(res.storagebuf.qualifiers, Qualifier::write);
        bd.name = res.storagebuf.name;
        bindings_.append(bd);
        break;
      }
      case ShaderCreateInfo::Resource::BindType::SAMPLER: {
        const uint32_t tex_b = next_binding++;
        const uint32_t smp_b = next_binding++;
        WGPUBindingDesc td = {};
        td.kind = WGPUBindingKind::SAMPLER_TEXTURE;
        td.wgpu_binding = tex_b;
        td.blender_slot = res.slot;
        td.image_type = res.sampler.type;
        td.name = res.sampler.name;
        bindings_.append(td);

        WGPUBindingDesc sd = {};
        sd.kind = WGPUBindingKind::SAMPLER_STATE;
        sd.wgpu_binding = smp_b;
        sd.blender_slot = res.slot;
        sd.image_type = res.sampler.type;
        sd.name = res.sampler.name;
        bindings_.append(sd);
        break;
      }
      case ShaderCreateInfo::Resource::BindType::IMAGE: {
        WGPUBindingDesc bd = {};
        bd.kind = WGPUBindingKind::STORAGE_IMAGE;
        bd.wgpu_binding = next_binding++;
        bd.blender_slot = res.slot;
        bd.image_type = res.image.type;
        bd.image_format = res.image.format;
        bd.qualifiers = res.image.qualifiers;
        bd.read_only = !flag_is_set(res.image.qualifiers, Qualifier::write);
        bd.name = res.image.name;
        bindings_.append(bd);
        break;
      }
      case ShaderCreateInfo::Resource::BindType::ACCELERATION_STRUCTURE:
        break;
    }
  }
}

const WGPUPushConstField *WGPUShaderInterface::push_const_find(int location) const
{
  for (const WGPUPushConstField &f : push_const_fields_) {
    if (f.location == location) {
      return &f;
    }
  }
  return nullptr;
}

int32_t WGPUShaderInterface::find_binding(WGPUBindingKind kind, int32_t blender_slot) const
{
  for (const WGPUBindingDesc &b : bindings_) {
    if (b.kind == kind && b.blender_slot == blender_slot) {
      return int32_t(b.wgpu_binding);
    }
  }
  return -1;
}

}  // namespace blender::gpu
