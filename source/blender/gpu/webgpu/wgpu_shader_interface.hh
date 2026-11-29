/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_create_info.hh"
#include "gpu_shader_interface.hh"
#include "wgpu_common.hh"

#include "BLI_vector.hh"

namespace blender::gpu {

enum class WGPUBindingKind {
  PUSH_CONSTANTS,
  UNIFORM_BUFFER,
  STORAGE_BUFFER,
  SAMPLER_TEXTURE,
  SAMPLER_STATE,
  STORAGE_IMAGE,
};

struct WGPUBindingDesc {
  WGPUBindingKind kind = WGPUBindingKind::UNIFORM_BUFFER;
  uint32_t wgpu_binding = 0;
  int32_t blender_slot = -1;
  bool read_only = true;
  shader::ImageType image_type = shader::ImageType::Float2D;
  TextureFormat image_format = TextureFormat::UNORM_8_8_8_8;
  shader::Qualifier qualifiers = shader::Qualifier::read;
  std::string name;
};

struct WGPUPushConstField {
  int32_t location = -1;
  shader::Type type = shader::Type::float_t;
  int array_size = 0;
  uint32_t offset = 0;
  uint32_t size = 0;
  uint32_t array_stride = 0;
};

class WGPUShaderInterface : public ShaderInterface {
 public:
  Vector<WGPUBindingDesc> bindings_;
  Vector<WGPUPushConstField> push_const_fields_;
  uint32_t push_const_size_ = 0;
  int32_t push_const_binding_ = -1;
  bool is_compute_ = false;

  WGPUShaderInterface() = default;
  ~WGPUShaderInterface() override = default;

  void init(const shader::ShaderCreateInfo &info);

  const WGPUPushConstField *push_const_find(int location) const;
  int32_t find_binding(WGPUBindingKind kind, int32_t blender_slot) const;
};

}  // namespace blender::gpu
