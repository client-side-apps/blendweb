/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_shader_private.hh"
#include "wgpu_common.hh"
#include "wgpu_shader_interface.hh"

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace blender::gpu {

class WGPUContext;

struct WGPUVertexAttrKey {
  uint32_t shader_location = 0;
  uint32_t offset = 0;
  wgpu::VertexFormat format = wgpu::VertexFormat::Float32x4;
};

struct WGPUVertexBufferKey {
  uint64_t array_stride = 0;
  wgpu::VertexStepMode step_mode = wgpu::VertexStepMode::Vertex;
  uint32_t attr_count = 0;
  std::array<WGPUVertexAttrKey, 16> attrs = {};
};

struct WGPUPipelineKey {
  uint64_t state_data = 0;
  uint8_t stencil_compare_mask = 0xFF;
  uint8_t stencil_write_mask = 0xFF;
  wgpu::PrimitiveTopology topology = wgpu::PrimitiveTopology::TriangleList;
  wgpu::IndexFormat strip_index_format = wgpu::IndexFormat::Undefined;
  uint32_t color_count = 0;
  std::array<wgpu::TextureFormat, 8> color_formats = {};
  wgpu::TextureFormat depth_format = wgpu::TextureFormat::Undefined;
  uint32_t vb_count = 0;
  std::array<WGPUVertexBufferKey, 8> vbs = {};

  bool operator==(const WGPUPipelineKey &o) const;
};

struct WGPUPipelineKeyHash {
  size_t operator()(const WGPUPipelineKey &k) const;
};

class WGPUShader : public Shader {
 public:
  WGPUShader(const char *name);
  ~WGPUShader() override;

  void init(const shader::ShaderCreateInfo &info, bool is_codegen_only) override;
  const shader::ShaderCreateInfo &patch_create_info(
      const shader::ShaderCreateInfo &original_info) override;

  void vertex_shader_from_glsl(const shader::ShaderCreateInfo &info,
                               MutableSpan<StringRefNull> sources) override;
  void geometry_shader_from_glsl(const shader::ShaderCreateInfo &info,
                                 MutableSpan<StringRefNull> sources) override;
  void fragment_shader_from_glsl(const shader::ShaderCreateInfo &info,
                                 MutableSpan<StringRefNull> sources) override;
  void compute_shader_from_glsl(const shader::ShaderCreateInfo &info,
                                MutableSpan<StringRefNull> sources) override;
  bool finalize(const shader::ShaderCreateInfo *info = nullptr) override;
  void warm_cache(int limit) override;

  void bind(const shader::SpecializationConstants *constants_state) override;
  void unbind() override;

  void uniform_float(int location, int comp_len, int array_size, const float *data) override;
  void uniform_int(int location, int comp_len, int array_size, const int *data) override;

  std::string resources_declare(const shader::ShaderCreateInfo &info) const override;
  std::string vertex_interface_declare(const shader::ShaderCreateInfo &info) const override;
  std::string fragment_interface_declare(const shader::ShaderCreateInfo &info) const override;
  std::string geometry_interface_declare(const shader::ShaderCreateInfo &info) const override;
  std::string geometry_layout_declare(const shader::ShaderCreateInfo &info) const override;
  std::string compute_layout_declare(const shader::ShaderCreateInfo &info) const override;

  WGPUShaderInterface &wgpu_interface() const
  {
    return *static_cast<WGPUShaderInterface *>(interface);
  }

  bool is_valid() const
  {
    return is_valid_;
  }
  bool is_compute() const
  {
    return is_compute_;
  }

  wgpu::RenderPipeline get_or_create_render_pipeline(WGPUContext &ctx,
                                                     const WGPUPipelineKey &key);
  wgpu::ComputePipeline get_or_create_compute_pipeline(WGPUContext &ctx);
  wgpu::BindGroup create_bind_group(WGPUContext &ctx);

 private:
  bool compile_stage(int glslang_stage,
                     const char *stage_name,
                     MutableSpan<StringRefNull> sources,
                     wgpu::ShaderModule &r_module,
                     std::string &r_wgsl);

  std::string build_glsl_patch(const char *stage_define) const;

  bool is_compute_ = false;
  bool is_valid_ = false;
  bool vert_ok_ = true;
  bool frag_ok_ = true;
  bool comp_ok_ = true;
  uint32_t frag_output_mask_ = 0;

  wgpu::ShaderModule vert_module_;
  wgpu::ShaderModule frag_module_;
  wgpu::ShaderModule comp_module_;
  std::string vert_wgsl_;
  std::string frag_wgsl_;
  std::string comp_wgsl_;

  wgpu::BindGroupLayout bind_group_layout_;
  wgpu::PipelineLayout pipeline_layout_;

  std::vector<uint8_t> push_const_data_;
  shader::SpecializationConstants active_constants_ = {};
  bool has_active_constants_ = false;

  std::unordered_map<WGPUPipelineKey, wgpu::RenderPipeline, WGPUPipelineKeyHash> render_pipelines_;
  wgpu::ComputePipeline compute_pipeline_;
};

}  // namespace blender::gpu
