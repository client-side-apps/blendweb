/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_shader.hh"

#include "wgpu_context.hh"
#include "wgpu_state.hh"
#include "wgpu_texture.hh"

#include "gpu_shader_dependency_private.hh"

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <glslang/Public/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>

#include <naga_c.h>

#include <cstdio>
#include <cstring>
#include <sstream>
#include <unordered_set>

namespace blender::gpu {

using namespace blender::gpu::shader;

/* -------------------------------------------------------------------- */
/** \name Pipeline Key Hashing
 * \{ */

bool WGPUPipelineKey::operator==(const WGPUPipelineKey &o) const
{
  if (state_data != o.state_data || stencil_compare_mask != o.stencil_compare_mask ||
      stencil_write_mask != o.stencil_write_mask || topology != o.topology ||
      strip_index_format != o.strip_index_format || color_count != o.color_count ||
      depth_format != o.depth_format || vb_count != o.vb_count)
  {
    return false;
  }
  for (uint32_t i = 0; i < color_count; i++) {
    if (color_formats[i] != o.color_formats[i]) {
      return false;
    }
  }
  for (uint32_t i = 0; i < vb_count; i++) {
    const auto &a = vbs[i];
    const auto &b = o.vbs[i];
    if (a.array_stride != b.array_stride || a.step_mode != b.step_mode ||
        a.attr_count != b.attr_count)
    {
      return false;
    }
    for (uint32_t j = 0; j < a.attr_count; j++) {
      if (a.attrs[j].shader_location != b.attrs[j].shader_location ||
          a.attrs[j].offset != b.attrs[j].offset || a.attrs[j].format != b.attrs[j].format)
      {
        return false;
      }
    }
  }
  return true;
}

static inline void hash_combine(size_t &h, uint64_t v)
{
  h ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
}

size_t WGPUPipelineKeyHash::operator()(const WGPUPipelineKey &k) const
{
  size_t h = 0;
  hash_combine(h, k.state_data);
  hash_combine(h, (uint64_t(k.stencil_compare_mask) << 8) | uint64_t(k.stencil_write_mask));
  hash_combine(h, uint64_t(k.topology));
  hash_combine(h, uint64_t(k.strip_index_format));
  hash_combine(h, k.color_count);
  for (uint32_t i = 0; i < k.color_count; i++) {
    hash_combine(h, uint64_t(k.color_formats[i]));
  }
  hash_combine(h, uint64_t(k.depth_format));
  hash_combine(h, k.vb_count);
  for (uint32_t i = 0; i < k.vb_count; i++) {
    hash_combine(h, k.vbs[i].array_stride);
    hash_combine(h, uint64_t(k.vbs[i].step_mode));
    hash_combine(h, k.vbs[i].attr_count);
    for (uint32_t j = 0; j < k.vbs[i].attr_count; j++) {
      hash_combine(h, k.vbs[i].attrs[j].shader_location);
      hash_combine(h, k.vbs[i].attrs[j].offset);
      hash_combine(h, uint64_t(k.vbs[i].attrs[j].format));
    }
  }
  return h;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name GLSL Code Generation Helpers
 * \{ */

static const char *to_glsl_interp(const Interpolation &interp)
{
  switch (interp) {
    case Interpolation::SMOOTH:
      return "smooth";
    case Interpolation::FLAT:
      return "flat";
    case Interpolation::NO_PERSPECTIVE:
      return "noperspective";
    default:
      return "smooth";
  }
}

static const char *to_glsl_type(const Type &type)
{
  switch (type) {
    case Type::float_t:
      return "float";
    case Type::float2_t:
      return "vec2";
    case Type::float3_t:
      return "vec3";
    case Type::float4_t:
      return "vec4";
    case Type::float3x3_t:
      return "mat3";
    case Type::float4x4_t:
      return "mat4";
    case Type::uint_t:
      return "uint";
    case Type::uint2_t:
      return "uvec2";
    case Type::uint3_t:
      return "uvec3";
    case Type::uint4_t:
      return "uvec4";
    case Type::int_t:
      return "int";
    case Type::int2_t:
      return "ivec2";
    case Type::int3_t:
      return "ivec3";
    case Type::int4_t:
      return "ivec4";
    case Type::bool_t:
      return "bool";
    default:
      return "vec4";
  }
}

static const char *to_glsl_image_format(const TextureFormat &type)
{
  switch (type) {
    case TextureFormat::UINT_8_8_8_8:
      return "rgba8ui";
    case TextureFormat::SINT_8_8_8_8:
      return "rgba8i";
    case TextureFormat::UNORM_8_8_8_8:
    case TextureFormat::UNORM_8_8:
    case TextureFormat::UNORM_8:
      return "rgba8";
    case TextureFormat::SNORM_8_8_8_8:
    case TextureFormat::SNORM_8_8:
    case TextureFormat::SNORM_8:
      return "rgba8_snorm";
    case TextureFormat::UINT_32_32_32_32:
      return "rgba32ui";
    case TextureFormat::SINT_32_32_32_32:
      return "rgba32i";
    case TextureFormat::SFLOAT_32_32_32_32:
      return "rgba32f";
    case TextureFormat::UINT_16_16_16_16:
      return "rgba16ui";
    case TextureFormat::SINT_16_16_16_16:
      return "rgba16i";
    case TextureFormat::SFLOAT_16_16_16_16:
    case TextureFormat::UNORM_16_16_16_16:
    case TextureFormat::SNORM_16_16_16_16:
    case TextureFormat::SFLOAT_16_16:
    case TextureFormat::UNORM_16_16:
    case TextureFormat::SNORM_16_16:
    case TextureFormat::UFLOAT_11_11_10:
    case TextureFormat::UFLOAT_9_9_9_EXP_5:
    case TextureFormat::UNORM_10_10_10_2:
      return "rgba16f";
    case TextureFormat::UINT_32_32:
    case TextureFormat::UINT_16_16:
    case TextureFormat::UINT_8_8:
      return "rg32ui";
    case TextureFormat::SINT_32_32:
    case TextureFormat::SINT_16_16:
    case TextureFormat::SINT_8_8:
      return "rg32i";
    case TextureFormat::SFLOAT_32_32:
      return "rg32f";
    case TextureFormat::UINT_32:
    case TextureFormat::UINT_16:
    case TextureFormat::UINT_8:
      return "r32ui";
    case TextureFormat::SINT_32:
    case TextureFormat::SINT_16:
    case TextureFormat::SINT_8:
      return "r32i";
    case TextureFormat::SFLOAT_32:
    case TextureFormat::SFLOAT_16:
    case TextureFormat::UNORM_16:
    case TextureFormat::SNORM_16:
      return "r32f";
    default:
      return "rgba8";
  }
}

static wgpu::TextureFormat to_wgpu_storage_texture_format(TextureFormat fmt)
{
  switch (fmt) {
    case TextureFormat::SFLOAT_16:
    case TextureFormat::UNORM_16:
    case TextureFormat::SNORM_16:
      return wgpu::TextureFormat::R32Float;
    case TextureFormat::SFLOAT_16_16:
    case TextureFormat::UNORM_16_16:
    case TextureFormat::SNORM_16_16:
    case TextureFormat::UFLOAT_11_11_10:
    case TextureFormat::UFLOAT_9_9_9_EXP_5:
    case TextureFormat::UNORM_10_10_10_2:
      return wgpu::TextureFormat::RGBA16Float;
    case TextureFormat::UNORM_8:
    case TextureFormat::UNORM_8_8:
      return wgpu::TextureFormat::RGBA8Unorm;
    case TextureFormat::SNORM_8:
    case TextureFormat::SNORM_8_8:
      return wgpu::TextureFormat::RGBA8Snorm;
    case TextureFormat::UINT_8:
    case TextureFormat::UINT_16:
      return wgpu::TextureFormat::R32Uint;
    case TextureFormat::SINT_8:
    case TextureFormat::SINT_16:
      return wgpu::TextureFormat::R32Sint;
    case TextureFormat::UINT_8_8:
    case TextureFormat::UINT_16_16:
      return wgpu::TextureFormat::RG32Uint;
    case TextureFormat::SINT_8_8:
    case TextureFormat::SINT_16_16:
      return wgpu::TextureFormat::RG32Sint;
    default:
      return to_wgpu_texture_format(fmt, false);
  }
}

static bool wgpu_format_supports_read_write_storage(wgpu::TextureFormat fmt)
{
  return fmt == wgpu::TextureFormat::R32Float || fmt == wgpu::TextureFormat::R32Uint ||
         fmt == wgpu::TextureFormat::R32Sint;
}

static bool split_glsl_sampler_type(const std::string &tok,
                                    std::string &out_tex_type,
                                    std::string &out_smp_type)
{
  if (tok == "sampler1D") {
    out_tex_type = "texture1D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "sampler2D") {
    out_tex_type = "texture2D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "sampler3D") {
    out_tex_type = "texture3D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "samplerCube") {
    out_tex_type = "textureCube";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "sampler1DArray") {
    out_tex_type = "texture1DArray";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "sampler2DArray") {
    out_tex_type = "texture2DArray";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "samplerCubeArray") {
    out_tex_type = "textureCubeArray";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "sampler2DShadow") {
    out_tex_type = "texture2D";
    out_smp_type = "samplerShadow";
    return true;
  }
  if (tok == "samplerCubeShadow") {
    out_tex_type = "textureCube";
    out_smp_type = "samplerShadow";
    return true;
  }
  if (tok == "sampler2DArrayShadow") {
    out_tex_type = "texture2DArray";
    out_smp_type = "samplerShadow";
    return true;
  }
  if (tok == "samplerCubeArrayShadow") {
    out_tex_type = "textureCubeArray";
    out_smp_type = "samplerShadow";
    return true;
  }
  if (tok == "isampler1D") {
    out_tex_type = "itexture1D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "isampler2D") {
    out_tex_type = "itexture2D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "isampler3D") {
    out_tex_type = "itexture3D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "isamplerCube") {
    out_tex_type = "itextureCube";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "isampler1DArray") {
    out_tex_type = "itexture1DArray";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "isampler2DArray") {
    out_tex_type = "itexture2DArray";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "isamplerCubeArray") {
    out_tex_type = "itextureCubeArray";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "usampler1D") {
    out_tex_type = "utexture1D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "usampler2D") {
    out_tex_type = "utexture2D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "usampler3D") {
    out_tex_type = "utexture3D";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "usamplerCube") {
    out_tex_type = "utextureCube";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "usampler1DArray") {
    out_tex_type = "utexture1DArray";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "usampler2DArray") {
    out_tex_type = "utexture2DArray";
    out_smp_type = "sampler";
    return true;
  }
  if (tok == "usamplerCubeArray") {
    out_tex_type = "utextureCubeArray";
    out_smp_type = "sampler";
    return true;
  }
  return false;
}

static bool wgpu_format_is_uint(wgpu::TextureFormat fmt)
{
  return fmt == wgpu::TextureFormat::R8Uint || fmt == wgpu::TextureFormat::R16Uint ||
         fmt == wgpu::TextureFormat::R32Uint || fmt == wgpu::TextureFormat::RG8Uint ||
         fmt == wgpu::TextureFormat::RG16Uint || fmt == wgpu::TextureFormat::RG32Uint ||
         fmt == wgpu::TextureFormat::RGBA8Uint || fmt == wgpu::TextureFormat::RGBA16Uint ||
         fmt == wgpu::TextureFormat::RGBA32Uint || fmt == wgpu::TextureFormat::RGB10A2Uint;
}

static bool wgpu_format_is_sint(wgpu::TextureFormat fmt)
{
  return fmt == wgpu::TextureFormat::R8Sint || fmt == wgpu::TextureFormat::R16Sint ||
         fmt == wgpu::TextureFormat::R32Sint || fmt == wgpu::TextureFormat::RG8Sint ||
         fmt == wgpu::TextureFormat::RG16Sint || fmt == wgpu::TextureFormat::RG32Sint ||
         fmt == wgpu::TextureFormat::RGBA8Sint || fmt == wgpu::TextureFormat::RGBA16Sint ||
         fmt == wgpu::TextureFormat::RGBA32Sint;
}

static bool wgpu_format_compatible_with_sample_type(wgpu::TextureFormat fmt,
                                                    bool is_stencil_view,
                                                    wgpu::TextureSampleType expected)
{
  const bool is_depth = wgpu_format_is_depth(fmt);
  const bool is_uint = wgpu_format_is_uint(fmt);
  const bool is_sint = wgpu_format_is_sint(fmt);
  switch (expected) {
    case wgpu::TextureSampleType::Uint:
      return is_uint || is_stencil_view;
    case wgpu::TextureSampleType::Sint:
      return is_sint;
    case wgpu::TextureSampleType::Depth:
      return is_depth && !is_stencil_view;
    case wgpu::TextureSampleType::UnfilterableFloat:
    case wgpu::TextureSampleType::Float:
      return !is_uint && !is_sint && !is_stencil_view;
    default:
      return true;
  }
}

static bool image_type_is_shadow(ImageType type)
{
  return ELEM(type,
              ImageType::Shadow2D,
              ImageType::Shadow2DArray,
              ImageType::ShadowCube,
              ImageType::ShadowCubeArray);
}

static bool image_type_is_depth(ImageType type)
{
  return image_type_is_shadow(type) ||
         ELEM(type,
              ImageType::Depth2D,
              ImageType::Depth2DArray,
              ImageType::DepthCube,
              ImageType::DepthCubeArray);
}

static std::string glsl_texture_type_name(ImageType type)
{
  std::string prefix;
  switch (type) {
    case ImageType::IntBuffer:
    case ImageType::Int1D:
    case ImageType::Int1DArray:
    case ImageType::Int2D:
    case ImageType::Int2DArray:
    case ImageType::Int3D:
    case ImageType::IntCube:
    case ImageType::IntCubeArray:
    case ImageType::AtomicInt2D:
    case ImageType::AtomicInt2DArray:
    case ImageType::AtomicInt3D:
      prefix = "i";
      break;
    case ImageType::UintBuffer:
    case ImageType::Uint1D:
    case ImageType::Uint1DArray:
    case ImageType::Uint2D:
    case ImageType::Uint2DArray:
    case ImageType::Uint3D:
    case ImageType::UintCube:
    case ImageType::UintCubeArray:
    case ImageType::AtomicUint2D:
    case ImageType::AtomicUint2DArray:
    case ImageType::AtomicUint3D:
      prefix = "u";
      break;
    default:
      break;
  }

  std::string dim;
  switch (type) {
    case ImageType::FloatBuffer:
    case ImageType::IntBuffer:
    case ImageType::UintBuffer:
      dim = "Buffer";
      break;
    case ImageType::Float1D:
    case ImageType::Int1D:
    case ImageType::Uint1D:
      dim = "1D";
      break;
    case ImageType::Float1DArray:
    case ImageType::Int1DArray:
    case ImageType::Uint1DArray:
      dim = "1DArray";
      break;
    case ImageType::Float2D:
    case ImageType::Int2D:
    case ImageType::Uint2D:
    case ImageType::Shadow2D:
    case ImageType::Depth2D:
    case ImageType::AtomicInt2D:
    case ImageType::AtomicUint2D:
      dim = "2D";
      break;
    case ImageType::Float2DArray:
    case ImageType::Int2DArray:
    case ImageType::Uint2DArray:
    case ImageType::Shadow2DArray:
    case ImageType::Depth2DArray:
    case ImageType::AtomicInt2DArray:
    case ImageType::AtomicUint2DArray:
      dim = "2DArray";
      break;
    case ImageType::Float3D:
    case ImageType::Int3D:
    case ImageType::Uint3D:
    case ImageType::AtomicInt3D:
    case ImageType::AtomicUint3D:
      dim = "3D";
      break;
    case ImageType::FloatCube:
    case ImageType::IntCube:
    case ImageType::UintCube:
    case ImageType::ShadowCube:
    case ImageType::DepthCube:
      dim = "Cube";
      break;
    case ImageType::FloatCubeArray:
    case ImageType::IntCubeArray:
    case ImageType::UintCubeArray:
    case ImageType::ShadowCubeArray:
    case ImageType::DepthCubeArray:
      dim = "CubeArray";
      break;
    default:
      dim = "2D";
      break;
  }

  return prefix + "texture" + dim;
}

static std::string glsl_sampler_ctor_name(ImageType type)
{
  std::string tex = glsl_texture_type_name(type);
  /* Replace "texture" with "sampler". */
  size_t pos = tex.find("texture");
  if (pos != std::string::npos) {
    tex.replace(pos, 7, "sampler");
  }
  if (image_type_is_shadow(type)) {
    tex += "Shadow";
  }
  return tex;
}

static std::string glsl_image_type_name(ImageType type)
{
  std::string tex = glsl_texture_type_name(type);
  size_t pos = tex.find("texture");
  if (pos != std::string::npos) {
    tex.replace(pos, 7, "image");
  }
  return tex;
}

static void print_qualifier(std::ostream &os,
                            const Qualifier &qualifiers,
                            bool allow_writeonly)
{
  if (!flag_is_set(qualifiers, Qualifier::no_restrict)) {
    os << "restrict ";
  }
  if (allow_writeonly && !flag_is_set(qualifiers, Qualifier::read)) {
    os << "writeonly ";
  }
  if (!flag_is_set(qualifiers, Qualifier::write)) {
    os << "readonly ";
  }
}

static int get_location_count(const Type &type)
{
  if (type == Type::float4x4_t) {
    return 4;
  }
  if (type == Type::float3x3_t) {
    return 3;
  }
  return 1;
}

static void print_interface(std::ostream &os,
                            const std::string &prefix,
                            const StageInterfaceInfo &iface,
                            int &location,
                            std::string &copy_code)
{
  if (iface.instance_name.is_empty()) {
    for (const StageInterfaceInfo::InOut &inout : iface.inouts) {
      os << "layout(location=" << location << ") " << prefix << " " << to_glsl_interp(inout.interp)
         << " " << to_glsl_type(inout.type) << " " << inout.name << ";\n";
      location += get_location_count(inout.type);
    }
  }
  else {
    /* Flatten named interface blocks into top-level layout(location=...) variables paired with a
     * global struct instance copied in pre_main (fragment) or post_main (vertex). This avoids
     * Naga's SPIR-V validation error on struct-typed @location entry-point arguments while
     * keeping per-member interpolation qualifiers intact. */
    const std::string inst = iface.instance_name;
    const std::string struct_name = "_wgpu_iface_" + std::string(iface.name) + "_" + inst;
    for (const StageInterfaceInfo::InOut &inout : iface.inouts) {
      const std::string var_name = "_wgpu_io_" + inst + "_" + std::string(inout.name);
      os << "layout(location=" << location << ") " << prefix << " " << to_glsl_interp(inout.interp)
         << " " << to_glsl_type(inout.type) << " " << var_name << ";\n";
      location += get_location_count(inout.type);
      if (prefix == "out") {
        copy_code += "  " + var_name + " = " + inst + "." + std::string(inout.name) + ";\n";
      }
      else {
        copy_code += "  " + inst + "." + std::string(inout.name) + " = " + var_name + ";\n";
      }
    }
    os << "struct " << struct_name << " {\n";
    for (const StageInterfaceInfo::InOut &inout : iface.inouts) {
      os << "  " << to_glsl_type(inout.type) << " " << inout.name << ";\n";
    }
    os << "};\n";
    os << struct_name << " " << inst << ";\n";
  }
}

static std::string main_function_wrapper(const std::string &pre_main, const std::string &post_main)
{
  std::stringstream ss;
  ss << "\nvoid main_function_();\n";
  ss << "void main() {\n";
  ss << pre_main;
  ss << "  main_function_();\n";
  ss << post_main;
  ss << "}\n";
  ss << "#define main main_function_\n\n";
  return ss.str();
}

static void print_wgpu_resource(std::ostream &os,
                                const WGPUShaderInterface &iface,
                                const ShaderCreateInfo::Resource &res)
{
  switch (res.bind_type) {
    case ShaderCreateInfo::Resource::BindType::SAMPLER:
      /* Samplers are declared at global scope in resources_declare() so they are always visible
       * across all included headers and shader stages. */
      break;
    case ShaderCreateInfo::Resource::BindType::IMAGE: {
      int32_t img_b = iface.find_binding(WGPUBindingKind::STORAGE_IMAGE, res.slot);
      wgpu::TextureFormat sfmt = to_wgpu_storage_texture_format(res.image.format);
      Qualifier q = res.image.qualifiers;
      if (flag_is_set(q, Qualifier::read) && flag_is_set(q, Qualifier::write) &&
          !wgpu_format_supports_read_write_storage(sfmt))
      {
        q = q & ~Qualifier::read;
      }
      os << "layout(set = 0, binding = " << img_b << ", "
         << to_glsl_image_format(res.image.format) << ") uniform ";
      print_qualifier(os, q, true);
      os << glsl_image_type_name(res.image.type) << " " << res.image.name << ";";
      break;
    }
    case ShaderCreateInfo::Resource::BindType::UNIFORM_BUFFER: {
      int32_t ubo_b = iface.find_binding(WGPUBindingKind::UNIFORM_BUFFER, res.slot);
      os << "layout(set = 0, binding = " << ubo_b << ", std140) uniform _"
         << res.uniformbuf.name.str_no_array() << " { " << res.uniformbuf.type_name << " "
         << res.uniformbuf.name << "; };";
      break;
    }
    case ShaderCreateInfo::Resource::BindType::STORAGE_BUFFER: {
      int32_t ssbo_b = iface.find_binding(WGPUBindingKind::STORAGE_BUFFER, res.slot);
      os << "layout(set = 0, binding = " << ssbo_b << ", std430) ";
      /* WGSL/Naga forbids write-only storage buffers; emit read_write instead.
       * For compute shaders with any writable SSBO, make all SSBOs read_write to avoid
       * WebGPU's simultaneous ReadOnlyStorage + Storage aliasing error on the same buffer. */
      Qualifier q = res.storagebuf.qualifiers;
      print_qualifier(os, q, false);
      os << "buffer _" << res.storagebuf.name.str_no_array() << " { " << res.storagebuf.type_name
         << " " << res.storagebuf.name << "; };";
      break;
    }
    case ShaderCreateInfo::Resource::BindType::ACCELERATION_STRUCTURE:
      break;
  }
}

static void print_resource_macro_group(std::ostream &os,
                                       const WGPUShaderInterface &iface,
                                       Span<ShaderCreateInfo::Resource> resources,
                                       StringRefNull res_frequency)
{
  StringRefNull active_info = "";
  for (const ShaderCreateInfo::Resource &res : resources) {
    if (assign_if_different(active_info, res.info_name)) {
      os << "\n#define CREATE_INFO_RES_" << res_frequency << "_" << res.info_name << " \\\n";
    }
    print_wgpu_resource(os, iface, res);
    os << " \\\n";
  }
  os << "\n";
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name WGPUShader Implementation
 * \{ */

WGPUShader::WGPUShader(const char *name) : Shader(name) {}

WGPUShader::~WGPUShader() = default;

void WGPUShader::init(const ShaderCreateInfo &info, bool /*is_codegen_only*/)
{
  auto *wgpu_iface = new WGPUShaderInterface();
  wgpu_iface->init(info);
  interface = wgpu_iface;
  is_compute_ = wgpu_iface->is_compute_;
  frag_output_mask_ = 0;
  for (const ShaderCreateInfo::FragOut &output : info.fragment_outputs_) {
    if (output.blend != DualBlend::SRC_1 && output.index >= 0 && output.index < 32) {
      frag_output_mask_ |= (1u << uint32_t(output.index));
    }
  }
  if (wgpu_iface->push_const_size_ > 0) {
    push_const_data_.assign(wgpu_iface->push_const_size_, 0);
  }
}

const ShaderCreateInfo &WGPUShader::patch_create_info(const ShaderCreateInfo &original_info)
{
  return original_info;
}

std::string WGPUShader::build_glsl_patch(const char *stage_define) const
{
  std::stringstream ss;
  ss << "#version 450\n";
  ss << "#extension GL_GOOGLE_cpp_style_line_directive : enable\n";
  ss << "#extension GL_GOOGLE_include_directive : enable\n";
  ss << "#define GPU_ARB_clip_control\n";
  ss << "#define GPU_ARB_derivative_control\n";
  ss << "#define gl_VertexID gl_VertexIndex\n";
  ss << "#define gpu_BaseInstance (0)\n";
  ss << "#define gpu_InstanceIndex (gl_InstanceIndex)\n";
  ss << "#define gl_InstanceID (gpu_InstanceIndex)\n";
  ss << "#define GPU_PROVOKING_VERTEX_LAST\n";
  if (strstr(stage_define, "GPU_VERTEX_SHADER") != nullptr) {
    ss << "float _wgpu_point_size_sink;\n";
    ss << "#define gl_PointSize _wgpu_point_size_sink\n";
  }
  else if (strstr(stage_define, "GPU_FRAGMENT_SHADER") != nullptr) {
    ss << "#define gl_PointCoord vec2(0.5, 0.5)\n";
  }
  ss << stage_define;

  shader::GeneratedSourceList gen_sources{
      shader::GeneratedSource{"gpu_shader_glsl_extension.glsl", {}, ss.str()}};
  std::string compat = fmt::to_string(fmt::join(
      gpu_shader_dependency_get_resolved_source("gpu_shader_compat_glsl.glsl", gen_sources), ""));
  /* Work around Naga SPIR-V->WGSL type mismatches:
   * - Naga translates FindILsb(u32), FindUMsb(u32), and BitCount(u32) to u32 instead of GLSL i32.
   * - Naga's WGSL writer does not support SPIR-V OpIsNan. */
  compat += R"(
int _wgpu_findLSB(uint x) { return findLSB(int(x)); }
int _wgpu_findLSB(int x) { return findLSB(x); }
ivec2 _wgpu_findLSB(uvec2 x) { return findLSB(ivec2(x)); }
ivec3 _wgpu_findLSB(uvec3 x) { return findLSB(ivec3(x)); }
ivec4 _wgpu_findLSB(uvec4 x) { return findLSB(ivec4(x)); }
ivec2 _wgpu_findLSB(ivec2 x) { return findLSB(x); }
ivec3 _wgpu_findLSB(ivec3 x) { return findLSB(x); }
ivec4 _wgpu_findLSB(ivec4 x) { return findLSB(x); }
int _wgpu_findMSB(uint x) { return (x == 0u) ? -1 : ((x >= 0x80000000u) ? 31 : findMSB(int(x))); }
int _wgpu_findMSB(int x) { return findMSB(x); }
ivec2 _wgpu_findMSB(uvec2 x) { return ivec2(_wgpu_findMSB(x.x), _wgpu_findMSB(x.y)); }
ivec3 _wgpu_findMSB(uvec3 x) { return ivec3(_wgpu_findMSB(x.x), _wgpu_findMSB(x.y), _wgpu_findMSB(x.z)); }
ivec4 _wgpu_findMSB(uvec4 x) { return ivec4(_wgpu_findMSB(x.x), _wgpu_findMSB(x.y), _wgpu_findMSB(x.z), _wgpu_findMSB(x.w)); }
ivec2 _wgpu_findMSB(ivec2 x) { return findMSB(x); }
ivec3 _wgpu_findMSB(ivec3 x) { return findMSB(x); }
ivec4 _wgpu_findMSB(ivec4 x) { return findMSB(x); }
int _wgpu_bitCount(uint x) { return bitCount(int(x)); }
int _wgpu_bitCount(int x) { return bitCount(x); }
ivec2 _wgpu_bitCount(uvec2 x) { return bitCount(ivec2(x)); }
ivec3 _wgpu_bitCount(uvec3 x) { return bitCount(ivec3(x)); }
ivec4 _wgpu_bitCount(uvec4 x) { return bitCount(ivec4(x)); }
ivec2 _wgpu_bitCount(ivec2 x) { return bitCount(x); }
ivec3 _wgpu_bitCount(ivec3 x) { return bitCount(x); }
ivec4 _wgpu_bitCount(ivec4 x) { return bitCount(x); }
bool _wgpu_isnan(float x) { return (floatBitsToUint(x) & 0x7FFFFFFFu) > 0x7F800000u; }
bvec2 _wgpu_isnan(vec2 v) { return bvec2(_wgpu_isnan(v.x), _wgpu_isnan(v.y)); }
bvec3 _wgpu_isnan(vec3 v) { return bvec3(_wgpu_isnan(v.x), _wgpu_isnan(v.y), _wgpu_isnan(v.z)); }
bvec4 _wgpu_isnan(vec4 v) { return bvec4(_wgpu_isnan(v.x), _wgpu_isnan(v.y), _wgpu_isnan(v.z), _wgpu_isnan(v.w)); }
#define findLSB _wgpu_findLSB
#define findMSB _wgpu_findMSB
#define bitCount _wgpu_bitCount
#define isnan _wgpu_isnan
)";
  return compat;
}

bool WGPUShader::compile_stage(int glslang_stage,
                               const char *stage_name,
                               MutableSpan<StringRefNull> sources,
                               wgpu::ShaderModule &r_module,
                               std::string &r_wgsl)
{
  const char *stage_def = "#define GPU_VERTEX_SHADER\n";
  if (glslang_stage == EShLangFragment) {
    stage_def = "#define GPU_FRAGMENT_SHADER\n";
  }
  else if (glslang_stage == EShLangCompute) {
    stage_def = "#define GPU_COMPUTE_SHADER\n";
  }

  std::string patch = build_glsl_patch(stage_def);
  sources[SOURCES_INDEX_VERSION] = patch;
  std::string combined = fmt::to_string(fmt::join(sources, ""));

  /* Work around Naga 24.0.0 SPIR-V switch bug where `default: case N:` merges `case N`
   * into the NEXT case label instead of `default`. Removing the redundant `case N:`
   * immediately following `default:` is 100% semantically identical in GLSL. */
  {
    size_t pos = 0;
    while ((pos = combined.find("default:", pos)) != std::string::npos) {
      size_t p = pos + 8;
      while (p < combined.size() &&
             (combined[p] == ' ' || combined[p] == '\t' || combined[p] == '\r' ||
              combined[p] == '\n'))
      {
        p++;
      }
      if (p + 5 < combined.size() && combined.compare(p, 4, "case") == 0 &&
          (combined[p + 4] == ' ' || combined[p + 4] == '\t'))
      {
        size_t colon = combined.find(':', p + 5);
        size_t nl = combined.find('\n', p + 5);
        if (colon != std::string::npos && (nl == std::string::npos || colon < nl)) {
          combined.erase(p, colon - p + 1);
        }
      }
      pos += 8;
    }
  }

  /* Rewrite sampler uniform references AND function sampler parameters to separate Vulkan GLSL
   * texture + sampler pairs. Vulkan GLSL forbids passing a constructed `sampler2D(tex, smp)` as a
   * function call argument; splitting user-function `sampler*` parameters into `(texture*, sampler)`
   * pairs fixes material node functions (`node_tex_image_*`, `texture_bicubic`, etc.) and overlay
   * helpers uniformly across all shaders. */
  {
    std::unordered_map<std::string, std::string> global_samplers;
    for (const WGPUBindingDesc &bd : wgpu_interface().bindings_) {
      if (bd.kind == WGPUBindingKind::SAMPLER_TEXTURE && !bd.name.empty()) {
        global_samplers[bd.name] = glsl_sampler_ctor_name(bd.image_type);
      }
    }

    enum class TokKind : uint8_t { OTHER, IDENT, PUNCT };
    struct Tok {
      TokKind kind;
      std::string text;
    };

    std::vector<Tok> toks;
    toks.reserve(combined.size() / 4);
    const size_t n = combined.size();
    size_t i = 0;
    bool line_start = true;
    auto is_id_start = [](char c) {
      return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    };
    auto is_id_char = [&](char c) { return is_id_start(c) || (c >= '0' && c <= '9'); };

    while (i < n) {
      char c = combined[i];
      if (c == '/' && i + 1 < n && combined[i + 1] == '/') {
        size_t start = i;
        while (i < n && combined[i] != '\n') {
          i++;
        }
        toks.push_back({TokKind::OTHER, combined.substr(start, i - start)});
        continue;
      }
      if (c == '/' && i + 1 < n && combined[i + 1] == '*') {
        size_t start = i;
        i += 2;
        while (i + 1 < n && !(combined[i] == '*' && combined[i + 1] == '/')) {
          i++;
        }
        if (i + 1 < n) {
          i += 2;
        }
        toks.push_back({TokKind::OTHER, combined.substr(start, i - start)});
        continue;
      }
      if (c == '"') {
        size_t start = i++;
        while (i < n && combined[i] != '"') {
          if (combined[i] == '\\' && i + 1 < n) {
            i++;
          }
          i++;
        }
        if (i < n) {
          i++;
        }
        toks.push_back({TokKind::OTHER, combined.substr(start, i - start)});
        line_start = false;
        continue;
      }
      if (line_start && c == '#') {
        size_t start = i;
        while (i < n) {
          if (combined[i] == '\n') {
            if (i > start && combined[i - 1] == '\\') {
              i++;
              continue;
            }
            break;
          }
          i++;
        }
        toks.push_back({TokKind::OTHER, combined.substr(start, i - start)});
        continue;
      }
      if (c == '\n') {
        toks.push_back({TokKind::OTHER, "\n"});
        i++;
        line_start = true;
        continue;
      }
      if (c == ' ' || c == '\t' || c == '\r') {
        size_t start = i++;
        while (i < n && (combined[i] == ' ' || combined[i] == '\t' || combined[i] == '\r')) {
          i++;
        }
        toks.push_back({TokKind::OTHER, combined.substr(start, i - start)});
        continue;
      }
      line_start = false;
      if (is_id_start(c)) {
        size_t start = i++;
        while (i < n && is_id_char(combined[i])) {
          i++;
        }
        toks.push_back({TokKind::IDENT, combined.substr(start, i - start)});
        continue;
      }
      if (c == '-' && i + 1 < n && combined[i + 1] == '>') {
        toks.push_back({TokKind::PUNCT, "->"});
        i += 2;
        continue;
      }
      toks.push_back({TokKind::PUNCT, std::string(1, c)});
      i++;
    }

    auto next_code = [&](size_t idx) -> size_t {
      size_t k = idx + 1;
      while (k < toks.size() && toks[k].kind == TokKind::OTHER) {
        k++;
      }
      return k;
    };
    auto prev_code = [&](size_t idx) -> size_t {
      if (idx == 0) {
        return toks.size();
      }
      size_t k = idx - 1;
      while (toks[k].kind == TokKind::OTHER) {
        if (k == 0) {
          return toks.size();
        }
        k--;
      }
      return k;
    };

    /* Pass 1: Identify all user functions with sampler* parameters and record their parameter
     * rewrite locations. */
    std::unordered_set<std::string> split_sampler_fns;
    struct ParamRewrite {
      size_t end_idx; /* inclusive index in toks to skip up to */
      std::string replacement;
      std::string param_name; /* empty if unnamed */
      std::string sampler_type;
    };
    std::unordered_map<size_t, ParamRewrite> param_rewrites;

    {
      int brace_depth = 0;
      for (size_t k = 0; k < toks.size(); k++) {
        if (toks[k].kind == TokKind::PUNCT && toks[k].text == "{") {
          brace_depth++;
          continue;
        }
        if (toks[k].kind == TokKind::PUNCT && toks[k].text == "}") {
          brace_depth = std::max(0, brace_depth - 1);
          continue;
        }
        if (brace_depth != 0 || toks[k].kind != TokKind::IDENT) {
          continue;
        }
        /* Look for top-level `fn_name ( ... )` followed by `{` or `;`. */
        size_t lp = next_code(k);
        if (lp >= toks.size() || toks[lp].text != "(") {
          continue;
        }
        /* Find matching `)`. */
        int pdepth = 1;
        size_t rp = lp + 1;
        while (rp < toks.size() && pdepth > 0) {
          if (toks[rp].kind == TokKind::PUNCT) {
            if (toks[rp].text == "(") {
              pdepth++;
            }
            else if (toks[rp].text == ")") {
              pdepth--;
              if (pdepth == 0) {
                break;
              }
            }
          }
          rp++;
        }
        if (rp >= toks.size()) {
          continue;
        }
        size_t after_rp = next_code(rp);
        if (after_rp >= toks.size() ||
            (toks[after_rp].text != "{" && toks[after_rp].text != ";"))
        {
          continue;
        }
        /* Scan parameter list `(lp..rp)` at depth 1 for sampler* parameters. */
        bool has_sampler_param = false;
        int inner_depth = 0;
        for (size_t p = lp + 1; p < rp; p++) {
          if (toks[p].kind == TokKind::PUNCT) {
            if (toks[p].text == "(") {
              inner_depth++;
            }
            else if (toks[p].text == ")") {
              inner_depth--;
            }
            continue;
          }
          if (inner_depth != 0 || toks[p].kind != TokKind::IDENT) {
            continue;
          }
          std::string tex_type, smp_type;
          if (!split_glsl_sampler_type(toks[p].text, tex_type, smp_type)) {
            continue;
          }
          size_t pc = prev_code(p);
          if (pc >= toks.size() ||
              (toks[pc].text != "(" && toks[pc].text != "," && toks[pc].text != "in"))
          {
            continue;
          }
          size_t n1 = next_code(p);
          if (n1 < toks.size() && toks[n1].kind == TokKind::IDENT) {
            size_t n2 = next_code(n1);
            if (n2 < toks.size() && (toks[n2].text == "," || toks[n2].text == ")")) {
              const std::string &pname = toks[n1].text;
              param_rewrites[p] = {n1,
                                   tex_type + " _wgpu_tex_" + pname + ", " + smp_type +
                                       " _wgpu_smp_" + pname,
                                   pname,
                                   toks[p].text};
              has_sampler_param = true;
            }
          }
          else if (n1 < toks.size() && (toks[n1].text == "," || toks[n1].text == ")")) {
            param_rewrites[p] = {p, tex_type + ", " + smp_type, "", toks[p].text};
            has_sampler_param = true;
          }
        }
        if (has_sampler_param) {
          split_sampler_fns.insert(toks[k].text);
        }
      }
    }

    /* Pass 2: Emit rewritten GLSL with split parameter declarations, local sampler scope,
     * and call-site argument splitting for calls to split_sampler_fns. */
    if (!global_samplers.empty() || !param_rewrites.empty()) {
      std::string out;
      out.reserve(combined.size() + 2048);
      int brace_depth = 0;
      std::unordered_map<std::string, std::string> pending_local_samplers;
      std::unordered_map<std::string, std::string> local_samplers;
      std::vector<std::string> call_stack;

      for (size_t k = 0; k < toks.size(); k++) {
        auto pr_it = param_rewrites.find(k);
        if (pr_it != param_rewrites.end()) {
          out.append(pr_it->second.replacement);
          if (!pr_it->second.param_name.empty()) {
            pending_local_samplers[pr_it->second.param_name] = pr_it->second.sampler_type;
          }
          k = pr_it->second.end_idx;
          continue;
        }

        const Tok &t = toks[k];
        if (t.kind == TokKind::OTHER) {
          out.append(t.text);
          continue;
        }
        if (t.kind == TokKind::PUNCT) {
          if (t.text == "{") {
            if (brace_depth == 0) {
              local_samplers = std::move(pending_local_samplers);
              pending_local_samplers.clear();
            }
            brace_depth++;
          }
          else if (t.text == "}") {
            brace_depth = std::max(0, brace_depth - 1);
            if (brace_depth == 0) {
              local_samplers.clear();
            }
          }
          else if (t.text == ";" && brace_depth == 0) {
            pending_local_samplers.clear();
          }
          else if (t.text == "(") {
            size_t pc = prev_code(k);
            if (pc < toks.size() && toks[pc].kind == TokKind::IDENT &&
                toks[pc].text != "if" && toks[pc].text != "while" && toks[pc].text != "for" &&
                toks[pc].text != "switch" && toks[pc].text != "return")
            {
              call_stack.push_back(toks[pc].text);
            }
            else {
              call_stack.push_back("");
            }
          }
          else if (t.text == ")") {
            if (!call_stack.empty()) {
              call_stack.pop_back();
            }
          }
          out.append(t.text);
          continue;
        }

        /* TokKind::IDENT */
        std::string sampler_type;
        auto lit = local_samplers.find(t.text);
        if (lit != local_samplers.end()) {
          sampler_type = lit->second;
        }
        else {
          auto git = global_samplers.find(t.text);
          if (git != global_samplers.end()) {
            sampler_type = git->second;
          }
        }

        size_t pc = prev_code(k);
        const std::string prev_s = (pc < toks.size()) ? toks[pc].text : "";
        const bool skip = (prev_s == "." || prev_s == "->" ||
                           prev_s.find("sampler") != std::string::npos);

        if (!sampler_type.empty() && !skip) {
          size_t nc = next_code(k);
          const std::string next_s = (nc < toks.size()) ? toks[nc].text : "";
          const std::string callee = call_stack.empty() ? "" : call_stack.back();
          if (!callee.empty() && split_sampler_fns.count(callee) &&
              (prev_s == "(" || prev_s == ",") && (next_s == "," || next_s == ")"))
          {
            out.append("_wgpu_tex_");
            out.append(t.text);
            out.append(", _wgpu_smp_");
            out.append(t.text);
          }
          else {
            out.append(sampler_type);
            out.append("(_wgpu_tex_");
            out.append(t.text);
            out.append(", _wgpu_smp_");
            out.append(t.text);
            out.append(")");
          }
        }
        else {
          out.append(t.text);
        }
      }
      combined = std::move(out);
    }
  }

  EShLanguage lang = static_cast<EShLanguage>(glslang_stage);
  glslang::TShader shader(lang);
  const char *src_cstr = combined.c_str();
  const int src_len = int(combined.size());
  shader.setStringsWithLengths(&src_cstr, &src_len, 1);
  shader.setEnvInput(glslang::EShSourceGlsl, lang, glslang::EShClientVulkan, 100);
  shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_1);
  shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_3);

  const TBuiltInResource *resources = GetDefaultResources();
  const EShMessages messages = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules);

  if (!shader.parse(resources, 450, false, messages)) {
    fprintf(stderr,
            "[WebGPU] GLSL parse failed for '%s' (%s):\n%s\n",
            this->name,
            stage_name,
            shader.getInfoLog());
    return false;
  }

  glslang::TProgram program;
  program.addShader(&shader);
  if (!program.link(messages)) {
    fprintf(stderr,
            "[WebGPU] GLSL link failed for '%s' (%s):\n%s\n",
            this->name,
            stage_name,
            program.getInfoLog());
    return false;
  }

  std::vector<uint32_t> spirv;
  glslang::SpvOptions spv_opts = {};
  spv_opts.disableOptimizer = true;
  spv_opts.optimizeSize = false;
  spv_opts.validate = false;
  glslang::GlslangToSpv(*program.getIntermediate(lang), spirv, &spv_opts);

  /* Pre-scan SPIR-V for opcodes known to panic inside naga 24.0.0's SPIR-V frontend
   * (e.g. OpImageTexelPointer=67 from imageAtomic* on storage textures, or OpTypeImage with
   * Dim=Buffer(5)/SubpassData(6)) so we fail gracefully instead of aborting the WASM runtime. */
  {
    const size_t nwords = spirv.size();
    for (size_t wi = 5; wi < nwords;) {
      const uint32_t hdr = spirv[wi];
      const uint32_t wcount = hdr >> 16;
      const uint32_t op = hdr & 0xFFFFu;
      if (wcount == 0 || wi + wcount > nwords) {
        break;
      }
      if (op == 67u /* OpImageTexelPointer */) {
        fprintf(stderr,
                "[WebGPU] Skipping Naga for '%s' (%s): unsupported SPIR-V OpImageTexelPointer (imageAtomic*)\n",
                this->name,
                stage_name);
        return false;
      }
      if (op == 25u /* OpTypeImage */ && wcount >= 4) {
        const uint32_t dim = spirv[wi + 3];
        if (dim == 5u /* Buffer */ || dim == 6u /* SubpassData */) {
          fprintf(stderr,
                  "[WebGPU] Skipping Naga for '%s' (%s): unsupported SPIR-V OpTypeImage Dim=%u\n",
                  this->name,
                  stage_name,
                  dim);
          return false;
        }
      }
      wi += wcount;
    }
  }

  char *wgsl_cstr = nullptr;
  char *err_cstr = nullptr;
  int rc = naga_spv_to_wgsl(spirv.data(), spirv.size(), &wgsl_cstr, &err_cstr);
  if (rc != 0 || wgsl_cstr == nullptr) {
    fprintf(stderr,
            "[WebGPU] Naga SPIR-V->WGSL failed for '%s' (%s): %s\n",
            this->name,
            stage_name,
            err_cstr ? err_cstr : "unknown error");
    if (err_cstr) {
      naga_free_str(err_cstr);
    }
    return false;
  }

  r_wgsl = "diagnostic(off, derivative_uniformity);\n";
  r_wgsl.append(wgsl_cstr);
  naga_free_str(wgsl_cstr);

  /* WGSL forbids NaN/Inf in const-eval expressions like bitcast<f32>(0x7fc00000u). */
  auto replace_all = [](std::string &s, const char *from, const char *to) {
    const size_t flen = strlen(from);
    const size_t tlen = strlen(to);
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
      s.replace(pos, flen, to);
      pos += tlen;
    }
  };
  replace_all(r_wgsl, "bitcast<f32>(2143289344u)", "0.0f");
  replace_all(r_wgsl, "bitcast<f32>(2139095040u)", "3.402823e+38f");
  replace_all(r_wgsl, "bitcast<f32>(4286578688u)", "-3.402823e+38f");
  replace_all(r_wgsl, "340282350000000000000000000000000000000f", "3.4028234e+38f");

  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return false;
  }

  wgpu::ShaderSourceWGSL wgsl_desc = {};
  wgsl_desc.code = r_wgsl.c_str();
  wgpu::ShaderModuleDescriptor sm_desc = {};
  std::string label = std::string(this->name) + "_" + stage_name;
  sm_desc.label = label.c_str();
  sm_desc.nextInChain = &wgsl_desc;
  r_module = ctx->device().CreateShaderModule(&sm_desc);
  if (!r_module) {
    fprintf(stderr, "[WebGPU] CreateShaderModule failed for '%s' (%s)\n", this->name, stage_name);
    return false;
  }
  return true;
}

void WGPUShader::vertex_shader_from_glsl(const ShaderCreateInfo & /*info*/,
                                         MutableSpan<StringRefNull> sources)
{
  vert_ok_ = compile_stage(EShLangVertex, "vertex", sources, vert_module_, vert_wgsl_);
}

void WGPUShader::geometry_shader_from_glsl(const ShaderCreateInfo & /*info*/,
                                           MutableSpan<StringRefNull> /*sources*/)
{
  /* Geometry shaders are not supported in WebGPU. */
}

void WGPUShader::fragment_shader_from_glsl(const ShaderCreateInfo & /*info*/,
                                           MutableSpan<StringRefNull> sources)
{
  frag_ok_ = compile_stage(EShLangFragment, "fragment", sources, frag_module_, frag_wgsl_);
}

void WGPUShader::compute_shader_from_glsl(const ShaderCreateInfo & /*info*/,
                                          MutableSpan<StringRefNull> sources)
{
  comp_ok_ = compile_stage(EShLangCompute, "compute", sources, comp_module_, comp_wgsl_);
}

static wgpu::TextureViewDimension to_wgpu_view_dim(ImageType type)
{
  switch (type) {
    case ImageType::Float1D:
    case ImageType::Int1D:
    case ImageType::Uint1D:
      return wgpu::TextureViewDimension::e1D;
    case ImageType::Float2DArray:
    case ImageType::Int2DArray:
    case ImageType::Uint2DArray:
    case ImageType::Shadow2DArray:
    case ImageType::Depth2DArray:
    case ImageType::AtomicInt2DArray:
    case ImageType::AtomicUint2DArray:
    case ImageType::Float1DArray:
    case ImageType::Int1DArray:
    case ImageType::Uint1DArray:
      return wgpu::TextureViewDimension::e2DArray;
    case ImageType::Float3D:
    case ImageType::Int3D:
    case ImageType::Uint3D:
    case ImageType::AtomicInt3D:
    case ImageType::AtomicUint3D:
      return wgpu::TextureViewDimension::e3D;
    case ImageType::FloatCube:
    case ImageType::IntCube:
    case ImageType::UintCube:
    case ImageType::ShadowCube:
    case ImageType::DepthCube:
      return wgpu::TextureViewDimension::Cube;
    case ImageType::FloatCubeArray:
    case ImageType::IntCubeArray:
    case ImageType::UintCubeArray:
    case ImageType::ShadowCubeArray:
    case ImageType::DepthCubeArray:
      return wgpu::TextureViewDimension::CubeArray;
    default:
      return wgpu::TextureViewDimension::e2D;
  }
}

static wgpu::TextureSampleType to_wgpu_sample_type(ImageType type)
{
  if (image_type_is_shadow(type)) {
    return wgpu::TextureSampleType::Depth;
  }
  if (image_type_is_depth(type)) {
    return wgpu::TextureSampleType::UnfilterableFloat;
  }
  switch (type) {
    case ImageType::IntBuffer:
    case ImageType::Int1D:
    case ImageType::Int1DArray:
    case ImageType::Int2D:
    case ImageType::Int2DArray:
    case ImageType::Int3D:
    case ImageType::IntCube:
    case ImageType::IntCubeArray:
    case ImageType::AtomicInt2D:
    case ImageType::AtomicInt2DArray:
    case ImageType::AtomicInt3D:
      return wgpu::TextureSampleType::Sint;
    case ImageType::UintBuffer:
    case ImageType::Uint1D:
    case ImageType::Uint1DArray:
    case ImageType::Uint2D:
    case ImageType::Uint2DArray:
    case ImageType::Uint3D:
    case ImageType::UintCube:
    case ImageType::UintCubeArray:
    case ImageType::AtomicUint2D:
    case ImageType::AtomicUint2DArray:
    case ImageType::AtomicUint3D:
      return wgpu::TextureSampleType::Uint;
    default:
      return wgpu::TextureSampleType::Float;
  }
}

bool WGPUShader::finalize(const ShaderCreateInfo * /*info*/)
{
  if (is_compute_) {
    is_valid_ = comp_ok_ && bool(comp_module_);
  }
  else {
    is_valid_ = vert_ok_ && frag_ok_ && bool(vert_module_) && bool(frag_module_);
  }

  if (!is_valid_) {
    fprintf(stderr,
            "[WebGPU] Warning: shader '%s' failed to compile; keeping inert stub to avoid null-shader crash.\n",
            this->name);
    return true;
  }

  WGPUContext *ctx = WGPUContext::get();
  if (!ctx || !ctx->device()) {
    return false;
  }

  const WGPUShaderInterface &iface = wgpu_interface();
  const wgpu::ShaderStage default_vis = is_compute_ ?
                                            wgpu::ShaderStage::Compute :
                                            (wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment);

  std::vector<wgpu::BindGroupLayoutEntry> entries;
  entries.reserve(iface.bindings_.size());

  for (const WGPUBindingDesc &bd : iface.bindings_) {
    wgpu::BindGroupLayoutEntry e = {};
    e.binding = bd.wgpu_binding;
    e.visibility = default_vis;

    switch (bd.kind) {
      case WGPUBindingKind::PUSH_CONSTANTS:
      case WGPUBindingKind::UNIFORM_BUFFER:
        e.buffer.type = wgpu::BufferBindingType::Uniform;
        break;
      case WGPUBindingKind::STORAGE_BUFFER:
        if (bd.read_only) {
          e.buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;
        }
        else {
          e.buffer.type = wgpu::BufferBindingType::Storage;
          /* WebGPU forbids read-write storage buffers in the vertex stage. */
          e.visibility = is_compute_ ? wgpu::ShaderStage::Compute : wgpu::ShaderStage::Fragment;
        }
        break;
      case WGPUBindingKind::SAMPLER_TEXTURE:
        e.texture.sampleType = to_wgpu_sample_type(bd.image_type);
        e.texture.viewDimension = to_wgpu_view_dim(bd.image_type);
        e.texture.multisampled = false;
        break;
      case WGPUBindingKind::SAMPLER_STATE: {
        const wgpu::TextureSampleType st = to_wgpu_sample_type(bd.image_type);
        if (st == wgpu::TextureSampleType::Depth) {
          e.sampler.type = wgpu::SamplerBindingType::Comparison;
        }
        else if (st == wgpu::TextureSampleType::Float) {
          e.sampler.type = wgpu::SamplerBindingType::Filtering;
        }
        else {
          e.sampler.type = wgpu::SamplerBindingType::NonFiltering;
        }
        break;
      }
      case WGPUBindingKind::STORAGE_IMAGE: {
        e.visibility = is_compute_ ? wgpu::ShaderStage::Compute : wgpu::ShaderStage::Fragment;
        const wgpu::TextureFormat sfmt = to_wgpu_storage_texture_format(bd.image_format);
        e.storageTexture.format = sfmt;
        e.storageTexture.viewDimension = to_wgpu_view_dim(bd.image_type);
        if (flag_is_set(bd.qualifiers, Qualifier::read) &&
            flag_is_set(bd.qualifiers, Qualifier::write))
        {
          e.storageTexture.access = wgpu_format_supports_read_write_storage(sfmt) ?
                                        wgpu::StorageTextureAccess::ReadWrite :
                                        wgpu::StorageTextureAccess::WriteOnly;
        }
        else if (flag_is_set(bd.qualifiers, Qualifier::read)) {
          e.storageTexture.access = wgpu::StorageTextureAccess::ReadOnly;
        }
        else {
          e.storageTexture.access = wgpu::StorageTextureAccess::WriteOnly;
        }
        break;
      }
    }
    entries.push_back(e);
  }

  wgpu::BindGroupLayoutDescriptor bgl_desc = {};
  bgl_desc.label = this->name;
  bgl_desc.entryCount = entries.size();
  bgl_desc.entries = entries.empty() ? nullptr : entries.data();
  bind_group_layout_ = ctx->device().CreateBindGroupLayout(&bgl_desc);

  wgpu::PipelineLayoutDescriptor pl_desc = {};
  pl_desc.label = this->name;
  pl_desc.bindGroupLayoutCount = 1;
  pl_desc.bindGroupLayouts = &bind_group_layout_;
  pipeline_layout_ = ctx->device().CreatePipelineLayout(&pl_desc);

  return bool(bind_group_layout_) && bool(pipeline_layout_);
}

void WGPUShader::warm_cache(int /*limit*/) {}

void WGPUShader::bind(const SpecializationConstants *constants_state)
{
  if (constants_state) {
    active_constants_ = *constants_state;
    has_active_constants_ = true;
  }
  else {
    has_active_constants_ = false;
  }
}

void WGPUShader::unbind() {}

static void write_push_const_bytes(std::vector<uint8_t> &buf,
                                   const WGPUPushConstField &field,
                                   int comp_len,
                                   int array_size,
                                   const void *data)
{
  const uint8_t *src = static_cast<const uint8_t *>(data);
  if (field.type == Type::float3x3_t) {
    /* Blender passes 9 packed floats per mat3; std140 uses 3 columns of vec4 (16-byte stride). */
    const int count = (array_size > 0) ? array_size : 1;
    for (int i = 0; i < count; i++) {
      const uint32_t base = field.offset + uint32_t(i) * field.array_stride;
      for (int col = 0; col < 3; col++) {
        if (base + col * 16 + 12 <= buf.size()) {
          memcpy(buf.data() + base + col * 16, src + (i * 9 + col * 3) * 4, 12);
        }
      }
    }
    return;
  }

  const uint32_t elem_bytes = uint32_t(comp_len) * 4u;
  if (field.array_size > 0) {
    const int count = (array_size > 0) ? array_size : 1;
    for (int i = 0; i < count; i++) {
      const uint32_t dst_off = field.offset + uint32_t(i) * field.array_stride;
      if (dst_off + elem_bytes <= buf.size()) {
        memcpy(buf.data() + dst_off, src + uint32_t(i) * elem_bytes, elem_bytes);
      }
    }
  }
  else {
    const uint32_t copy_len = (elem_bytes <= field.size) ? elem_bytes : field.size;
    if (field.offset + copy_len <= buf.size()) {
      memcpy(buf.data() + field.offset, src, copy_len);
    }
  }
}

void WGPUShader::uniform_float(int location, int comp_len, int array_size, const float *data)
{
  if (!data || push_const_data_.empty()) {
    return;
  }
  const WGPUPushConstField *field = wgpu_interface().push_const_find(location);
  if (!field) {
    return;
  }
  write_push_const_bytes(push_const_data_, *field, comp_len, array_size, data);
}

void WGPUShader::uniform_int(int location, int comp_len, int array_size, const int *data)
{
  if (!data || push_const_data_.empty()) {
    return;
  }
  const WGPUPushConstField *field = wgpu_interface().push_const_find(location);
  if (!field) {
    return;
  }
  write_push_const_bytes(push_const_data_, *field, comp_len, array_size, data);
}

std::string WGPUShader::resources_declare(const ShaderCreateInfo &info) const
{
  const WGPUShaderInterface &iface = wgpu_interface();
  std::stringstream ss;

  /* Specialization Constants (emitted as plain const because Naga's WGSL backend
   * does not yet support SPIR-V SpecId pipeline constants). */
  for (const SpecializationConstant &sc : info.specialization_constants_) {
    ss << "const ";
    switch (sc.type) {
      case Type::int_t:
        ss << "int " << sc.name << " = " << std::to_string(sc.value.i) << ";\n";
        break;
      case Type::uint_t:
        ss << "uint " << sc.name << " = " << std::to_string(sc.value.u) << "u;\n";
        break;
      case Type::bool_t:
        ss << "bool " << sc.name << " = " << (sc.value.u ? "true" : "false") << ";\n";
        break;
      case Type::float_t:
        ss << "uint " << sc.name << "_uint = " << std::to_string(sc.value.u) << "u;\n";
        ss << "#define " << sc.name << " uintBitsToFloat(" << sc.name << "_uint)\n";
        break;
      default:
        break;
    }
  }

  /* Compilation Constants. */
  for (const CompilationConstant &cc : info.compilation_constants_) {
    ss << "const ";
    switch (cc.type) {
      case Type::int_t:
        ss << "int " << cc.name << " = " << std::to_string(cc.value.i) << ";\n";
        break;
      case Type::uint_t:
        ss << "uint " << cc.name << " = " << std::to_string(cc.value.u) << "u;\n";
        break;
      case Type::bool_t:
        ss << "bool " << cc.name << " = " << (cc.value.u ? "true" : "false") << ";\n";
        break;
      default:
        break;
    }
  }

  /* Shared variables (compute). */
  {
    StringRefNull active_info = "";
    for (const ShaderCreateInfo::SharedVariable &sv : info.shared_variables_) {
      if (assign_if_different(active_info, sv.info_name)) {
        ss << "\n#define CREATE_INFO_RES_SHARED_VARS_" << sv.info_name << " \\\n";
      }
      ss << "shared " << to_glsl_type(sv.type) << " " << sv.name << "; \\\n";
    }
    ss << "\n";
  }

  /* Pass, batch, geometry resources. */
  print_resource_macro_group(ss, iface, info.pass_resources_, "PASS");
  print_resource_macro_group(ss, iface, info.batch_resources_, "BATCH");
  print_resource_macro_group(ss, iface, info.geometry_resources_, "GEOMETRY");

  /* Declare all separate texture + sampler pairs at global scope so helper headers (such as
   * workbench_curvature.bsl.hh) always see _wgpu_tex_* and _wgpu_smp_* in every stage. */
  auto emit_global_samplers = [&](Span<ShaderCreateInfo::Resource> resources) {
    for (const ShaderCreateInfo::Resource &res : resources) {
      if (res.bind_type == ShaderCreateInfo::Resource::BindType::SAMPLER) {
        int32_t tex_b = iface.find_binding(WGPUBindingKind::SAMPLER_TEXTURE, res.slot);
        int32_t smp_b = iface.find_binding(WGPUBindingKind::SAMPLER_STATE, res.slot);
        ss << "layout(set = 0, binding = " << tex_b << ") uniform "
           << glsl_texture_type_name(res.sampler.type) << " _wgpu_tex_" << res.sampler.name
           << ";\n"
           << "layout(set = 0, binding = " << smp_b << ") uniform "
           << (image_type_is_shadow(res.sampler.type) ? "samplerShadow" : "sampler")
           << " _wgpu_smp_" << res.sampler.name << ";\n";
      }
    }
  };
  emit_global_samplers(info.pass_resources_);
  emit_global_samplers(info.batch_resources_);
  emit_global_samplers(info.geometry_resources_);

  /* Push constants packed into std140 UBO at push_const_binding_. */
  if (iface.push_const_binding_ >= 0 && !info.push_constants_.is_empty()) {
    ss << "layout(set = 0, binding = " << iface.push_const_binding_
       << ", std140) uniform _wgpu_push_constants_block {\n";
    for (const ShaderCreateInfo::PushConst &pc : info.push_constants_) {
      ss << "  " << to_glsl_type(pc.type) << " " << pc.name;
      if (pc.array_size > 0) {
        ss << "[" << pc.array_size << "]";
      }
      ss << ";\n";
    }
    ss << "};\n";
  }

  ss << "vec2 _wgpu_coord_f2_; ivec2 _wgpu_coord_i2_; uvec2 _wgpu_coord_u2_;\n";
  ss << "vec3 _wgpu_coord_f3_; ivec3 _wgpu_coord_i3_; uvec3 _wgpu_coord_u3_;\n";
  ss << "\n";
  return ss.str();
}

std::string WGPUShader::vertex_interface_declare(const ShaderCreateInfo &info) const
{
  std::stringstream ss;
  std::string pre_main;
  std::string post_main;

  bool uses_clip_distances = flag_is_set(info.builtins_combined(), BuiltinBits::CLIP_DISTANCES);

  for (const ShaderCreateInfo::VertIn &attr : info.vertex_inputs_) {
    ss << "layout(location = " << attr.index << ") in " << to_glsl_type(attr.type) << " "
       << attr.name << ";\n";
  }

  int location = 0;
  for (const StageInterfaceInfo *iface : info.vertex_out_interfaces_) {
    print_interface(ss, "out", *iface, location, post_main);
  }

  if (uses_clip_distances) {
    ss << "layout(location=" << location << ") out float wgpu_ClipDistance[6];\n";
    pre_main += "#define gl_ClipDistance wgpu_ClipDistance\n";
    location += 6;
  }

  if (flag_is_set(info.builtins_combined(), BuiltinBits::LAYER)) {
    ss << "int gpu_Layer;\n";
  }
  if (flag_is_set(info.builtins_combined(), BuiltinBits::VIEWPORT_INDEX)) {
    ss << "int gpu_ViewportIndex;\n";
  }

  /* Match Metal's OpenGL-compatible coordinate convention on WebGPU:
   * - Flip clip-space Y so texture row 0 corresponds to OpenGL bottom (y=0).
   * - Remap clip-space Z from [-1, +1] to [0, 1].
   */
  post_main += "  gl_Position.y = -gl_Position.y;\n";
  post_main += "  gl_Position.z = (gl_Position.z + gl_Position.w) * 0.5;\n";

  ss << main_function_wrapper(pre_main, post_main);
  return ss.str();
}

std::string WGPUShader::fragment_interface_declare(const ShaderCreateInfo &info) const
{
  std::stringstream ss;
  std::string pre_main;

  bool uses_clip_distances = flag_is_set(info.builtins_combined(), BuiltinBits::CLIP_DISTANCES);
  if (uses_clip_distances) {
    pre_main += "  for (int i = 0; i < 6; i++) {\n";
    pre_main += "    if (wgpu_ClipDistance[i] < 0.0) { discard; }\n";
    pre_main += "  }\n";
  }

  int location = 0;
  for (const StageInterfaceInfo *iface : info.vertex_out_interfaces_) {
    print_interface(ss, "in", *iface, location, pre_main);
  }
  if (uses_clip_distances) {
    ss << "layout(location=" << location << ") in float wgpu_ClipDistance[6];\n";
    location += 6;
  }

  if (flag_is_set(info.builtins_combined(), BuiltinBits::LAYER)) {
    ss << "const int gpu_Layer = 0;\n";
  }
  if (flag_is_set(info.builtins_combined(), BuiltinBits::VIEWPORT_INDEX)) {
    ss << "const int gpu_ViewportIndex = 0;\n";
  }

  if (info.early_fragment_test_) {
    ss << "layout(early_fragment_tests) in;\n";
  }

  /* Subpass inputs emulated via texture + texelFetch. */
  const WGPUShaderInterface &iface = wgpu_interface();
  for (const ShaderCreateInfo::SubpassIn &input : info.subpass_inputs_) {
    std::string img_name = "gpu_subpass_img_" + std::to_string(input.index);
    ss << to_glsl_type(input.type) << " " << input.name << ";\n";
    int32_t tex_b = iface.find_binding(WGPUBindingKind::SAMPLER_TEXTURE, input.index);
    int32_t smp_b = iface.find_binding(WGPUBindingKind::SAMPLER_STATE, input.index);
    ss << "layout(set = 0, binding = " << tex_b << ") uniform "
       << glsl_texture_type_name(input.img_type) << " _wgpu_tex_" << img_name << ";\n";
    ss << "layout(set = 0, binding = " << smp_b << ") uniform sampler _wgpu_smp_" << img_name
       << ";\n";
    ss << "#define " << img_name << " " << glsl_sampler_ctor_name(input.img_type) << "(_wgpu_tex_"
       << img_name << ", _wgpu_smp_" << img_name << ")\n";

    char swizzle[5] = "xyzw";
    swizzle[to_component_count(input.type)] = '\0';
    bool is_layered = ELEM(
        input.img_type, ImageType::Uint2DArray, ImageType::Int2DArray, ImageType::Float2DArray);
    std::string co = is_layered ? "ivec3(gl_FragCoord.xy, 0)" : "ivec2(gl_FragCoord.xy)";
    pre_main += "  " + std::string(input.name) + " = texelFetch(" + img_name + ", " + co + ", 0)." +
                swizzle + ";\n";
  }

  std::string post_main;
  for (const ShaderCreateInfo::FragOut &output : info.fragment_outputs_) {
    if (output.blend == DualBlend::SRC_1) {
      /* Standard WebGPU does not enable dual-source blending; emit SRC_1 as a local global so
       * shaders like eevee_forward_resolve compile cleanly without overlapping location 0. */
      ss << to_glsl_type(output.type) << " " << output.name << ";\n";
    }
    else if (ELEM(output.type,
                  Type::float_t,
                  Type::float2_t,
                  Type::float3_t,
                  Type::int_t,
                  Type::int2_t,
                  Type::int3_t,
                  Type::uint_t,
                  Type::uint2_t,
                  Type::uint3_t))
    {
      /* WebGPU requires fragment output component count >= target format component count (extra
       * components are ignored). Widening 1/2/3-component outputs to 4 components keeps pipelines
       * valid when 1- or 2-channel storage textures (e.g. UNORM_16_16) are promoted to RGBA16F. */
      const std::string out_var = "_wgpu_frag_out_" + std::to_string(output.index);
      const char *wide_type = "vec4";
      std::string init_expr;
      switch (output.type) {
        case Type::float_t:
          wide_type = "vec4";
          init_expr = "vec4(" + std::string(output.name) + ", 0.0, 0.0, 1.0)";
          break;
        case Type::float2_t:
          wide_type = "vec4";
          init_expr = "vec4(" + std::string(output.name) + ", 0.0, 1.0)";
          break;
        case Type::float3_t:
          wide_type = "vec4";
          init_expr = "vec4(" + std::string(output.name) + ", 1.0)";
          break;
        case Type::int_t:
          wide_type = "ivec4";
          init_expr = "ivec4(" + std::string(output.name) + ", 0, 0, 1)";
          break;
        case Type::int2_t:
          wide_type = "ivec4";
          init_expr = "ivec4(" + std::string(output.name) + ", 0, 1)";
          break;
        case Type::int3_t:
          wide_type = "ivec4";
          init_expr = "ivec4(" + std::string(output.name) + ", 1)";
          break;
        case Type::uint_t:
          wide_type = "uvec4";
          init_expr = "uvec4(" + std::string(output.name) + ", 0u, 0u, 1u)";
          break;
        case Type::uint2_t:
          wide_type = "uvec4";
          init_expr = "uvec4(" + std::string(output.name) + ", 0u, 1u)";
          break;
        case Type::uint3_t:
          wide_type = "uvec4";
          init_expr = "uvec4(" + std::string(output.name) + ", 1u)";
          break;
        default:
          break;
      }
      ss << to_glsl_type(output.type) << " " << output.name << ";\n";
      ss << "layout(location = " << output.index << ") out " << wide_type << " " << out_var
         << ";\n";
      post_main += "  " + out_var + " = " + init_expr + ";\n";
    }
    else {
      ss << "layout(location = " << output.index << ") out " << to_glsl_type(output.type) << " "
         << output.name << ";\n";
    }
  }
  ss << "\n";

  if (!pre_main.empty() || !post_main.empty()) {
    ss << main_function_wrapper(pre_main, post_main);
  }
  return ss.str();
}

std::string WGPUShader::geometry_interface_declare(const ShaderCreateInfo & /*info*/) const
{
  return "";
}

std::string WGPUShader::geometry_layout_declare(const ShaderCreateInfo & /*info*/) const
{
  return "";
}

std::string WGPUShader::compute_layout_declare(const ShaderCreateInfo &info) const
{
  std::stringstream ss;
  ss << "\nlayout(";
  ss << "local_size_x = " << info.compute_layout_.local_size_x;
  ss << ", local_size_y = " << info.compute_layout_.local_size_y;
  ss << ", local_size_z = " << info.compute_layout_.local_size_z;
  ss << ") in;\n";
  return ss.str();
}

wgpu::RenderPipeline WGPUShader::get_or_create_render_pipeline(WGPUContext &ctx,
                                                               const WGPUPipelineKey &key)
{
  auto it = render_pipelines_.find(key);
  if (it != render_pipelines_.end()) {
    return it->second;
  }

  if (!is_valid_ || !vert_module_ || !frag_module_ || !pipeline_layout_) {
    return nullptr;
  }

  GPUState st = {};
  st.data = key.state_data;

  std::vector<wgpu::VertexBufferLayout> vb_layouts(key.vb_count);
  std::vector<std::vector<wgpu::VertexAttribute>> vb_attrs(key.vb_count);
  for (uint32_t i = 0; i < key.vb_count; i++) {
    vb_attrs[i].resize(key.vbs[i].attr_count);
    for (uint32_t j = 0; j < key.vbs[i].attr_count; j++) {
      vb_attrs[i][j].shaderLocation = key.vbs[i].attrs[j].shader_location;
      vb_attrs[i][j].offset = key.vbs[i].attrs[j].offset;
      vb_attrs[i][j].format = key.vbs[i].attrs[j].format;
    }
    vb_layouts[i].arrayStride = key.vbs[i].array_stride;
    vb_layouts[i].stepMode = key.vbs[i].step_mode;
    vb_layouts[i].attributeCount = vb_attrs[i].size();
    vb_layouts[i].attributes = vb_attrs[i].empty() ? nullptr : vb_attrs[i].data();
  }

  wgpu::RenderPipelineDescriptor desc = {};
  desc.label = this->name;
  desc.layout = pipeline_layout_;

  desc.vertex.module = vert_module_;
  desc.vertex.entryPoint = "main";
  desc.vertex.bufferCount = vb_layouts.size();
  desc.vertex.buffers = vb_layouts.empty() ? nullptr : vb_layouts.data();

  desc.primitive.topology = key.topology;
  desc.primitive.stripIndexFormat = key.strip_index_format;
  /* Because we flip gl_Position.y = -gl_Position.y, face winding is inverted (same as Metal). */
  desc.primitive.frontFace = st.invert_facing ? wgpu::FrontFace::CCW : wgpu::FrontFace::CW;
  desc.primitive.cullMode = to_wgpu_cull_mode(static_cast<GPUFaceCullTest>(st.culling_test));

  wgpu::DepthStencilState ds = {};
  if (key.depth_format != wgpu::TextureFormat::Undefined) {
    ds.format = key.depth_format;
    ds.depthWriteEnabled = (st.write_mask & GPU_WRITE_DEPTH) ? wgpu::OptionalBool::True :
                                                               wgpu::OptionalBool::False;
    ds.depthCompare = to_wgpu_depth_compare(static_cast<GPUDepthTest>(st.depth_test));
    if (wgpu_format_has_stencil(key.depth_format)) {
      const GPUStencilTest st_test = static_cast<GPUStencilTest>(st.stencil_test);
      const GPUStencilOp st_op = static_cast<GPUStencilOp>(st.stencil_op);
      if (st_test != GPU_STENCIL_NONE || st_op != GPU_STENCIL_OP_NONE) {
        fill_wgpu_stencil_faces(st_test, st_op, ds.stencilFront, ds.stencilBack);
        ds.stencilReadMask = uint32_t(key.stencil_compare_mask);
        ds.stencilWriteMask = (st.write_mask & GPU_WRITE_STENCIL) ?
                                  uint32_t(key.stencil_write_mask) :
                                  0u;
      }
      else {
        ds.stencilReadMask = 0xFFu;
        ds.stencilWriteMask = 0u;
      }
    }
    desc.depthStencil = &ds;
  }

  std::array<wgpu::ColorTargetState, 8> color_targets = {};
  std::array<wgpu::BlendState, 8> blend_states = {};
  wgpu::ColorWriteMask write_mask = wgpu::ColorWriteMask::None;
  if (st.write_mask & GPU_WRITE_RED) {
    write_mask |= wgpu::ColorWriteMask::Red;
  }
  if (st.write_mask & GPU_WRITE_GREEN) {
    write_mask |= wgpu::ColorWriteMask::Green;
  }
  if (st.write_mask & GPU_WRITE_BLUE) {
    write_mask |= wgpu::ColorWriteMask::Blue;
  }
  if (st.write_mask & GPU_WRITE_ALPHA) {
    write_mask |= wgpu::ColorWriteMask::Alpha;
  }

  wgpu::BlendState bs = {};
  const bool use_blend = to_wgpu_blend_state(static_cast<GPUBlend>(st.blend), bs);
  for (uint32_t i = 0; i < key.color_count; i++) {
    color_targets[i].format = key.color_formats[i];
    if (key.color_formats[i] == wgpu::TextureFormat::Undefined ||
        (frag_output_mask_ & (1u << i)) == 0)
    {
      color_targets[i].writeMask = wgpu::ColorWriteMask::None;
      continue;
    }
    color_targets[i].writeMask = write_mask;
    /* Only float/unorm formats can be blended in WebGPU (not integer formats). */
    const bool is_int_fmt = (key.color_formats[i] == wgpu::TextureFormat::R8Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::R8Uint ||
                             key.color_formats[i] == wgpu::TextureFormat::R16Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::R16Uint ||
                             key.color_formats[i] == wgpu::TextureFormat::R32Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::R32Uint ||
                             key.color_formats[i] == wgpu::TextureFormat::RG8Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::RG8Uint ||
                             key.color_formats[i] == wgpu::TextureFormat::RG16Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::RG16Uint ||
                             key.color_formats[i] == wgpu::TextureFormat::RG32Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::RG32Uint ||
                             key.color_formats[i] == wgpu::TextureFormat::RGBA8Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::RGBA8Uint ||
                             key.color_formats[i] == wgpu::TextureFormat::RGBA16Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::RGBA16Uint ||
                             key.color_formats[i] == wgpu::TextureFormat::RGBA32Sint ||
                             key.color_formats[i] == wgpu::TextureFormat::RGBA32Uint);
    if (use_blend && !is_int_fmt) {
      blend_states[i] = bs;
      color_targets[i].blend = &blend_states[i];
    }
  }

  wgpu::FragmentState frag = {};
  frag.module = frag_module_;
  frag.entryPoint = "main";
  frag.targetCount = key.color_count;
  frag.targets = key.color_count > 0 ? color_targets.data() : nullptr;
  desc.fragment = &frag;

  desc.multisample.count = 1;
  desc.multisample.mask = 0xFFFFFFFFu;

  wgpu::RenderPipeline pipeline = ctx.device().CreateRenderPipeline(&desc);
  render_pipelines_[key] = pipeline;
  return pipeline;
}

wgpu::ComputePipeline WGPUShader::get_or_create_compute_pipeline(WGPUContext &ctx)
{
  if (compute_pipeline_) {
    return compute_pipeline_;
  }
  if (!is_valid_ || !comp_module_ || !pipeline_layout_) {
    return nullptr;
  }

  wgpu::ComputePipelineDescriptor desc = {};
  desc.label = this->name;
  desc.layout = pipeline_layout_;
  desc.compute.module = comp_module_;
  desc.compute.entryPoint = "main";
  compute_pipeline_ = ctx.device().CreateComputePipeline(&desc);
  return compute_pipeline_;
}

wgpu::BindGroup WGPUShader::create_bind_group(WGPUContext &ctx)
{
  if (!bind_group_layout_) {
    return nullptr;
  }

  const WGPUShaderInterface &iface = wgpu_interface();
  WGPUStateManager &state = ctx.wgpu_state_manager();

  std::vector<wgpu::BindGroupEntry> entries;
  entries.reserve(iface.bindings_.size());
  std::vector<wgpu::Buffer> temp_buffers;

  /* Track underlying wgpu::Texture handles bound as storage images in this bind group so we never
   * bind the exact same texture as a sampled texture in the same synchronization scope (which
   * WebGPU rejects with a usage conflict). */
  std::unordered_set<const void *> storage_bound_textures;
  for (const WGPUBindingDesc &bd : iface.bindings_) {
    if (bd.kind == WGPUBindingKind::STORAGE_IMAGE && bd.blender_slot >= 0 &&
        bd.blender_slot < GPU_MAX_IMAGE)
    {
      WGPUTexture *tex = state.images[bd.blender_slot];
      const wgpu::TextureFormat expected_fmt = to_wgpu_storage_texture_format(bd.image_format);
      const wgpu::TextureViewDimension expected_dim = to_wgpu_view_dim(bd.image_type);
      if (tex && tex->wgpu_texture() && tex->wgpu_format() == expected_fmt &&
          tex->wgpu_view_dim() == expected_dim && tex->has_storage_binding())
      {
        storage_bound_textures.insert(tex->wgpu_texture().Get());
      }
    }
  }

  /* Track writable SSBO buffers in this bind group so if a read-only SSBO slot aliases the exact
   * same wgpu::Buffer (e.g. Lights_culled bound to both light_buf and light_buf_write), we make a
   * GPU-side shadow copy for the read-only slot to satisfy WebGPU's non-aliasing rule. */
  std::unordered_set<const void *> writable_ssbo_buffers;
  for (const WGPUBindingDesc &bd : iface.bindings_) {
    if (bd.kind == WGPUBindingKind::STORAGE_BUFFER && !bd.read_only && bd.blender_slot >= 0 &&
        bd.blender_slot < int32_t(WGPU_MAX_SSBO_SLOTS))
    {
      const WGPUBufferBinding &b = state.ssbos[bd.blender_slot];
      if (b.buffer) {
        writable_ssbo_buffers.insert(b.buffer.Get());
      }
    }
  }

  for (const WGPUBindingDesc &bd : iface.bindings_) {
    wgpu::BindGroupEntry e = {};
    e.binding = bd.wgpu_binding;

    switch (bd.kind) {
      case WGPUBindingKind::PUSH_CONSTANTS: {
        WGPUBufferBinding slice = ctx.alloc_push_constants(push_const_data_.data(),
                                                           push_const_data_.size());
        e.buffer = slice.buffer;
        e.offset = slice.offset;
        e.size = slice.size;
        break;
      }
      case WGPUBindingKind::UNIFORM_BUFFER: {
        const WGPUBufferBinding &b = (bd.blender_slot >= 0 &&
                                      bd.blender_slot < int32_t(WGPU_MAX_UBO_SLOTS)) ?
                                         state.ubos[bd.blender_slot] :
                                         WGPUBufferBinding{};
        if (b.buffer) {
          e.buffer = b.buffer;
          e.offset = b.offset;
          e.size = b.size;
        }
        else {
          e.buffer = ctx.dummy_buffer();
          e.offset = 0;
          e.size = 256;
        }
        break;
      }
      case WGPUBindingKind::STORAGE_BUFFER: {
        const WGPUBufferBinding &b = (bd.blender_slot >= 0 &&
                                      bd.blender_slot < int32_t(WGPU_MAX_SSBO_SLOTS)) ?
                                         state.ssbos[bd.blender_slot] :
                                         WGPUBufferBinding{};
        if (b.buffer) {
          if (bd.read_only && writable_ssbo_buffers.count(b.buffer.Get())) {
            const uint64_t copy_size = std::max<uint64_t>(16, align_up(b.size, 4));
            wgpu::BufferDescriptor sdesc = {};
            sdesc.label = "wgpu_ro_ssbo_shadow";
            sdesc.size = copy_size;
            sdesc.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            wgpu::Buffer shadow_buf = ctx.device().CreateBuffer(&sdesc);
            if (shadow_buf) {
              ctx.end_active_render_pass();
              ctx.command_encoder().CopyBufferToBuffer(b.buffer, b.offset, shadow_buf, 0, b.size);
              temp_buffers.push_back(shadow_buf);
              e.buffer = shadow_buf;
              e.offset = 0;
              e.size = b.size;
            }
            else {
              e.buffer = ctx.dummy_buffer();
              e.offset = 0;
              e.size = 256;
            }
          }
          else {
            e.buffer = b.buffer;
            e.offset = b.offset;
            e.size = b.size;
          }
        }
        else {
          e.buffer = ctx.dummy_buffer();
          e.offset = 0;
          e.size = 256;
        }
        break;
      }
      case WGPUBindingKind::SAMPLER_TEXTURE: {
        WGPUTexture *tex = (bd.blender_slot >= 0 &&
                            bd.blender_slot < int32_t(WGPU_MAX_TEX_SLOTS)) ?
                               state.textures[bd.blender_slot] :
                               nullptr;
        const wgpu::TextureSampleType expected_st = to_wgpu_sample_type(bd.image_type);
        const wgpu::TextureViewDimension expected_dim = to_wgpu_view_dim(bd.image_type);
        wgpu::TextureView view = nullptr;
        if (tex && tex->wgpu_texture() &&
            !storage_bound_textures.count(tex->wgpu_texture().Get()) &&
            tex->wgpu_view_dim() == expected_dim &&
            wgpu_format_compatible_with_sample_type(
                tex->wgpu_format(), tex->is_stencil_view(), expected_st))
        {
          view = tex->default_view_for_sampling();
        }
        if (!view) {
          view = ctx.dummy_texture_view(bd.image_type);
        }
        e.textureView = view;
        break;
      }
      case WGPUBindingKind::SAMPLER_STATE: {
        const wgpu::TextureSampleType st = to_wgpu_sample_type(bd.image_type);
        GPUSamplerState sstate = (bd.blender_slot >= 0 &&
                                  bd.blender_slot < int32_t(WGPU_MAX_TEX_SLOTS)) ?
                                     state.samplers[bd.blender_slot] :
                                     GPUSamplerState::default_sampler();
        if (st == wgpu::TextureSampleType::Depth) {
          e.sampler = ctx.get_sampler(sstate, true, false);
        }
        else if (st == wgpu::TextureSampleType::Float) {
          e.sampler = ctx.get_sampler(sstate, false, true);
        }
        else {
          e.sampler = ctx.get_sampler(sstate, false, false);
        }
        break;
      }
      case WGPUBindingKind::STORAGE_IMAGE: {
        WGPUTexture *tex = (bd.blender_slot >= 0 && bd.blender_slot < GPU_MAX_IMAGE) ?
                               state.images[bd.blender_slot] :
                               nullptr;
        const wgpu::TextureFormat expected_fmt = to_wgpu_storage_texture_format(bd.image_format);
        const wgpu::TextureViewDimension expected_dim = to_wgpu_view_dim(bd.image_type);
        wgpu::TextureView view = nullptr;
        if (tex && tex->wgpu_format() == expected_fmt && tex->wgpu_view_dim() == expected_dim &&
            tex->has_storage_binding())
        {
          view = tex->storage_view();
        }
        if (!view) {
          view = ctx.dummy_storage_view(expected_fmt, expected_dim);
        }
        e.textureView = view;
        break;
      }
    }
    entries.push_back(e);
  }

  wgpu::BindGroupDescriptor bg_desc = {};
  bg_desc.layout = bind_group_layout_;
  bg_desc.entryCount = entries.size();
  bg_desc.entries = entries.empty() ? nullptr : entries.data();
  return ctx.device().CreateBindGroup(&bg_desc);
}

/** \} */

}  // namespace blender::gpu
