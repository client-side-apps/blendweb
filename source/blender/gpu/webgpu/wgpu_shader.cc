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

namespace blender::gpu {

using namespace blender::gpu::shader;

/* -------------------------------------------------------------------- */
/** \name Pipeline Key Hashing
 * \{ */

bool WGPUPipelineKey::operator==(const WGPUPipelineKey &o) const
{
  if (state_data != o.state_data || topology != o.topology ||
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
      return "rgba8";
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
      return "rgba16f";
    case TextureFormat::UINT_8_8:
      return "rg8ui";
    case TextureFormat::SINT_8_8:
      return "rg8i";
    case TextureFormat::UNORM_8_8:
      return "rg8";
    case TextureFormat::UINT_32_32:
      return "rg32ui";
    case TextureFormat::SINT_32_32:
      return "rg32i";
    case TextureFormat::SFLOAT_32_32:
      return "rg32f";
    case TextureFormat::UINT_16_16:
      return "rg16ui";
    case TextureFormat::SINT_16_16:
      return "rg16i";
    case TextureFormat::SFLOAT_16_16:
      return "rg16f";
    case TextureFormat::UINT_8:
      return "r8ui";
    case TextureFormat::SINT_8:
      return "r8i";
    case TextureFormat::UNORM_8:
      return "r8";
    case TextureFormat::UINT_32:
      return "r32ui";
    case TextureFormat::SINT_32:
      return "r32i";
    case TextureFormat::SFLOAT_32:
      return "r32f";
    case TextureFormat::UINT_16:
      return "r16ui";
    case TextureFormat::SINT_16:
      return "r16i";
    case TextureFormat::SFLOAT_16:
      return "r16f";
    default:
      return "rgba8";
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
      os << "layout(set = 0, binding = " << img_b << ", "
         << to_glsl_image_format(res.image.format) << ") uniform ";
      print_qualifier(os, res.image.qualifiers, true);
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
      /* WGSL/Naga forbids write-only storage buffers; emit read_write instead. */
      print_qualifier(os, res.storagebuf.qualifiers, false);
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
  return fmt::to_string(fmt::join(
      gpu_shader_dependency_get_resolved_source("gpu_shader_compat_glsl.glsl", gen_sources), ""));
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

  /* Rewrite sampler uniform references to separate Vulkan GLSL texture+sampler constructors,
   * avoiding macro collisions with function parameter declarations (e.g. `sampler2D normal_tx`)
   * and struct member accesses (`.name`). */
  {
    std::unordered_map<std::string, std::string> sampler_map;
    for (const WGPUBindingDesc &bd : wgpu_interface().bindings_) {
      if (bd.kind == WGPUBindingKind::SAMPLER_TEXTURE && !bd.name.empty()) {
        sampler_map[bd.name] = glsl_sampler_ctor_name(bd.image_type) + "(_wgpu_tex_" + bd.name +
                               ", _wgpu_smp_" + bd.name + ")";
      }
    }
    if (!sampler_map.empty()) {
      std::string out;
      out.reserve(combined.size() + 1024);
      const size_t n = combined.size();
      size_t i = 0;
      std::string prev_tok;
      bool line_start = true;
      auto is_id_start = [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
      };
      auto is_id_char = [&](char c) { return is_id_start(c) || (c >= '0' && c <= '9'); };

      while (i < n) {
        char c = combined[i];
        /* Line comment. */
        if (c == '/' && i + 1 < n && combined[i + 1] == '/') {
          size_t start = i;
          while (i < n && combined[i] != '\n') {
            i++;
          }
          out.append(combined, start, i - start);
          continue;
        }
        /* Block comment. */
        if (c == '/' && i + 1 < n && combined[i + 1] == '*') {
          size_t start = i;
          i += 2;
          while (i + 1 < n && !(combined[i] == '*' && combined[i + 1] == '/')) {
            i++;
          }
          if (i + 1 < n) {
            i += 2;
          }
          out.append(combined, start, i - start);
          continue;
        }
        /* String literal. */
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
          out.append(combined, start, i - start);
          line_start = false;
          continue;
        }
        /* Preprocessor directive line (respecting backslash continuations). */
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
          out.append(combined, start, i - start);
          continue;
        }
        if (c == '\n') {
          out.push_back(c);
          i++;
          line_start = true;
          continue;
        }
        if (c == ' ' || c == '\t' || c == '\r') {
          out.push_back(c);
          i++;
          continue;
        }
        line_start = false;
        if (is_id_start(c)) {
          size_t start = i++;
          while (i < n && is_id_char(combined[i])) {
            i++;
          }
          std::string tok = combined.substr(start, i - start);
          auto it = sampler_map.find(tok);
          const bool skip = (prev_tok == "." || prev_tok == "->" ||
                             prev_tok.find("sampler") != std::string::npos);
          if (it != sampler_map.end() && !skip) {
            out.append(it->second);
          }
          else {
            out.append(tok);
          }
          prev_tok = std::move(tok);
          continue;
        }
        out.push_back(c);
        prev_tok.assign(1, c);
        i++;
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
      case WGPUBindingKind::STORAGE_IMAGE:
        e.visibility = is_compute_ ? wgpu::ShaderStage::Compute : wgpu::ShaderStage::Fragment;
        e.storageTexture.format = to_wgpu_texture_format(bd.image_format,
                                                         ctx->has_depth32_stencil8());
        e.storageTexture.viewDimension = to_wgpu_view_dim(bd.image_type);
        if (flag_is_set(bd.qualifiers, Qualifier::read) &&
            flag_is_set(bd.qualifiers, Qualifier::write))
        {
          e.storageTexture.access = wgpu::StorageTextureAccess::ReadWrite;
        }
        else if (flag_is_set(bd.qualifiers, Qualifier::read)) {
          e.storageTexture.access = wgpu::StorageTextureAccess::ReadOnly;
        }
        else {
          e.storageTexture.access = wgpu::StorageTextureAccess::WriteOnly;
        }
        break;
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

  for (const ShaderCreateInfo::FragOut &output : info.fragment_outputs_) {
    ss << "layout(location = " << output.index << ") out " << to_glsl_type(output.type) << " "
       << output.name << ";\n";
  }
  ss << "\n";

  if (!pre_main.empty()) {
    std::string post_main;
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
      case WGPUBindingKind::SAMPLER_TEXTURE: {
        WGPUTexture *tex = (bd.blender_slot >= 0 &&
                            bd.blender_slot < int32_t(WGPU_MAX_TEX_SLOTS)) ?
                               state.textures[bd.blender_slot] :
                               nullptr;
        wgpu::TextureView view = tex ? tex->default_view_for_sampling() : nullptr;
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
        wgpu::TextureView view = tex ? tex->default_view() : nullptr;
        if (!view) {
          view = ctx.dummy_texture_view(bd.image_type);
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
