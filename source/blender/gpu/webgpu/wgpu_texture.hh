/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_texture_private.hh"
#include "wgpu_common.hh"

namespace blender::gpu {

class WGPUTexture : public Texture {
 public:
  explicit WGPUTexture(const char *name);
  ~WGPUTexture() override;

  void generate_mipmap() override;
  void copy_to(Texture *tex, IndexRange mip_levels) override;
  void clear(const double4 data) override;
  void swizzle_set(const char swizzle_mask[4]) override;
  void read(int mip, eGPUDataFormat format, void *dst) override;

  void update_sub(int mip,
                  int offset[3],
                  int extent[3],
                  eGPUDataFormat format,
                  const void *data,
                  uint unpack_row_length = 0) override;
  void update_sub(int offset[3],
                  int extent[3],
                  eGPUDataFormat format,
                  GPUPixelBuffer *pixbuf) override;

  wgpu::Texture wgpu_texture() const
  {
    return texture_;
  }
  wgpu::TextureFormat wgpu_format() const
  {
    return wgpu_format_;
  }
  wgpu::TextureViewDimension wgpu_view_dim() const
  {
    return wgpu_view_dim_;
  }
  bool has_storage_binding() const
  {
    return has_storage_binding_;
  }
  bool is_stencil_view() const
  {
    return is_stencil_view_;
  }
  wgpu::TextureView default_view() const
  {
    return default_view_;
  }
  wgpu::TextureView storage_view() const
  {
    return storage_view_ ? storage_view_ : default_view_;
  }
  wgpu::TextureView default_view_for_sampling() const
  {
    return sample_view_ ? sample_view_ : default_view_;
  }
  wgpu::TextureView create_attachment_view(int mip, int layer) const;
  int view_mip_start() const
  {
    return view_mip_start_;
  }
  int view_layer_start() const
  {
    return view_layer_start_;
  }

 protected:
  bool init_internal() override;
  bool init_internal(VertBuf *vbo) override;
  bool init_internal(gpu::Texture *src, bool use_stencil) override;

 private:
  wgpu::Texture texture_;
  wgpu::TextureView default_view_;
  wgpu::TextureView sample_view_;
  wgpu::TextureView storage_view_;
  wgpu::TextureFormat wgpu_format_ = wgpu::TextureFormat::RGBA8Unorm;
  wgpu::TextureDimension wgpu_dim_ = wgpu::TextureDimension::e2D;
  wgpu::TextureViewDimension wgpu_view_dim_ = wgpu::TextureViewDimension::e2D;
  bool owns_texture_ = true;
  bool has_storage_binding_ = false;
  bool is_stencil_view_ = false;
  int view_mip_start_ = 0;
  int view_mip_len_ = 1;
  int view_layer_len_ = 1;
};

}  // namespace blender::gpu
