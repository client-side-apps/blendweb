/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "wgpu_state.hh"
#include "wgpu_texture.hh"

namespace blender::gpu {

WGPUStateManager::WGPUStateManager()
{
  textures.fill(nullptr);
  images.fill(nullptr);
  samplers.fill(GPUSamplerState::default_sampler());
}

void WGPUStateManager::apply_state()
{
  /* Applied lazily when constructing pipeline/render pass state. */
}

void WGPUStateManager::force_state() {}

void WGPUStateManager::issue_barrier(GPUBarrier /*barrier_bits*/)
{
  /* WebGPU handles resource hazards automatically between passes. */
}

void WGPUStateManager::texture_bind(Texture *tex, GPUSamplerState sampler, int unit)
{
  if (unit < 0 || unit >= int(WGPU_MAX_TEX_SLOTS)) {
    return;
  }
  textures[unit] = static_cast<WGPUTexture *>(tex);
  samplers[unit] = sampler;
}

void WGPUStateManager::texture_unbind(Texture *tex)
{
  for (size_t i = 0; i < textures.size(); i++) {
    if (textures[i] == tex) {
      textures[i] = nullptr;
    }
  }
}

void WGPUStateManager::texture_unbind_all()
{
  textures.fill(nullptr);
}

void WGPUStateManager::image_bind(Texture *tex, int unit)
{
  if (unit < 0 || unit >= GPU_MAX_IMAGE) {
    return;
  }
  images[unit] = static_cast<WGPUTexture *>(tex);
}

void WGPUStateManager::image_unbind(Texture *tex)
{
  for (size_t i = 0; i < images.size(); i++) {
    if (images[i] == tex) {
      images[i] = nullptr;
    }
  }
}

void WGPUStateManager::image_unbind_all()
{
  images.fill(nullptr);
}

void WGPUStateManager::ubo_bind(int slot, wgpu::Buffer buffer, uint64_t offset, uint64_t size)
{
  if (slot < 0 || slot >= int(WGPU_MAX_UBO_SLOTS)) {
    return;
  }
  ubos[slot] = {buffer, offset, size};
}

void WGPUStateManager::ubo_unbind(wgpu::Buffer buffer)
{
  for (WGPUBufferBinding &b : ubos) {
    if (b.buffer.Get() == buffer.Get()) {
      b = {};
    }
  }
}

void WGPUStateManager::ubo_unbind_all()
{
  for (WGPUBufferBinding &b : ubos) {
    b = {};
  }
}

void WGPUStateManager::ssbo_bind(int slot, wgpu::Buffer buffer, uint64_t offset, uint64_t size)
{
  if (slot < 0 || slot >= int(WGPU_MAX_SSBO_SLOTS)) {
    return;
  }
  ssbos[slot] = {buffer, offset, size};
}

void WGPUStateManager::ssbo_unbind(wgpu::Buffer buffer)
{
  for (WGPUBufferBinding &b : ssbos) {
    if (b.buffer.Get() == buffer.Get()) {
      b = {};
    }
  }
}

void WGPUStateManager::ssbo_unbind_all()
{
  for (WGPUBufferBinding &b : ssbos) {
    b = {};
  }
}

}  // namespace blender::gpu
