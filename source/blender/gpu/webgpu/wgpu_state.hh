/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_state_private.hh"
#include "wgpu_common.hh"

#include <array>

namespace blender::gpu {

class WGPUTexture;

struct WGPUBufferBinding {
  wgpu::Buffer buffer;
  uint64_t offset = 0;
  uint64_t size = 0;
};

class WGPUStateManager : public StateManager {
 public:
  std::array<WGPUBufferBinding, WGPU_MAX_UBO_SLOTS> ubos = {};
  std::array<WGPUBufferBinding, WGPU_MAX_SSBO_SLOTS> ssbos = {};
  std::array<WGPUTexture *, WGPU_MAX_TEX_SLOTS> textures = {};
  std::array<GPUSamplerState, WGPU_MAX_TEX_SLOTS> samplers = {};
  std::array<WGPUTexture *, GPU_MAX_IMAGE> images = {};

  WGPUStateManager();
  ~WGPUStateManager() override = default;

  void apply_state() override;
  void force_state() override;

  void issue_barrier(GPUBarrier barrier_bits) override;

  void texture_bind(Texture *tex, GPUSamplerState sampler, int unit) override;
  void texture_unbind(Texture *tex) override;
  void texture_unbind_all() override;

  void image_bind(Texture *tex, int unit) override;
  void image_unbind(Texture *tex) override;
  void image_unbind_all() override;

  void ubo_bind(int slot, wgpu::Buffer buffer, uint64_t offset, uint64_t size);
  void ubo_unbind(wgpu::Buffer buffer);
  void ubo_unbind_all();

  void ssbo_bind(int slot, wgpu::Buffer buffer, uint64_t offset, uint64_t size);
  void ssbo_unbind(wgpu::Buffer buffer);
  void ssbo_unbind_all();
};

}  // namespace blender::gpu
