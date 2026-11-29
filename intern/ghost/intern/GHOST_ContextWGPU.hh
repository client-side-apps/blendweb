/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GHOST_Context.hh"
#include "GHOST_WebGPU.hh"

#include <webgpu/webgpu_cpp.h>

class GHOST_ContextWGPU : public GHOST_Context {
 public:
  GHOST_ContextWGPU(const GHOST_ContextParams &context_params,
                    const char *canvas_selector,
                    uint32_t width,
                    uint32_t height);
  ~GHOST_ContextWGPU() override;

  GHOST_TSuccess swapBufferAcquire() override;
  GHOST_TSuccess swapBufferRelease() override;
  GHOST_TSuccess activateDrawingContext() override;
  GHOST_TSuccess releaseDrawingContext() override;
  GHOST_TSuccess updateDrawingContext() override;
  GHOST_TSuccess initializeDrawingContext() override;
  GHOST_TSuccess releaseNativeHandles() override;

  unsigned int getDefaultFramebuffer() override
  {
    return 0;
  }

  GHOST_TSuccess getWebGPUHandles(GHOST_WebGPUHandles &r_handles) override;

  void resize(uint32_t width, uint32_t height);

 private:
  void configureSurface();

  const char *canvas_selector_ = "#canvas";
  uint32_t width_ = 1280;
  uint32_t height_ = 720;
  bool surface_configured_ = false;
  wgpu::Surface surface_;
  wgpu::TextureFormat surface_format_ = wgpu::TextureFormat::BGRA8Unorm;
  wgpu::SurfaceTexture current_surface_texture_ = {};
  wgpu::TextureView current_texture_view_;
  bool has_acquired_texture_ = false;
};
