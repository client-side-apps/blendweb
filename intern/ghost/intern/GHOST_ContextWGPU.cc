/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GHOST_ContextWGPU.hh"

#include <cstdio>

namespace {

struct WebGPUGlobalState {
  wgpu::Instance instance;
  wgpu::Adapter adapter;
  wgpu::Device device;
  wgpu::Queue queue;
  bool ready = false;
};

WebGPUGlobalState &wgpu_state()
{
  static WebGPUGlobalState state;
  return state;
}

}  // namespace

void GHOST_WebGPU_InitAsync(GHOST_WebGPUInitCallback callback, void *userdata)
{
  WebGPUGlobalState &state = wgpu_state();
  if (state.ready) {
    if (callback) {
      callback(true, userdata);
    }
    return;
  }

  if (!state.instance) {
    state.instance = wgpu::CreateInstance(nullptr);
  }

  wgpu::RequestAdapterOptions adapter_opts = {};
  adapter_opts.powerPreference = wgpu::PowerPreference::HighPerformance;

  state.instance.RequestAdapter(
      &adapter_opts,
      wgpu::CallbackMode::AllowSpontaneous,
      [callback, userdata](
          wgpu::RequestAdapterStatus status, wgpu::Adapter adapter, wgpu::StringView message) {
        if (status != wgpu::RequestAdapterStatus::Success || !adapter) {
          fprintf(stderr,
                  "[WebGPU] RequestAdapter failed: %.*s\n",
                  int(message.length),
                  message.data ? message.data : "");
          if (callback) {
            callback(false, userdata);
          }
          return;
        }

        wgpu_state().adapter = adapter;

        wgpu::Limits supported = {};
        adapter.GetLimits(&supported);

        wgpu::FeatureName optional_features[] = {
            wgpu::FeatureName::Depth32FloatStencil8,
            wgpu::FeatureName::Float32Filterable,
            wgpu::FeatureName::RG11B10UfloatRenderable,
            wgpu::FeatureName::BGRA8UnormStorage,
            wgpu::FeatureName::TextureCompressionBC,
            wgpu::FeatureName::IndirectFirstInstance,
        };
        wgpu::FeatureName enabled_features[8];
        size_t enabled_feature_count = 0;
        for (wgpu::FeatureName feat : optional_features) {
          if (adapter.HasFeature(feat)) {
            enabled_features[enabled_feature_count++] = feat;
          }
        }

        wgpu::DeviceDescriptor dev_desc = {};
        dev_desc.label = "Blender WebGPU Device";
        dev_desc.requiredLimits = &supported;
        dev_desc.requiredFeatureCount = enabled_feature_count;
        dev_desc.requiredFeatures = enabled_feature_count > 0 ? enabled_features : nullptr;
        dev_desc.SetUncapturedErrorCallback(
            [](const wgpu::Device &, wgpu::ErrorType type, wgpu::StringView msg) {
              fprintf(stderr,
                      "[WebGPU UncapturedError type=%d] %.*s\n",
                      int(type),
                      int(msg.length),
                      msg.data ? msg.data : "");
            });

        adapter.RequestDevice(
            &dev_desc,
            wgpu::CallbackMode::AllowSpontaneous,
            [callback, userdata](wgpu::RequestDeviceStatus dstatus,
                                 wgpu::Device device,
                                 wgpu::StringView dmsg) {
              if (dstatus != wgpu::RequestDeviceStatus::Success || !device) {
                fprintf(stderr,
                        "[WebGPU] RequestDevice failed: %.*s\n",
                        int(dmsg.length),
                        dmsg.data ? dmsg.data : "");
                if (callback) {
                  callback(false, userdata);
                }
                return;
              }
              WebGPUGlobalState &st = wgpu_state();
              st.device = device;
              st.queue = device.GetQueue();
              st.ready = true;
              printf("[WebGPU] Adapter & Device initialized successfully.\n");
              if (callback) {
                callback(true, userdata);
              }
            });
      });
}

bool GHOST_WebGPU_IsReady()
{
  return wgpu_state().ready;
}

GHOST_ContextWGPU::GHOST_ContextWGPU(const GHOST_ContextParams &context_params,
                                     const char *canvas_selector,
                                     uint32_t width,
                                     uint32_t height)
    : GHOST_Context(context_params),
      canvas_selector_(canvas_selector ? canvas_selector : "#canvas"),
      width_(width > 0 ? width : 1),
      height_(height > 0 ? height : 1)
{
}

GHOST_ContextWGPU::~GHOST_ContextWGPU()
{
  releaseNativeHandles();
}

GHOST_TSuccess GHOST_ContextWGPU::initializeDrawingContext()
{
  WebGPUGlobalState &st = wgpu_state();
  if (!st.ready || !st.device) {
    fprintf(stderr, "[WebGPU] initializeDrawingContext called before WebGPU device is ready.\n");
    return GHOST_kFailure;
  }

  if (canvas_selector_ && canvas_selector_[0] != '\0') {
    wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector canvas_desc = {};
    canvas_desc.selector = canvas_selector_;
    wgpu::SurfaceDescriptor surface_desc = {};
    surface_desc.nextInChain = &canvas_desc;
    surface_ = st.instance.CreateSurface(&surface_desc);
    if (!surface_) {
      fprintf(stderr, "[WebGPU] Failed to create surface for selector '%s'.\n", canvas_selector_);
      return GHOST_kFailure;
    }

    wgpu::SurfaceCapabilities caps = {};
    if (surface_.GetCapabilities(st.adapter, &caps) == wgpu::Status::Success &&
        caps.formatCount > 0)
    {
      surface_format_ = caps.formats[0];
    }
    else {
      surface_format_ = wgpu::TextureFormat::BGRA8Unorm;
    }

    configureSurface();
  }

  active_context_ = this;
  return GHOST_kSuccess;
}

void GHOST_ContextWGPU::configureSurface()
{
  WebGPUGlobalState &st = wgpu_state();
  if (!surface_ || !st.device || width_ == 0 || height_ == 0) {
    return;
  }
  wgpu::SurfaceConfiguration config = {};
  config.device = st.device;
  config.format = surface_format_;
  config.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopyDst;
  config.alphaMode = wgpu::CompositeAlphaMode::Opaque;
  config.width = width_;
  config.height = height_;
  config.presentMode = wgpu::PresentMode::Fifo;
  surface_.Configure(&config);
  surface_configured_ = true;
}

void GHOST_ContextWGPU::resize(uint32_t width, uint32_t height)
{
  if (width == 0 || height == 0) {
    return;
  }
  if (width == width_ && height == height_ && surface_configured_) {
    return;
  }
  width_ = width;
  height_ = height;
  if (has_acquired_texture_) {
    current_texture_view_ = nullptr;
    current_surface_texture_.texture = nullptr;
    has_acquired_texture_ = false;
  }
  configureSurface();
}

GHOST_TSuccess GHOST_ContextWGPU::swapBufferAcquire()
{
  if (!surface_ || !surface_configured_) {
    return GHOST_kSuccess;
  }
  if (has_acquired_texture_) {
    return GHOST_kSuccess;
  }
  surface_.GetCurrentTexture(&current_surface_texture_);
  if (current_surface_texture_.status != wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal &&
      current_surface_texture_.status != wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal)
  {
    configureSurface();
    surface_.GetCurrentTexture(&current_surface_texture_);
  }
  if (current_surface_texture_.texture) {
    current_texture_view_ = current_surface_texture_.texture.CreateView();
    has_acquired_texture_ = true;
  }
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_ContextWGPU::swapBufferRelease()
{
  if (has_acquired_texture_) {
    current_texture_view_ = nullptr;
    current_surface_texture_.texture = nullptr;
    has_acquired_texture_ = false;
  }
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_ContextWGPU::activateDrawingContext()
{
  active_context_ = this;
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_ContextWGPU::releaseDrawingContext()
{
  if (active_context_ == this) {
    active_context_ = nullptr;
  }
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_ContextWGPU::updateDrawingContext()
{
  configureSurface();
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_ContextWGPU::releaseNativeHandles()
{
  swapBufferRelease();
  surface_ = nullptr;
  surface_configured_ = false;
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_ContextWGPU::getWebGPUHandles(GHOST_WebGPUHandles &r_handles)
{
  WebGPUGlobalState &st = wgpu_state();
  r_handles.instance = st.instance.Get();
  r_handles.adapter = st.adapter.Get();
  r_handles.device = st.device.Get();
  r_handles.queue = st.queue.Get();
  r_handles.surface = surface_.Get();
  r_handles.current_texture_view = current_texture_view_.Get();
  r_handles.surface_format = uint32_t(surface_format_);
  r_handles.width = width_;
  r_handles.height = height_;
  return GHOST_kSuccess;
}
