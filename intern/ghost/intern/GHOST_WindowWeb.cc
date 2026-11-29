/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GHOST_WindowWeb.hh"
#include "GHOST_ContextNone.hh"
#ifdef WITH_WEBGPU_BACKEND
#  include "GHOST_ContextWGPU.hh"
#endif
#include "GHOST_SystemWeb.hh"

#include <emscripten.h>
#include <emscripten/html5.h>

GHOST_WindowWeb::GHOST_WindowWeb(GHOST_SystemWeb *system,
                                 const char *title,
                                 int32_t /*left*/,
                                 int32_t /*top*/,
                                 uint32_t width,
                                 uint32_t height,
                                 GHOST_TWindowState state,
                                 GHOST_TDrawingContextType type,
                                 const GHOST_ContextParams &context_params,
                                 const GHOST_IWindow * /*parent_window*/)
    : GHOST_Window(width, height, state, context_params, false),
      system_(system),
      title_(title ? title : "Blender Web"),
      state_(state)
{
  double css_w = 0.0, css_h = 0.0;
  emscripten_get_element_css_size("#canvas", &css_w, &css_h);
  pixel_ratio_ = float(emscripten_get_device_pixel_ratio());
  if (pixel_ratio_ < 1.0f) {
    pixel_ratio_ = 1.0f;
  }
  if (css_w > 0.0 && css_h > 0.0) {
    width_ = uint32_t(css_w * pixel_ratio_);
    height_ = uint32_t(css_h * pixel_ratio_);
  }
  else {
    width_ = width > 0 ? width : 1280;
    height_ = height > 0 ? height : 720;
  }
  emscripten_set_canvas_element_size("#canvas", int(width_), int(height_));

  valid_ = (setDrawingContextType(type) == GHOST_kSuccess);
}

GHOST_WindowWeb::~GHOST_WindowWeb()
{
  releaseNativeHandles();
}

GHOST_Context *GHOST_WindowWeb::newDrawingContext(GHOST_TDrawingContextType type)
{
#ifdef WITH_WEBGPU_BACKEND
  if (type == GHOST_kDrawingContextTypeWebGPU) {
    GHOST_ContextWGPU *ctx = new GHOST_ContextWGPU(want_context_params_, "#canvas", width_, height_);
    if (ctx->initializeDrawingContext() == GHOST_kSuccess) {
      wgpu_context_ = ctx;
      return ctx;
    }
    delete ctx;
    return nullptr;
  }
#endif
  if (type == GHOST_kDrawingContextTypeNone) {
    GHOST_Context *ctx = new GHOST_ContextNone(want_context_params_);
    ctx->initializeDrawingContext();
    return ctx;
  }
  return nullptr;
}

void GHOST_WindowWeb::handleCanvasResize(uint32_t width, uint32_t height)
{
  if (width == 0 || height == 0) {
    return;
  }
  width_ = width;
  height_ = height;
  emscripten_set_canvas_element_size("#canvas", int(width_), int(height_));
#ifdef WITH_WEBGPU_BACKEND
  if (wgpu_context_) {
    wgpu_context_->resize(width_, height_);
  }
#endif
}

bool GHOST_WindowWeb::getValid() const
{
  return valid_;
}

void GHOST_WindowWeb::setTitle(const char *title)
{
  title_ = title ? title : "";
  emscripten_set_window_title(title_.c_str());
}

std::string GHOST_WindowWeb::getTitle() const
{
  return title_;
}

void GHOST_WindowWeb::setPath(const char * /*filepath*/) {}

void GHOST_WindowWeb::getWindowBounds(GHOST_Rect &bounds) const
{
  getClientBounds(bounds);
}

void GHOST_WindowWeb::getClientBounds(GHOST_Rect &bounds) const
{
  bounds.l_ = 0;
  bounds.t_ = 0;
  bounds.r_ = int32_t(width_);
  bounds.b_ = int32_t(height_);
}

GHOST_TSuccess GHOST_WindowWeb::setClientWidth(uint32_t width)
{
  handleCanvasResize(width, height_);
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_WindowWeb::setClientHeight(uint32_t height)
{
  handleCanvasResize(width_, height);
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_WindowWeb::setClientSize(uint32_t width, uint32_t height)
{
  handleCanvasResize(width, height);
  return GHOST_kSuccess;
}

void GHOST_WindowWeb::screenToClient(int32_t inX, int32_t inY, int32_t &outX, int32_t &outY) const
{
  outX = inX;
  outY = inY;
}

void GHOST_WindowWeb::clientToScreen(int32_t inX, int32_t inY, int32_t &outX, int32_t &outY) const
{
  outX = inX;
  outY = inY;
}

GHOST_TSuccess GHOST_WindowWeb::setState(GHOST_TWindowState state)
{
  state_ = state;
  return GHOST_kSuccess;
}

GHOST_TWindowState GHOST_WindowWeb::getState() const
{
  return state_;
}

GHOST_TSuccess GHOST_WindowWeb::invalidate()
{
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_WindowWeb::setOrder(GHOST_TWindowOrder /*order*/)
{
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_WindowWeb::setWindowCursorGrab(GHOST_TGrabCursorMode /*mode*/)
{
  /* Avoid forced pointer lock (which rejects with WrongDocumentError in embedded webviews);
   * regular mouse coordinates handle orbit/drag cleanly. */
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_WindowWeb::setWindowCursorShape(GHOST_TStandardCursor /*shape*/)
{
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_WindowWeb::hasCursorShape(GHOST_TStandardCursor /*cursor_shape*/)
{
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_WindowWeb::setWindowCustomCursorShape(const uint8_t * /*bitmap*/,
                                                           const uint8_t * /*mask*/,
                                                           const int /*size*/[2],
                                                           const int /*hot_spot*/[2],
                                                           bool /*can_invert_color*/)
{
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_WindowWeb::setWindowCursorVisibility(bool /*visible*/)
{
  return GHOST_kSuccess;
}

float GHOST_WindowWeb::getNativePixelSize()
{
  return pixel_ratio_;
}

uint16_t GHOST_WindowWeb::getDPIHint()
{
  return uint16_t(96.0f * pixel_ratio_);
}
