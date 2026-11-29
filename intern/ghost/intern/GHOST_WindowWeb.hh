/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GHOST_Window.hh"

#include <string>

class GHOST_SystemWeb;
class GHOST_ContextWGPU;

class GHOST_WindowWeb : public GHOST_Window {
 public:
  GHOST_WindowWeb(GHOST_SystemWeb *system,
                  const char *title,
                  int32_t left,
                  int32_t top,
                  uint32_t width,
                  uint32_t height,
                  GHOST_TWindowState state,
                  GHOST_TDrawingContextType type,
                  const GHOST_ContextParams &context_params,
                  const GHOST_IWindow *parent_window);
  ~GHOST_WindowWeb() override;

  bool getValid() const override;
  void setTitle(const char *title) override;
  std::string getTitle() const override;
  void setPath(const char *filepath) override;
  void getWindowBounds(GHOST_Rect &bounds) const override;
  void getClientBounds(GHOST_Rect &bounds) const override;
  GHOST_TSuccess setClientWidth(uint32_t width) override;
  GHOST_TSuccess setClientHeight(uint32_t height) override;
  GHOST_TSuccess setClientSize(uint32_t width, uint32_t height) override;
  void screenToClient(int32_t inX, int32_t inY, int32_t &outX, int32_t &outY) const override;
  void clientToScreen(int32_t inX, int32_t inY, int32_t &outX, int32_t &outY) const override;
  GHOST_TSuccess setState(GHOST_TWindowState state) override;
  GHOST_TWindowState getState() const override;
  GHOST_TSuccess invalidate() override;
  GHOST_TSuccess setOrder(GHOST_TWindowOrder order) override;
  GHOST_TSuccess setWindowCursorGrab(GHOST_TGrabCursorMode mode) override;
  GHOST_TSuccess setWindowCursorShape(GHOST_TStandardCursor shape) override;
  GHOST_TSuccess hasCursorShape(GHOST_TStandardCursor cursor_shape) override;
  GHOST_TSuccess setWindowCustomCursorShape(const uint8_t *bitmap,
                                            const uint8_t *mask,
                                            const int size[2],
                                            const int hot_spot[2],
                                            bool can_invert_color) override;
  GHOST_TSuccess setWindowCursorVisibility(bool visible) override;
  float getNativePixelSize() override;
  uint16_t getDPIHint() override;

  void handleCanvasResize(uint32_t width, uint32_t height);

 protected:
  GHOST_Context *newDrawingContext(GHOST_TDrawingContextType type) override;

 private:
  GHOST_SystemWeb *system_ = nullptr;
  GHOST_ContextWGPU *wgpu_context_ = nullptr;
  std::string title_;
  uint32_t width_ = 1280;
  uint32_t height_ = 720;
  float pixel_ratio_ = 1.0f;
  GHOST_TWindowState state_ = GHOST_kWindowStateNormal;
  bool valid_ = false;
};
