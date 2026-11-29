/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GHOST_System.hh"
#include "GHOST_WindowWeb.hh"

#include <emscripten/html5.h>

class GHOST_SystemWeb : public GHOST_System {
 public:
  GHOST_SystemWeb();
  ~GHOST_SystemWeb() override;

  GHOST_TSuccess init() override;
  bool processEvents(bool waitForEvent) override;

  uint8_t getNumDisplays() const override;
  void getMainDisplayDimensions(uint32_t &width, uint32_t &height) const override;
  void getAllDisplayDimensions(uint32_t &width, uint32_t &height) const override;

  GHOST_IWindow *createWindow(const char *title,
                              int32_t left,
                              int32_t top,
                              uint32_t width,
                              uint32_t height,
                              GHOST_TWindowState state,
                              GHOST_GPUSettings gpu_settings,
                              const bool exclusive,
                              const bool is_dialog,
                              const GHOST_IWindow *parent_window) override;

  GHOST_IContext *createOffscreenContext(GHOST_GPUSettings gpu_settings) override;
  GHOST_TSuccess disposeContext(GHOST_IContext *context) override;

  GHOST_IWindow *getWindowUnderCursor(int32_t x, int32_t y) override;
  GHOST_TSuccess getCursorPosition(int32_t &x, int32_t &y) const override;
  GHOST_TSuccess setCursorPosition(int32_t x, int32_t y) override;
  GHOST_TSuccess getModifierKeys(GHOST_ModifierKeys &keys) const override;
  GHOST_TSuccess getButtons(GHOST_Buttons &buttons) const override;
  GHOST_TCapabilityFlag getCapabilities() const override;

  char *getClipboard(bool selection) const override;
  void putClipboard(const char *buffer, bool selection) const override;
  uint64_t getMilliSeconds() const override;
  bool setConsoleWindowState(GHOST_TConsoleWindowState action) override;

  /* Emscripten DOM event callbacks. */
  static EM_BOOL onMouseMove(int eventType, const EmscriptenMouseEvent *e, void *userData);
  static EM_BOOL onMouseButton(int eventType, const EmscriptenMouseEvent *e, void *userData);
  static EM_BOOL onWheel(int eventType, const EmscriptenWheelEvent *e, void *userData);
  static EM_BOOL onKey(int eventType, const EmscriptenKeyboardEvent *e, void *userData);
  static EM_BOOL onResize(int eventType, const EmscriptenUiEvent *e, void *userData);

 private:
  void updateModifiers(bool shift, bool ctrl, bool alt, bool meta);

  GHOST_WindowWeb *main_window_ = nullptr;
  int32_t cursor_x_ = 0;
  int32_t cursor_y_ = 0;
  GHOST_ModifierKeys modifiers_;
  GHOST_Buttons buttons_;
  bool has_pending_events_ = false;
  double start_time_ms_ = 0.0;
};
