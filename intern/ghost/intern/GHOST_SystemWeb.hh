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
  static EM_BOOL onTouch(int eventType, const EmscriptenTouchEvent *e, void *userData);

 private:
  void updateModifiers(bool shift, bool ctrl, bool alt, bool meta);
  void releaseTouchPanShift();
  GHOST_TabletData currentTabletData() const;

  GHOST_WindowWeb *main_window_ = nullptr;
  int32_t cursor_x_ = 0;
  int32_t cursor_y_ = 0;
  GHOST_ModifierKeys modifiers_;
  GHOST_Buttons buttons_;
  bool has_pending_events_ = false;
  double start_time_ms_ = 0.0;

  /* Touch & multi-touch gesture state. */
  int touch_active_fingers_ = 0;
  bool touch_left_down_ = false;
  bool touch_gesture_active_ = false;
  bool touch_pan_shift_active_ = false;
  bool touch_single_moved_ = false;
  bool touch_long_press_fired_ = false;
  double touch_single_start_ms_ = 0.0;
  float touch_single_start_x_ = 0.0f;
  float touch_single_start_y_ = 0.0f;
  float touch_prev_cx_ = 0.0f;
  float touch_prev_cy_ = 0.0f;
  float touch_prev_dist_ = 0.0f;
  float touch_scroll_rem_x_ = 0.0f;
  float touch_scroll_rem_y_ = 0.0f;
  float touch_magnify_rem_ = 0.0f;

  /* Stylus / pen tablet state updated via DOM PointerEvent bridge:
   * [0]=mode (0=None,1=Stylus,2=Eraser), [1]=pressure, [2]=xtilt, [3]=ytilt. */
  float pen_state_[4] = {0.0f, 1.0f, 0.0f, 0.0f};
};
