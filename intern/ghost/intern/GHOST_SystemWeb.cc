/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GHOST_SystemWeb.hh"
#include "GHOST_ContextNone.hh"
#ifdef WITH_WEBGPU_BACKEND
#  include "GHOST_ContextWGPU.hh"
#endif
#include "GHOST_Event.hh"
#include "GHOST_EventButton.hh"
#include "GHOST_EventCursor.hh"
#include "GHOST_EventKey.hh"
#include "GHOST_EventTrackpad.hh"
#include "GHOST_EventWheel.hh"
#include "GHOST_TimerManager.hh"
#include "GHOST_WindowManager.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <emscripten.h>
#include <emscripten/html5.h>

EM_JS(void, ghost_web_install_pen_bridge, (float *pen_state_ptr), {
  const canvas = document.getElementById('canvas');
  if (!canvas || canvas._ghostPenBridgeInstalled) return;
  canvas._ghostPenBridgeInstalled = true;
  const baseIdx = pen_state_ptr >> 2;
  const writePen = (e) => {
    if (e.pointerType === 'pen') {
      const isEraser = (e.buttons & 32) !== 0;
      HEAPF32[baseIdx + 0] = isEraser ? 2.0 : 1.0;
      HEAPF32[baseIdx + 1] = Math.max(0.0, Math.min(1.0, e.pressure || 0.0));
      HEAPF32[baseIdx + 2] = Math.max(-1.0, Math.min(1.0, (e.tiltX || 0.0) / 90.0));
      HEAPF32[baseIdx + 3] = Math.max(-1.0, Math.min(1.0, (e.tiltY || 0.0) / 90.0));
    } else {
      HEAPF32[baseIdx + 0] = 0.0;
      HEAPF32[baseIdx + 1] = 1.0;
      HEAPF32[baseIdx + 2] = 0.0;
      HEAPF32[baseIdx + 3] = 0.0;
    }
  };
  canvas.addEventListener('pointerdown', writePen, { passive: true });
  canvas.addEventListener('pointermove', writePen, { passive: true });
  canvas.addEventListener('pointerup', writePen, { passive: true });
  canvas.addEventListener('pointerleave', () => {
    HEAPF32[baseIdx + 0] = 0.0;
    HEAPF32[baseIdx + 1] = 1.0;
    HEAPF32[baseIdx + 2] = 0.0;
    HEAPF32[baseIdx + 3] = 0.0;
  }, { passive: true });
});

static GHOST_TKey dom_code_to_ghost_key(const char *code, const char *key)
{
  if (code && code[0] != '\0') {
    if (strncmp(code, "Key", 3) == 0 && code[3] >= 'A' && code[3] <= 'Z' && code[4] == '\0') {
      return GHOST_TKey(GHOST_kKeyA + (code[3] - 'A'));
    }
    if (strncmp(code, "Digit", 5) == 0 && code[5] >= '0' && code[5] <= '9' && code[6] == '\0') {
      return GHOST_TKey(GHOST_kKey0 + (code[5] - '0'));
    }
    if (strcmp(code, "Space") == 0) return GHOST_kKeySpace;
    if (strcmp(code, "Enter") == 0) return GHOST_kKeyEnter;
    if (strcmp(code, "Escape") == 0) return GHOST_kKeyEsc;
    if (strcmp(code, "Backspace") == 0) return GHOST_kKeyBackSpace;
    if (strcmp(code, "Tab") == 0) return GHOST_kKeyTab;
    if (strcmp(code, "Delete") == 0) return GHOST_kKeyDelete;
    if (strcmp(code, "ArrowLeft") == 0) return GHOST_kKeyLeftArrow;
    if (strcmp(code, "ArrowRight") == 0) return GHOST_kKeyRightArrow;
    if (strcmp(code, "ArrowUp") == 0) return GHOST_kKeyUpArrow;
    if (strcmp(code, "ArrowDown") == 0) return GHOST_kKeyDownArrow;
    if (strcmp(code, "ShiftLeft") == 0) return GHOST_kKeyLeftShift;
    if (strcmp(code, "ShiftRight") == 0) return GHOST_kKeyRightShift;
    if (strcmp(code, "ControlLeft") == 0) return GHOST_kKeyLeftControl;
    if (strcmp(code, "ControlRight") == 0) return GHOST_kKeyRightControl;
    if (strcmp(code, "AltLeft") == 0) return GHOST_kKeyLeftAlt;
    if (strcmp(code, "AltRight") == 0) return GHOST_kKeyRightAlt;
    if (strcmp(code, "MetaLeft") == 0) return GHOST_kKeyLeftOS;
    if (strcmp(code, "MetaRight") == 0) return GHOST_kKeyRightOS;
    if (strcmp(code, "Minus") == 0) return GHOST_kKeyMinus;
    if (strcmp(code, "Equal") == 0) return GHOST_kKeyEqual;
    if (strcmp(code, "Period") == 0) return GHOST_kKeyPeriod;
    if (strcmp(code, "Comma") == 0) return GHOST_kKeyComma;
    if (strcmp(code, "Slash") == 0) return GHOST_kKeySlash;
    if (strcmp(code, "Backquote") == 0) return GHOST_kKeyAccentGrave;
    if (strncmp(code, "Numpad", 6) == 0 && code[6] >= '0' && code[6] <= '9' && code[7] == '\0') {
      return GHOST_TKey(GHOST_kKeyNumpad0 + (code[6] - '0'));
    }
    if (code[0] == 'F' && code[1] >= '1' && code[1] <= '9') {
      int fnum = atoi(code + 1);
      if (fnum >= 1 && fnum <= 12) {
        return GHOST_TKey(GHOST_kKeyF1 + (fnum - 1));
      }
    }
  }
  if (key && key[0] >= 'a' && key[0] <= 'z' && key[1] == '\0') {
    return GHOST_TKey(GHOST_kKeyA + (key[0] - 'a'));
  }
  return GHOST_kKeyUnknown;
}

GHOST_SystemWeb::GHOST_SystemWeb() : GHOST_System()
{
  start_time_ms_ = emscripten_get_now();
}

GHOST_SystemWeb::~GHOST_SystemWeb()
{
  emscripten_set_mousemove_callback("#canvas", nullptr, false, nullptr);
  emscripten_set_mousedown_callback("#canvas", nullptr, false, nullptr);
  emscripten_set_mouseup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, false, nullptr);
  emscripten_set_wheel_callback("#canvas", nullptr, false, nullptr);
  emscripten_set_touchstart_callback("#canvas", nullptr, false, nullptr);
  emscripten_set_touchmove_callback("#canvas", nullptr, false, nullptr);
  emscripten_set_touchend_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, false, nullptr);
  emscripten_set_touchcancel_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, false, nullptr);
  emscripten_set_keydown_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, false, nullptr);
  emscripten_set_keyup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, false, nullptr);
  emscripten_set_resize_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, nullptr, false, nullptr);
}

GHOST_TSuccess GHOST_SystemWeb::init()
{
  if (GHOST_System::init() != GHOST_kSuccess) {
    return GHOST_kFailure;
  }

  emscripten_set_mousemove_callback("#canvas", this, false, onMouseMove);
  emscripten_set_mousedown_callback("#canvas", this, false, onMouseButton);
  emscripten_set_mouseup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, onMouseButton);
  emscripten_set_wheel_callback("#canvas", this, false, onWheel);
  emscripten_set_touchstart_callback("#canvas", this, false, onTouch);
  emscripten_set_touchmove_callback("#canvas", this, false, onTouch);
  emscripten_set_touchend_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, onTouch);
  emscripten_set_touchcancel_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, onTouch);
  emscripten_set_keydown_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, onKey);
  emscripten_set_keyup_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, onKey);
  emscripten_set_resize_callback(EMSCRIPTEN_EVENT_TARGET_WINDOW, this, false, onResize);
  ghost_web_install_pen_bridge(pen_state_);

  return GHOST_kSuccess;
}

bool GHOST_SystemWeb::processEvents(bool /*waitForEvent*/)
{
  bool any = has_pending_events_;
  has_pending_events_ = false;

  /* Trigger right-click context menu on stationary 1-finger long-press (>= 550 ms). */
  if (main_window_ && touch_left_down_ && !touch_single_moved_ && !touch_long_press_fired_ &&
      touch_active_fingers_ == 1)
  {
    const double elapsed = emscripten_get_now() - touch_single_start_ms_;
    if (elapsed >= 550.0) {
      const uint64_t now_ms = getMilliSeconds();
      touch_left_down_ = false;
      touch_long_press_fired_ = true;
      buttons_.set(GHOST_kButtonMaskLeft, false);
      pushEvent(std::make_unique<GHOST_EventButton>(
          now_ms, GHOST_kEventButtonUp, main_window_, GHOST_kButtonMaskLeft, GHOST_TABLET_DATA_NONE));
      buttons_.set(GHOST_kButtonMaskRight, true);
      pushEvent(std::make_unique<GHOST_EventButton>(now_ms,
                                                    GHOST_kEventButtonDown,
                                                    main_window_,
                                                    GHOST_kButtonMaskRight,
                                                    GHOST_TABLET_DATA_NONE));
      buttons_.set(GHOST_kButtonMaskRight, false);
      pushEvent(std::make_unique<GHOST_EventButton>(
          now_ms, GHOST_kEventButtonUp, main_window_, GHOST_kButtonMaskRight, GHOST_TABLET_DATA_NONE));
      any = true;
    }
  }

  if (getTimerManager()->fireTimers(getMilliSeconds())) {
    any = true;
  }
  return any;
}

uint8_t GHOST_SystemWeb::getNumDisplays() const
{
  return 1;
}

void GHOST_SystemWeb::getMainDisplayDimensions(uint32_t &width, uint32_t &height) const
{
  double css_w = 1280.0, css_h = 720.0;
  emscripten_get_element_css_size("#canvas", &css_w, &css_h);
  double dpr = emscripten_get_device_pixel_ratio();
  if (dpr < 1.0) dpr = 1.0;
  width = css_w > 0 ? uint32_t(css_w * dpr) : 1280;
  height = css_h > 0 ? uint32_t(css_h * dpr) : 720;
}

void GHOST_SystemWeb::getAllDisplayDimensions(uint32_t &width, uint32_t &height) const
{
  getMainDisplayDimensions(width, height);
}

GHOST_IWindow *GHOST_SystemWeb::createWindow(const char *title,
                                             int32_t left,
                                             int32_t top,
                                             uint32_t width,
                                             uint32_t height,
                                             GHOST_TWindowState state,
                                             GHOST_GPUSettings gpu_settings,
                                             const bool /*exclusive*/,
                                             const bool /*is_dialog*/,
                                             const GHOST_IWindow *parent_window)
{
  const GHOST_ContextParams context_params = GHOST_CONTEXT_PARAMS_FROM_GPU_SETTINGS(gpu_settings);
  GHOST_WindowWeb *win = new GHOST_WindowWeb(this,
                                             title,
                                             left,
                                             top,
                                             width,
                                             height,
                                             state,
                                             gpu_settings.context_type,
                                             context_params,
                                             parent_window);
  if (win->getValid()) {
    window_manager_->addWindow(win);
    window_manager_->setActiveWindow(win);
    if (!main_window_) {
      main_window_ = win;
    }
    pushEvent(std::make_unique<GHOST_Event>(getMilliSeconds(), GHOST_kEventWindowActivate, win));
    pushEvent(std::make_unique<GHOST_Event>(getMilliSeconds(), GHOST_kEventWindowSize, win));
    has_pending_events_ = true;
    return win;
  }
  delete win;
  return nullptr;
}

GHOST_IContext *GHOST_SystemWeb::createOffscreenContext(GHOST_GPUSettings gpu_settings)
{
  const GHOST_ContextParams params = GHOST_CONTEXT_PARAMS_FROM_GPU_SETTINGS_OFFSCREEN(gpu_settings);
#ifdef WITH_WEBGPU_BACKEND
  if (gpu_settings.context_type == GHOST_kDrawingContextTypeWebGPU) {
    GHOST_ContextWGPU *ctx = new GHOST_ContextWGPU(params, "", 1, 1);
    if (ctx->initializeDrawingContext() == GHOST_kSuccess) {
      return ctx;
    }
    delete ctx;
    return nullptr;
  }
#endif
  GHOST_ContextNone *ctx = new GHOST_ContextNone(params);
  ctx->initializeDrawingContext();
  return ctx;
}

GHOST_TSuccess GHOST_SystemWeb::disposeContext(GHOST_IContext *context)
{
  delete context;
  return GHOST_kSuccess;
}

GHOST_IWindow *GHOST_SystemWeb::getWindowUnderCursor(int32_t /*x*/, int32_t /*y*/)
{
  return main_window_;
}

GHOST_TSuccess GHOST_SystemWeb::getCursorPosition(int32_t &x, int32_t &y) const
{
  x = cursor_x_;
  y = cursor_y_;
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_SystemWeb::setCursorPosition(int32_t x, int32_t y)
{
  cursor_x_ = x;
  cursor_y_ = y;
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_SystemWeb::getModifierKeys(GHOST_ModifierKeys &keys) const
{
  keys = modifiers_;
  return GHOST_kSuccess;
}

GHOST_TSuccess GHOST_SystemWeb::getButtons(GHOST_Buttons &buttons) const
{
  buttons = buttons_;
  return GHOST_kSuccess;
}

GHOST_TCapabilityFlag GHOST_SystemWeb::getCapabilities() const
{
  return GHOST_TCapabilityFlag(
      GHOST_CAPABILITY_FLAG_ALL &
      ~(GHOST_kCapabilityWindowPosition | GHOST_kCapabilityCursorWarp |
        GHOST_kCapabilityClipboardPrimary | GHOST_kCapabilityClipboardImage |
        GHOST_kCapabilityDesktopSample | GHOST_kCapabilityInputIME |
        GHOST_kCapabilityWindowDecorationStyles | GHOST_kCapabilityKeyboardHyperKey |
        GHOST_kCapabilityCursorRGBA | GHOST_kCapabilityCursorGenerator |
        GHOST_kCapabilityMultiMonitorPlacement | GHOST_kCapabilityWindowPath));
}

char *GHOST_SystemWeb::getClipboard(bool /*selection*/) const
{
  return nullptr;
}

void GHOST_SystemWeb::putClipboard(const char * /*buffer*/, bool /*selection*/) const {}

uint64_t GHOST_SystemWeb::getMilliSeconds() const
{
  return uint64_t(emscripten_get_now() - start_time_ms_);
}

bool GHOST_SystemWeb::setConsoleWindowState(GHOST_TConsoleWindowState /*action*/)
{
  return false;
}

void GHOST_SystemWeb::updateModifiers(bool shift, bool ctrl, bool alt, bool meta)
{
  modifiers_.set(GHOST_kModifierKeyLeftShift, shift);
  modifiers_.set(GHOST_kModifierKeyLeftControl, ctrl);
  modifiers_.set(GHOST_kModifierKeyLeftAlt, alt);
  modifiers_.set(GHOST_kModifierKeyLeftOS, meta);
}

GHOST_TabletData GHOST_SystemWeb::currentTabletData() const
{
  const int mode = int(pen_state_[0]);
  if (mode == 1) {
    return {GHOST_kTabletModeStylus, pen_state_[1], pen_state_[2], pen_state_[3]};
  }
  if (mode == 2) {
    return {GHOST_kTabletModeEraser, pen_state_[1], pen_state_[2], pen_state_[3]};
  }
  return GHOST_TABLET_DATA_NONE;
}

void GHOST_SystemWeb::releaseTouchPanShift()
{
  if (!touch_pan_shift_active_ || !main_window_) {
    touch_pan_shift_active_ = false;
    return;
  }
  touch_pan_shift_active_ = false;
  modifiers_.set(GHOST_kModifierKeyLeftShift, false);
  char utf8[6] = {0};
  pushEvent(std::make_unique<GHOST_EventKey>(
      getMilliSeconds(), GHOST_kEventKeyUp, main_window_, GHOST_kKeyLeftShift, false, utf8));
}

EM_BOOL GHOST_SystemWeb::onMouseMove(int /*eventType*/,
                                     const EmscriptenMouseEvent *e,
                                     void *userData)
{
  auto *sys = static_cast<GHOST_SystemWeb *>(userData);
  if (!sys->main_window_) {
    return EM_FALSE;
  }
  float dpr = sys->main_window_->getNativePixelSize();
  sys->cursor_x_ = int32_t(e->targetX * dpr);
  sys->cursor_y_ = int32_t(e->targetY * dpr);
  sys->updateModifiers(e->shiftKey, e->ctrlKey, e->altKey, e->metaKey);
  sys->pushEvent(std::make_unique<GHOST_EventCursor>(sys->getMilliSeconds(),
                                                     GHOST_kEventCursorMove,
                                                     sys->main_window_,
                                                     sys->cursor_x_,
                                                     sys->cursor_y_,
                                                     sys->currentTabletData()));
  sys->has_pending_events_ = true;
  return EM_TRUE;
}

EM_BOOL GHOST_SystemWeb::onMouseButton(int eventType,
                                       const EmscriptenMouseEvent *e,
                                       void *userData)
{
  auto *sys = static_cast<GHOST_SystemWeb *>(userData);
  if (!sys->main_window_) {
    return EM_FALSE;
  }
  GHOST_TButton btn = GHOST_kButtonMaskLeft;
  if (e->button == 1) {
    btn = GHOST_kButtonMaskMiddle;
  }
  else if (e->button == 2) {
    btn = GHOST_kButtonMaskRight;
  }
  const bool is_down = (eventType == EMSCRIPTEN_EVENT_MOUSEDOWN);
  sys->buttons_.set(btn, is_down);
  sys->updateModifiers(e->shiftKey, e->ctrlKey, e->altKey, e->metaKey);
  sys->pushEvent(std::make_unique<GHOST_EventButton>(
      sys->getMilliSeconds(),
      is_down ? GHOST_kEventButtonDown : GHOST_kEventButtonUp,
      sys->main_window_,
      btn,
      sys->currentTabletData()));
  sys->has_pending_events_ = true;
  return is_down ? EM_TRUE : EM_FALSE;
}

EM_BOOL GHOST_SystemWeb::onWheel(int /*eventType*/, const EmscriptenWheelEvent *e, void *userData)
{
  auto *sys = static_cast<GHOST_SystemWeb *>(userData);
  if (!sys->main_window_) {
    return EM_FALSE;
  }
  if (e->mouse.ctrlKey && e->deltaY != 0.0) {
    /* Browser trackpad pinch-to-zoom arrives as a Ctrl+Wheel event. */
    int32_t mag = int32_t(std::round(-e->deltaY * 1.5));
    if (mag != 0) {
      sys->pushEvent(std::make_unique<GHOST_EventTrackpad>(sys->getMilliSeconds(),
                                                           sys->main_window_,
                                                           GHOST_kTrackpadEventMagnify,
                                                           sys->cursor_x_,
                                                           sys->cursor_y_,
                                                           mag,
                                                           0,
                                                           false));
      sys->has_pending_events_ = true;
    }
    return EM_TRUE;
  }
  int32_t delta = (e->deltaY < 0.0) ? 1 : ((e->deltaY > 0.0) ? -1 : 0);
  if (delta != 0) {
    sys->pushEvent(std::make_unique<GHOST_EventWheel>(
        sys->getMilliSeconds(), sys->main_window_, GHOST_kEventWheelAxisVertical, delta));
    sys->has_pending_events_ = true;
  }
  return EM_TRUE;
}

EM_BOOL GHOST_SystemWeb::onTouch(int eventType, const EmscriptenTouchEvent *e, void *userData)
{
  auto *sys = static_cast<GHOST_SystemWeb *>(userData);
  if (!sys->main_window_) {
    return EM_FALSE;
  }

  const bool is_end = (eventType == EMSCRIPTEN_EVENT_TOUCHEND ||
                       eventType == EMSCRIPTEN_EVENT_TOUCHCANCEL);

  /* touchend/touchcancel are listened on window so drags ending off-canvas still release cleanly;
   * do not swallow touches that did not start on #canvas (e.g. HTML toolbar buttons). */
  if (is_end && sys->touch_active_fingers_ == 0 && !sys->touch_left_down_ &&
      !sys->touch_gesture_active_)
  {
    return EM_FALSE;
  }

  /* Collect currently active touch points (on touchend/touchcancel, Emscripten includes lifted
   * points with isChanged == true alongside remaining active points with isChanged == false). */
  const EmscriptenTouchPoint *active[32];
  int active_count = 0;
  for (int i = 0; i < e->numTouches && i < 32; i++) {
    if (is_end && e->touches[i].isChanged) {
      continue;
    }
    active[active_count++] = &e->touches[i];
  }

  const float dpr = sys->main_window_->getNativePixelSize();
  const uint64_t now_ms = sys->getMilliSeconds();

  if (active_count == 0) {
    sys->releaseTouchPanShift();
    if (sys->touch_left_down_) {
      sys->touch_left_down_ = false;
      sys->buttons_.set(GHOST_kButtonMaskLeft, false);
      sys->pushEvent(std::make_unique<GHOST_EventButton>(now_ms,
                                                         GHOST_kEventButtonUp,
                                                         sys->main_window_,
                                                         GHOST_kButtonMaskLeft,
                                                         GHOST_TABLET_DATA_NONE));
    }
    sys->touch_active_fingers_ = 0;
    sys->touch_gesture_active_ = false;
    sys->touch_single_moved_ = false;
    sys->touch_long_press_fired_ = false;
    sys->has_pending_events_ = true;
    return EM_TRUE;
  }

  if (active_count == 1) {
    sys->releaseTouchPanShift();

    /* After a multi-finger gesture, ignore remaining single finger until all fingers lift so we
     * do not accidentally trigger a click when ending an orbit/pinch. */
    if (sys->touch_gesture_active_) {
      sys->touch_active_fingers_ = 1;
      return EM_TRUE;
    }

    const float fx = float(active[0]->clientX) * dpr;
    const float fy = float(active[0]->clientY) * dpr;
    sys->cursor_x_ = int32_t(fx);
    sys->cursor_y_ = int32_t(fy);
    sys->updateModifiers(e->shiftKey, e->ctrlKey, e->altKey, e->metaKey);

    if (eventType == EMSCRIPTEN_EVENT_TOUCHSTART && !sys->touch_left_down_) {
      sys->touch_single_start_ms_ = emscripten_get_now();
      sys->touch_single_start_x_ = float(active[0]->clientX);
      sys->touch_single_start_y_ = float(active[0]->clientY);
      sys->touch_single_moved_ = false;
      sys->touch_long_press_fired_ = false;

      sys->pushEvent(std::make_unique<GHOST_EventCursor>(now_ms,
                                                         GHOST_kEventCursorMove,
                                                         sys->main_window_,
                                                         sys->cursor_x_,
                                                         sys->cursor_y_,
                                                         GHOST_TABLET_DATA_NONE));
      sys->touch_left_down_ = true;
      sys->buttons_.set(GHOST_kButtonMaskLeft, true);
      sys->pushEvent(std::make_unique<GHOST_EventButton>(now_ms,
                                                         GHOST_kEventButtonDown,
                                                         sys->main_window_,
                                                         GHOST_kButtonMaskLeft,
                                                         GHOST_TABLET_DATA_NONE));
    }
    else if (eventType == EMSCRIPTEN_EVENT_TOUCHMOVE && !sys->touch_long_press_fired_) {
      const float mdx = float(active[0]->clientX) - sys->touch_single_start_x_;
      const float mdy = float(active[0]->clientY) - sys->touch_single_start_y_;
      if ((mdx * mdx + mdy * mdy) > 100.0f) {
        sys->touch_single_moved_ = true;
      }
      sys->pushEvent(std::make_unique<GHOST_EventCursor>(now_ms,
                                                         GHOST_kEventCursorMove,
                                                         sys->main_window_,
                                                         sys->cursor_x_,
                                                         sys->cursor_y_,
                                                         GHOST_TABLET_DATA_NONE));
    }
    sys->touch_active_fingers_ = 1;
    sys->has_pending_events_ = true;
    return EM_TRUE;
  }

  /* Multi-touch gesture (2 fingers = orbit/scroll + pinch zoom; 3+ fingers = Shift+pan). */
  if (sys->touch_left_down_) {
    sys->touch_left_down_ = false;
    sys->buttons_.set(GHOST_kButtonMaskLeft, false);
    sys->pushEvent(std::make_unique<GHOST_EventButton>(now_ms,
                                                       GHOST_kEventButtonUp,
                                                       sys->main_window_,
                                                       GHOST_kButtonMaskLeft,
                                                       GHOST_TABLET_DATA_NONE));
  }
  sys->touch_gesture_active_ = true;
  sys->touch_single_moved_ = true;

  const int n_avg = std::min(active_count, 3);
  float cx = 0.0f;
  float cy = 0.0f;
  for (int i = 0; i < n_avg; i++) {
    cx += float(active[i]->clientX) * dpr;
    cy += float(active[i]->clientY) * dpr;
  }
  cx /= float(n_avg);
  cy /= float(n_avg);

  const float p0x = float(active[0]->clientX) * dpr;
  const float p0y = float(active[0]->clientY) * dpr;
  const float p1x = float(active[1]->clientX) * dpr;
  const float p1y = float(active[1]->clientY) * dpr;
  const float dist = std::hypot(p1x - p0x, p1y - p0y);

  sys->cursor_x_ = int32_t(cx);
  sys->cursor_y_ = int32_t(cy);

  if (active_count >= 3 && !sys->touch_pan_shift_active_) {
    sys->touch_pan_shift_active_ = true;
    sys->modifiers_.set(GHOST_kModifierKeyLeftShift, true);
    char utf8[6] = {0};
    sys->pushEvent(std::make_unique<GHOST_EventKey>(
        now_ms, GHOST_kEventKeyDown, sys->main_window_, GHOST_kKeyLeftShift, false, utf8));
  }
  else if (active_count < 3 && sys->touch_pan_shift_active_) {
    sys->releaseTouchPanShift();
  }

  /* Re-seed centroid & distance whenever finger count changes to prevent sudden jumps. */
  if (sys->touch_active_fingers_ != active_count || eventType == EMSCRIPTEN_EVENT_TOUCHSTART) {
    sys->touch_active_fingers_ = active_count;
    sys->touch_prev_cx_ = cx;
    sys->touch_prev_cy_ = cy;
    sys->touch_prev_dist_ = dist;
    sys->touch_scroll_rem_x_ = 0.0f;
    sys->touch_scroll_rem_y_ = 0.0f;
    sys->touch_magnify_rem_ = 0.0f;
    sys->pushEvent(std::make_unique<GHOST_EventCursor>(now_ms,
                                                       GHOST_kEventCursorMove,
                                                       sys->main_window_,
                                                       sys->cursor_x_,
                                                       sys->cursor_y_,
                                                       GHOST_TABLET_DATA_NONE));
    sys->has_pending_events_ = true;
    return EM_TRUE;
  }

  if (eventType == EMSCRIPTEN_EVENT_TOUCHMOVE) {
    const float dx = (cx - sys->touch_prev_cx_) + sys->touch_scroll_rem_x_;
    const float dy = (cy - sys->touch_prev_cy_) + sys->touch_scroll_rem_y_;
    const int32_t whole_dx = int32_t(std::trunc(dx));
    const int32_t whole_dy = int32_t(std::trunc(dy));
    sys->touch_scroll_rem_x_ = dx - float(whole_dx);
    sys->touch_scroll_rem_y_ = dy - float(whole_dy);

    if (whole_dx != 0 || whole_dy != 0) {
      sys->pushEvent(std::make_unique<GHOST_EventTrackpad>(now_ms,
                                                           sys->main_window_,
                                                           GHOST_kTrackpadEventScroll,
                                                           sys->cursor_x_,
                                                           sys->cursor_y_,
                                                           whole_dx,
                                                           whole_dy,
                                                           true));
    }

    if (active_count == 2 && sys->touch_prev_dist_ > 1.0f) {
      const float scale_delta = (dist - sys->touch_prev_dist_) / std::max(sys->touch_prev_dist_, 40.0f);
      const float mag_f = scale_delta * 200.0f + sys->touch_magnify_rem_;
      const int32_t whole_mag = int32_t(std::trunc(mag_f));
      sys->touch_magnify_rem_ = mag_f - float(whole_mag);
      if (whole_mag != 0) {
        sys->pushEvent(std::make_unique<GHOST_EventTrackpad>(now_ms,
                                                             sys->main_window_,
                                                             GHOST_kTrackpadEventMagnify,
                                                             sys->cursor_x_,
                                                             sys->cursor_y_,
                                                             whole_mag,
                                                             0,
                                                             false));
      }
    }

    sys->touch_prev_cx_ = cx;
    sys->touch_prev_cy_ = cy;
    sys->touch_prev_dist_ = dist;
    sys->has_pending_events_ = true;
  }

  return EM_TRUE;
}

EM_BOOL GHOST_SystemWeb::onKey(int eventType, const EmscriptenKeyboardEvent *e, void *userData)
{
  auto *sys = static_cast<GHOST_SystemWeb *>(userData);
  if (!sys->main_window_) {
    return EM_FALSE;
  }
  sys->updateModifiers(e->shiftKey, e->ctrlKey, e->altKey, e->metaKey);
  GHOST_TKey key = dom_code_to_ghost_key(e->code, e->key);
  if (key == GHOST_kKeyUnknown) {
    return EM_FALSE;
  }
  const bool is_down = (eventType == EMSCRIPTEN_EVENT_KEYDOWN);
  char utf8[6] = {0};
  if (is_down && e->key[0] != '\0' && e->key[1] == '\0') {
    utf8[0] = e->key[0];
  }
  sys->pushEvent(std::make_unique<GHOST_EventKey>(
      sys->getMilliSeconds(),
      is_down ? GHOST_kEventKeyDown : GHOST_kEventKeyUp,
      sys->main_window_,
      key,
      e->repeat != 0,
      utf8));
  sys->has_pending_events_ = true;
  return EM_TRUE;
}

EM_BOOL GHOST_SystemWeb::onResize(int /*eventType*/, const EmscriptenUiEvent * /*e*/, void *userData)
{
  auto *sys = static_cast<GHOST_SystemWeb *>(userData);
  if (!sys->main_window_) {
    return EM_FALSE;
  }
  uint32_t w = 0, h = 0;
  sys->getMainDisplayDimensions(w, h);
  sys->main_window_->handleCanvasResize(w, h);
  sys->pushEvent(
      std::make_unique<GHOST_Event>(sys->getMilliSeconds(), GHOST_kEventWindowSize, sys->main_window_));
  sys->has_pending_events_ = true;
  return EM_FALSE;
}
