/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <cstdint>

struct GHOST_WebGPUHandles {
  void *instance = nullptr;
  void *adapter = nullptr;
  void *device = nullptr;
  void *queue = nullptr;
  void *surface = nullptr;
  void *current_texture_view = nullptr;
  uint32_t surface_format = 0;
  uint32_t width = 0;
  uint32_t height = 0;
};

using GHOST_WebGPUInitCallback = void (*)(bool success, void *userdata);

/**
 * Asynchronously requests a browser WebGPU Adapter and Device, then invokes `callback`.
 * Must be called once before `WM_init()` when running interactively in a browser.
 */
void GHOST_WebGPU_InitAsync(GHOST_WebGPUInitCallback callback, void *userdata);
bool GHOST_WebGPU_IsReady();
