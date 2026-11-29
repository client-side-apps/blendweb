/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "gpu_immediate_private.hh"

#include <vector>

namespace blender::gpu {

class WGPUImmediate : public Immediate {
 public:
  WGPUImmediate() = default;
  ~WGPUImmediate() override = default;

  uchar *begin() override;
  void end() override;

 private:
  std::vector<uchar> staging_;
};

}  // namespace blender::gpu
