/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GPU_batch.hh"

namespace blender::gpu {

class WGPUBatch : public Batch {
 public:
  WGPUBatch() = default;
  ~WGPUBatch() override = default;

  void draw(int v_first, int v_count, int i_first, int i_count) override;
  void draw_indirect(gpu::StorageBuf *indirect_buf, intptr_t offset) override;
  void multi_draw_indirect(gpu::StorageBuf *indirect_buf,
                           int count,
                           intptr_t offset,
                           intptr_t stride) override;
};

}  // namespace blender::gpu
