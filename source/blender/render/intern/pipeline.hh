/* SPDX-FileCopyrightText: 2006 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup render
 */

#pragma once

namespace blender {

struct Render;
struct RenderData;
struct RenderLayer;
struct RenderResult;

RenderLayer *render_get_single_layer(Render *re, RenderResult *rr);
void render_copy_renderdata(RenderData *to, const RenderData *from);

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
void RE_engine_render_emscripten_finish(Render *re, bool canceled);
#endif

}  // namespace blender
