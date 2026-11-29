/* SPDX-FileCopyrightText: 2021 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee
 */

#include "BLI_rect.hh"
#include "BLI_time.hh"

#include "DEG_depsgraph_query.hh"

#include "GPU_context.hh"
#include "GPU_framebuffer.hh"
#include "GPU_state.hh"
#include "GPU_texture.hh"
#include "GPU_texture_pool.hh"

#include "IMB_imbuf_types.hh"

#include "ED_screen.hh"
#include "ED_view3d.hh"

#include "DRW_engine.hh"
#include "DRW_render.hh"

#include "RE_engine.h"
#include "RE_pipeline.h"

#include "eevee_engine.h" /* Own include. */

#include "draw_cache.hh"
#include "draw_command.hh"
#include "draw_view_data.hh"

#include "eevee_instance.hh"

namespace blender {

namespace eevee {

DrawEngine *Engine::create_instance()
{
  return new Instance();
}

void Engine::free_static()
{
  ShaderModule::module_free();
}

}  // namespace eevee

using namespace blender::eevee;

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
namespace {

struct EeveePendingReadback {
  RenderPass *rp = nullptr;
  GPUAsyncReadback *rb = nullptr;
};

struct EeveeAsyncRenderState {
  enum Phase {
    SAMPLING,
    WAIT_READBACK,
    DONE,
  } phase = SAMPLING;

  RenderEngine *engine = nullptr;
  Depsgraph *depsgraph = nullptr;
  DRWContext *draw_ctx = nullptr;
  RenderResult *render_result = nullptr;
  RenderLayer *render_layer = nullptr;
  std::string view_name;
  Instance *instance = nullptr;
  Vector<EeveePendingReadback> readbacks;
  bool readback_applied = false;
  double start_time = 0.0;
};

void eevee_async_begin_readback(EeveeAsyncRenderState *st)
{
  Instance *inst = st->instance;
  inst->film.cryptomatte_sort();
  GPU_memory_barrier(GPU_BARRIER_TEXTURE_UPDATE);

  const eViewLayerEEVEEPassType pass_bits = inst->film.enabled_passes_get();
  for (auto i : IndexRange(EEVEE_RENDER_PASS_MAX_BIT + 1)) {
    const eViewLayerEEVEEPassType pass_type = eViewLayerEEVEEPassType(pass_bits & (1 << i));
    if (pass_type == 0) {
      continue;
    }
    Vector<std::string> pass_names = Film::pass_to_render_pass_names(pass_type, inst->view_layer);
    for (int64_t pass_offset : IndexRange(pass_names.size())) {
      RenderPass *rp = RE_pass_find_by_name(
          st->render_layer, pass_names[pass_offset].c_str(), st->view_name.c_str());
      if (!rp) {
        continue;
      }
      gpu::Texture *pass_tx = inst->film.get_pass_texture(pass_type, int(pass_offset));
      if (!pass_tx) {
        continue;
      }
      GPUAsyncReadback *rb = GPU_texture_read_async_begin(pass_tx, Film::pass_is_float3(pass_type));
      if (rb) {
        st->readbacks.append({rp, rb});
      }
    }
  }

  for (ViewLayerAOV &aov : inst->view_layer->aovs) {
    if ((aov.flag & AOV_CONFLICT) != 0) {
      continue;
    }
    RenderPass *rp = RE_pass_find_by_name(st->render_layer, aov.name, st->view_name.c_str());
    if (!rp) {
      continue;
    }
    gpu::Texture *pass_tx = inst->film.get_aov_texture(&aov);
    if (!pass_tx) {
      continue;
    }
    GPUAsyncReadback *rb = GPU_texture_read_async_begin(pass_tx, false);
    if (rb) {
      st->readbacks.append({rp, rb});
    }
  }

  /* Zero vector pass if not rendered (matches Instance::render_read_result). */
  if ((pass_bits & EEVEE_RENDER_PASS_VECTOR) == 0) {
    for (const std::string &vector_pass_name :
         Film::pass_to_render_pass_names(EEVEE_RENDER_PASS_VECTOR, inst->view_layer))
    {
      RenderPass *vector_rp = RE_pass_find_by_name(
          st->render_layer, vector_pass_name.c_str(), st->view_name.c_str());
      if (vector_rp) {
        ImBuf *ibuf = RE_RenderPassEnsureImBuf(vector_rp);
        if (ibuf && ibuf->float_data_for_write()) {
          memset(ibuf->float_data_for_write(),
                 0,
                 sizeof(float) * 4 * vector_rp->rectx * vector_rp->recty);
        }
      }
    }
  }

  st->phase = EeveeAsyncRenderState::WAIT_READBACK;
}

bool eevee_async_step(void *userdata)
{
  auto *st = static_cast<EeveeAsyncRenderState *>(userdata);
  if (!st || !st->instance || !st->engine) {
    return false;
  }

  if (st->phase == EeveeAsyncRenderState::SAMPLING) {
    if (st->instance->render_should_skip()) {
      const char *info_str = st->instance->info_get();
      if (info_str && info_str[0] != '\0') {
        RE_engine_set_error_message(st->engine, info_str);
        st->instance->info_clear_emscripten();
      }
      st->phase = EeveeAsyncRenderState::DONE;
      return false;
    }

    DRW_render_context_enable(st->engine->re);
    st->draw_ctx->resume();
    GPU_viewport(0, 0, int(st->draw_ctx->size[0]), int(st->draw_ctx->size[1]));

    const double frame_start = BLI_time_now_seconds();
    while (!st->instance->sampling.finished() && !RE_engine_test_break(st->engine)) {
      st->instance->samples_in_flight->begin_work();
      st->instance->render_sample_emscripten();
      st->instance->samples_in_flight->end_work();
      GPU_render_step();
      st->instance->sampling.update_time();
      if ((BLI_time_now_seconds() - frame_start) >= 0.025) {
        break;
      }
    }

    const int cur_sample = int(st->instance->sampling.sample_index());
    const int tot_sample = std::max(1, int(st->instance->sampling.sample_count()));
    std::string re_info = "Rendering " + std::to_string(cur_sample) + " / " +
                          std::to_string(tot_sample) + " samples";
    RE_engine_update_stats(st->engine, nullptr, re_info.c_str());
    RE_engine_update_progress(st->engine, float(cur_sample) / float(tot_sample));

    if (st->instance->sampling.finished() || RE_engine_test_break(st->engine)) {
      if (cur_sample > 0) {
        eevee_async_begin_readback(st);
      }
      else {
        st->phase = EeveeAsyncRenderState::DONE;
      }
    }

    GPU_framebuffer_restore();
    st->draw_ctx->suspend();
    DRW_render_context_disable(st->engine->re);

    return st->phase != EeveeAsyncRenderState::DONE;
  }

  if (st->phase == EeveeAsyncRenderState::WAIT_READBACK) {
    for (const EeveePendingReadback &entry : st->readbacks) {
      if (!GPU_texture_read_async_is_ready(entry.rb)) {
        return true;
      }
    }

    for (EeveePendingReadback &entry : st->readbacks) {
      float *pixels = GPU_texture_read_async_finish(entry.rb);
      entry.rb = nullptr;
      if (pixels && entry.rp) {
        BLI_mutex_lock(&st->engine->update_render_passes_mutex);
        RE_pass_set_buffer_data(entry.rp, pixels);
        BLI_mutex_unlock(&st->engine->update_render_passes_mutex);
        st->readback_applied = true;
      }
    }
    st->readbacks.clear();
    const char *info_str = st->instance->info_get();
    if (info_str && info_str[0] != '\0') {
      RE_engine_set_error_message(st->engine, info_str);
      printf("%s", info_str);
      st->instance->info_clear_emscripten();
    }
    st->phase = EeveeAsyncRenderState::DONE;
    return false;
  }

  return false;
}

void eevee_async_finish(void *userdata, bool canceled)
{
  auto *st = static_cast<EeveeAsyncRenderState *>(userdata);
  if (!st) {
    return;
  }

  for (EeveePendingReadback &entry : st->readbacks) {
    if (entry.rb) {
      GPU_texture_read_async_cancel(entry.rb);
      entry.rb = nullptr;
    }
  }
  st->readbacks.clear();

  Render *re = st->engine ? st->engine->re : nullptr;
  if (re) {
    DRW_render_context_enable(re);
  }
  if (st->draw_ctx) {
    st->draw_ctx->resume();
  }

  if (st->engine && st->render_result) {
    RE_engine_end_result(st->engine, st->render_result, canceled && !st->readback_applied, false, false);
    if (st->instance && (!canceled || st->readback_applied)) {
      st->instance->store_metadata(RE_engine_get_result(st->engine));
    }
  }

  delete st->instance;
  st->instance = nullptr;

  GPU_framebuffer_restore();
  gpu::TexturePool::get().reset(true);
  if (st->draw_ctx) {
    st->draw_ctx->release_data();
    delete st->draw_ctx;
    st->draw_ctx = nullptr;
  }
  DRW_cache_free_old_subdiv();
  GPU_render_end();

  if (re) {
    DRW_render_context_disable(re);
  }

  delete st;
}

}  // namespace
#endif

static void eevee_render(RenderEngine *engine, Depsgraph *depsgraph)
{
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
  if (RE_emscripten_async_render_active()) {
    using namespace blender::draw;
    Scene *scene = DEG_get_evaluated_scene(depsgraph);
    ViewLayer *view_layer = DEG_get_evaluated_view_layer(depsgraph);
    Render *render = engine->re;

    GPU_render_begin();

    auto *st = new EeveeAsyncRenderState();
    st->engine = engine;
    st->depsgraph = depsgraph;
    st->start_time = BLI_time_now_seconds();
    st->draw_ctx = new DRWContext(
        DRWContext::RENDER, depsgraph, {engine->resolution_x, engine->resolution_y});
    st->draw_ctx->acquire_data();
    st->draw_ctx->options.draw_background = scene->r.alphamode == R_ADDSKY;

    command::StateSet::set();
    GPU_viewport(0, 0, int(st->draw_ctx->size[0]), int(st->draw_ctx->size[1]));

    st->render_result = RE_engine_begin_result(engine,
                                               0,
                                               0,
                                               int(st->draw_ctx->size[0]),
                                               int(st->draw_ctx->size[1]),
                                               view_layer->name,
                                               nullptr);
    st->render_layer = st->render_result->layers.first();
    RenderView *render_view = st->render_result->views.first();
    const char *viewname = render_view ? render_view->name : "";
    st->view_name = viewname;
    RE_SetActiveRenderView(render, viewname);

    Object *camera_original_ob = RE_GetCamera(render);
    int size[2] = {engine->resolution_x, engine->resolution_y};
    rctf view_rect;
    rcti rect;
    RE_GetViewPlane(render, &view_rect, &rect);
    if (BLI_rcti_is_empty(&rect)) {
      BLI_rcti_init(&rect, 0, int(st->draw_ctx->size[0]), 0, int(st->draw_ctx->size[1]));
    }
    rcti visible_rect = rect;

    st->instance = new Instance();
    st->instance->init(
        size, &rect, &visible_rect, engine, depsgraph, camera_original_ob, st->render_layer);

    GPU_framebuffer_restore();
    st->draw_ctx->suspend();

    REEmscriptenRenderStepper stepper = {};
    stepper.step = eevee_async_step;
    stepper.finish = eevee_async_finish;
    stepper.userdata = st;
    RE_emscripten_register_stepper(stepper);
    return;
  }
#endif

  Instance *instance = nullptr;

  auto eevee_render_to_image = [&](RenderEngine *engine, RenderLayer *layer, const rcti /*rect*/) {
    Render *render = engine->re;
    Object *camera_original_ob = RE_GetCamera(engine->re);
    const char *viewname = RE_GetActiveRenderView(engine->re);
    int size[2] = {engine->resolution_x, engine->resolution_y};

    /* Avoid leaking in the case of multiview. (see #145743) */
    delete instance;
    /* WORKAROUND: Fails if created in the parent scope. Must be because of lack of active
     * `DRWContext`. To be revisited. */
    instance = new Instance();

    rctf view_rect;
    rcti rect;
    RE_GetViewPlane(render, &view_rect, &rect);
    rcti visible_rect = rect;

    instance->init(size, &rect, &visible_rect, engine, depsgraph, camera_original_ob, layer);
    instance->render_frame(engine, layer, viewname);
  };

  auto eevee_store_metadata = [&](RenderResult *render_result) {
    instance->store_metadata(render_result);
  };

  DRW_render_to_image(engine, depsgraph, eevee_render_to_image, eevee_store_metadata);

  delete instance;
}

static void eevee_render_update_passes(RenderEngine *engine, Scene *scene, ViewLayer *view_layer)
{
  Instance::update_passes(engine, scene, view_layer);
}

RenderEngineType DRW_engine_viewport_eevee_type = {
    /*next*/ nullptr,
    /*prev*/ nullptr,
    /*idname*/ "BLENDER_EEVEE",
    /*name*/ N_("EEVEE"),
    /*flag*/ RE_INTERNAL | RE_USE_PREVIEW | RE_USE_STEREO_VIEWPORT | RE_USE_GPU_CONTEXT,
    /*update*/ nullptr,
    /*render*/ &eevee_render,
    /*render_frame_finish*/ nullptr,
    /*draw*/ nullptr,
    /*bake*/ nullptr,
    /*view_update*/ nullptr,
    /*view_draw*/ nullptr,
    /*view_pause*/ nullptr,
    /*view_resume*/ nullptr,
    /*update_script_node*/ nullptr,
    /*update_render_passes*/ &eevee_render_update_passes,
    /*update_custom_camera*/ nullptr,
    /*rna_ext*/
    {
        /*data*/ nullptr,
        /*srna*/ nullptr,
        /*call*/ nullptr,
    },
};

}  // namespace blender
