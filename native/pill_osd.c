// Zero-VRAM native Wayland layer-shell monochrome "pill" microphone OSD for Blood Whisperer.
// Uses pure wayland-client + wlr-layer-shell + memfd SHM (no GTK, no Vulkan, ~1 MB RAM, 0 MB VRAM).
//
// Pill geometry, 13-bar layout, AutoGain, processing wave, error blink, and checkmark success
// morph animation ported from hyprwhspr's PillVisualization (MIT License, Copyright (c) 2025 goodroot).

#define _GNU_SOURCE
#include <wayland-client.h>
#include "protocols/wlr-layer-shell-client-protocol.h"

#include <math.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Exact PillVisualization dimensions (logical px)
#define SURF_W 134
#define SURF_H 50
#define PILL_W 126.0f
#define PILL_H 42.0f
#define PILL_SCALE 2
#define BUF_W (SURF_W * PILL_SCALE)
#define BUF_H (SURF_H * PILL_SCALE)

#define NUM_BARS 13
#define BAR_WIDTH 3.0f
#define BAR_GAP 3.0f
#define MIN_HEIGHT 3.0f
#define MAX_HEIGHT 22.0f
#define NOISE_GATE 0.006f
#define INPUT_GAIN 18.0f

// AutoGain constants (matching hyprwhspr AutoGain)
#define AG_TARGET_PEAK 0.7f
#define AG_MAX_GAIN 80.0f
#define AG_NOISE_FLOOR 0.002f
#define AG_GATE_FRACTION 0.2f

// Modes: 1 = RECORDING, 2 = PROCESSING, 3 = SUCCESS (checkmark morph + fade), 4 = ERROR
static const float k_check_offsets[NUM_BARS] = {
    0.0f, 0.0f, 0.0f, -1.0f, 1.5f, 4.0f, 6.5f,
    3.0f, -0.5f, -4.0f, -7.5f, 0.0f, 0.0f
};
static const float k_check_opacity[NUM_BARS] = {
    0.0f, 0.0f, 0.0f, 0.45f, 0.70f, 0.92f, 1.0f,
    1.0f, 1.0f, 0.95f, 0.72f, 0.0f, 0.0f
};

typedef struct {
    struct wl_display *display;
    struct wl_registry *registry;
    struct wl_compositor *compositor;
    struct wl_shm *shm;
    struct zwlr_layer_shell_v1 *layer_shell;
    struct wl_surface *surface;
    struct zwlr_layer_surface_v1 *layer_surface;
    struct wl_buffer *buffer;
    uint32_t *pixels;
    size_t shm_size;
    int configured;
    int visible;
    int closed;
    int unsupported;

    int mode;
    double last_update_s;
    double state_changed_s;
    float anim_phase;
    float ag_envelope;
    float bar_heights[NUM_BARS];
} PillOsd;

static PillOsd g_osd = {0};

static double mono_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void registry_global(void *data, struct wl_registry *reg, uint32_t name,
                            const char *iface, uint32_t version) {
    PillOsd *o = (PillOsd *)data;
    if (strcmp(iface, wl_compositor_interface.name) == 0) {
        uint32_t v = version < 4 ? version : 4;
        o->compositor = (struct wl_compositor *)wl_registry_bind(reg, name, &wl_compositor_interface, v);
    } else if (strcmp(iface, wl_shm_interface.name) == 0) {
        o->shm = (struct wl_shm *)wl_registry_bind(reg, name, &wl_shm_interface, 1);
    } else if (strcmp(iface, zwlr_layer_shell_v1_interface.name) == 0) {
        uint32_t v = version < 4 ? version : 4;
        o->layer_shell = (struct zwlr_layer_shell_v1 *)wl_registry_bind(reg, name, &zwlr_layer_shell_v1_interface, v);
    }
}

static void registry_remove(void *data, struct wl_registry *reg, uint32_t name) {
    (void)data; (void)reg; (void)name;
}

static const struct wl_registry_listener reg_listener = {
    .global = registry_global,
    .global_remove = registry_remove,
};

static void layer_configure(void *data, struct zwlr_layer_surface_v1 *surf,
                            uint32_t serial, uint32_t w, uint32_t h) {
    (void)w; (void)h;
    PillOsd *o = (PillOsd *)data;
    zwlr_layer_surface_v1_ack_configure(surf, serial);
    o->configured = 1;
}

static void layer_closed(void *data, struct zwlr_layer_surface_v1 *surf) {
    (void)surf;
    PillOsd *o = (PillOsd *)data;
    o->visible = 0;
    o->closed = 1;
}

static const struct zwlr_layer_surface_v1_listener layer_listener = {
    .configure = layer_configure,
    .closed = layer_closed,
};

static inline uint32_t blend_over_f(uint32_t dst, float sr, float sg, float sb, float sa) {
    if (sa <= 0.0005f) return dst;
    if (sa > 1.0f) sa = 1.0f;
    float da = ((dst >> 24) & 0xFF) / 255.0f;
    float dr = ((dst >> 16) & 0xFF) / 255.0f;
    float dg = ((dst >> 8) & 0xFF) / 255.0f;
    float db = (dst & 0xFF) / 255.0f;
    float inv = 1.0f - sa;
    float oa = sa + da * inv;
    float or_ = sr * sa + dr * inv;
    float og_ = sg * sa + dg * inv;
    float ob_ = sb * sa + db * inv;
    uint32_t ia = (uint32_t)(fminf(1.0f, oa) * 255.0f + 0.5f);
    uint32_t ir = (uint32_t)(fminf(1.0f, or_) * 255.0f + 0.5f);
    uint32_t ig = (uint32_t)(fminf(1.0f, og_) * 255.0f + 0.5f);
    uint32_t ib = (uint32_t)(fminf(1.0f, ob_) * 255.0f + 0.5f);
    return (ia << 24) | (ir << 16) | (ig << 8) | ib;
}

static inline float sd_rounded_box(float px, float py, float cx, float cy, float hx, float hy, float r) {
    float qx = fabsf(px - cx) - (hx - r);
    float qy = fabsf(py - cy) - (hy - r);
    float ox = fmaxf(qx, 0.0f);
    float oy = fmaxf(qy, 0.0f);
    return sqrtf(ox * ox + oy * oy) + fminf(fmaxf(qx, qy), 0.0f) - r;
}

static void update_state_and_bars(PillOsd *o, int mode, const float *buckets, int has_buckets, float fallback_level) {
    double now = mono_now_s();
    if (o->last_update_s <= 0.0) o->last_update_s = now;
    float dt = (float)(now - o->last_update_s);
    if (dt < 0.001f) dt = 0.001f;
    if (dt > 0.05f) dt = 0.05f;
    o->last_update_s = now;

    if (mode != o->mode) {
        o->mode = mode;
        o->state_changed_s = now;
        o->anim_phase = 0.0f;
        if (mode == 1) {
            o->ag_envelope = 0.0f;
        }
    }

    o->anim_phase = fmodf(o->anim_phase + dt * 7.2f, (float)(2.0 * M_PI));

    float target[NUM_BARS];
    if (mode == 1) {
        float audio[NUM_BARS];
        float peak = 0.0f;
        int any_nz = 0;
        if (has_buckets && buckets) {
            for (int i = 0; i < NUM_BARS; i++) {
                float v = fabsf(buckets[i]);
                audio[i] = v;
                if (v > peak) peak = v;
                if (v > 0.0f) any_nz = 1;
            }
        }
        float gain = INPUT_GAIN;
        float gate = NOISE_GATE;
        if (any_nz) {
            // Frame-rate-independent equivalent of RELEASE=0.995 at 60 FPS
            float release = powf(0.995f, dt * 60.0f);
            if (peak > o->ag_envelope) o->ag_envelope = peak;
            else o->ag_envelope *= release;

            if (o->ag_envelope > AG_NOISE_FLOOR) {
                float g = AG_TARGET_PEAK / o->ag_envelope;
                if (g < INPUT_GAIN) g = INPUT_GAIN;
                if (g > AG_MAX_GAIN) g = AG_MAX_GAIN;
                gain = g;
                float rg = o->ag_envelope * AG_GATE_FRACTION;
                gate = rg < NOISE_GATE ? rg : NOISE_GATE;
            }
        } else {
            float fl = fmaxf(0.0f, fallback_level);
            for (int i = 0; i < NUM_BARS; i++) audio[i] = fl;
        }

        for (int i = 0; i < NUM_BARS; i++) {
            float pos = (float)i / (float)(NUM_BARS - 1);
            float gated = fmaxf(audio[i] - gate, 0.0f) * gain;
            if (gated > 1.0f) gated = 1.0f;
            float energy = sqrtf(gated);
            float center_env = 0.62f + 0.38f * sinf((float)M_PI * pos);
            target[i] = energy * center_env;
        }
    } else if (mode == 2) {
        for (int i = 0; i < NUM_BARS; i++) {
            float pos = (float)i / (float)(NUM_BARS - 1);
            float wave = 0.5f + 0.5f * sinf(o->anim_phase - pos * 2.6f * (float)M_PI);
            float second = 0.5f + 0.5f * sinf(o->anim_phase * 0.72f + pos * 1.7f * (float)M_PI);
            target[i] = 0.16f + 0.70f * (0.72f * wave + 0.28f * second);
        }
    } else if (mode == 4) {
        float blink = 0.25f + 0.75f * fabsf(sinf(o->anim_phase * 2.5f));
        for (int i = 0; i < NUM_BARS; i++) target[i] = blink;
    } else {
        // SUCCESS (mode == 3)
        for (int i = 0; i < NUM_BARS; i++) target[i] = 0.18f;
    }

    float rise = 1.0f - expf(-dt * 18.0f);
    float fall = 1.0f - expf(-dt * 9.0f);
    for (int i = 0; i < NUM_BARS; i++) {
        float blend = target[i] > o->bar_heights[i] ? rise : fall;
        o->bar_heights[i] += (target[i] - o->bar_heights[i]) * blend;
    }
}

static void render_pill(PillOsd *o) {
    if (!o->pixels) return;

    double elapsed = mono_now_s() - o->state_changed_s;
    float alpha = 1.0f;
    float morph = 0.0f;
    if (o->mode == 3) {
        float t = (float)(elapsed / 0.22);
        if (t > 1.0f) t = 1.0f;
        if (t < 0.0f) t = 0.0f;
        float omt = 1.0f - t;
        morph = 1.0f - omt * omt * omt;
        if (elapsed > 0.72) {
            alpha = 1.0f - (float)((elapsed - 0.72) / 0.28);
            if (alpha < 0.0f) alpha = 0.0f;
        }
    }

    // Logical coordinates (matching hyprwhspr _pill_geometry)
    float pill_x = ((float)SURF_W - PILL_W) * 0.5f;
    float pill_y = ((float)SURF_H - PILL_H) * 0.5f;
    float pill_cx = pill_x + PILL_W * 0.5f;
    float pill_cy = pill_y + PILL_H * 0.5f;
    float pill_hx = PILL_W * 0.5f;
    float pill_hy = PILL_H * 0.5f;
    float pill_rad = pill_hy;

    float total_w = (float)NUM_BARS * BAR_WIDTH + (float)(NUM_BARS - 1) * BAR_GAP;
    float start_x = pill_cx - total_w * 0.5f;

    // Precompute per-bar geometry in logical px
    float bar_cx[NUM_BARS], bar_cy[NUM_BARS], bar_hh[NUM_BARS], bar_op[NUM_BARS];
    float bar_hw = BAR_WIDTH * 0.5f;
    float err_mul = (o->mode == 4) ? (0.55f + 0.45f * fabsf(sinf(o->anim_phase * 2.5f))) : 1.0f;
    for (int i = 0; i < NUM_BARS; i++) {
        float hn = fminf(1.0f, fmaxf(0.0f, o->bar_heights[i]));
        float bh = MIN_HEIGHT + hn * (MAX_HEIGHT - MIN_HEIGHT);
        float cy = pill_cy;
        float op = 0.94f;
        if (o->mode == 3) {
            bh = bh * (1.0f - morph) + 5.5f * morph;
            cy += k_check_offsets[i] * morph;
            op *= ((1.0f - morph) + k_check_opacity[i] * morph) * alpha;
        } else if (o->mode == 4) {
            op *= err_mul;
        }
        bar_cx[i] = start_x + (float)i * (BAR_WIDTH + BAR_GAP) + bar_hw;
        bar_cy[i] = cy;
        bar_hh[i] = bh * 0.5f;
        bar_op[i] = op;
    }

    const float inv_scale = 1.0f / (float)PILL_SCALE;
    const float aa_px = inv_scale; // 0.5 logical px == 1 physical pixel AA band

    for (int py_i = 0; py_i < BUF_H; py_i++) {
        float py = ((float)py_i + 0.5f) * inv_scale;
        for (int px_i = 0; px_i < BUF_W; px_i++) {
            float px = ((float)px_i + 0.5f) * inv_scale;
            uint32_t col = 0u;

            // 1. Drop shadow offset by +2.0 logical px downward: rgba(0, 0, 0, 0.30 * alpha)
            float ds = sd_rounded_box(px, py, pill_cx, pill_cy + 2.0f, pill_hx, pill_hy, pill_rad);
            if (ds < aa_px) {
                float scov = fminf(1.0f, fmaxf(0.0f, 0.5f - ds / aa_px));
                col = blend_over_f(col, 0.0f, 0.0f, 0.0f, 0.30f * alpha * scov);
            }

            // 2. Pill body: rgba(0.015, 0.015, 0.018, 0.96 * alpha) + 1.0px rim rgba(1, 1, 1, 0.075 * alpha)
            float dp = sd_rounded_box(px, py, pill_cx, pill_cy, pill_hx, pill_hy, pill_rad);
            if (dp < aa_px + 0.75f) {
                float pcov = fminf(1.0f, fmaxf(0.0f, 0.5f - dp / aa_px));
                if (pcov > 0.0f) {
                    col = blend_over_f(col, 0.015f, 0.015f, 0.018f, 0.96f * alpha * pcov);
                }
                // 1.0 logical px stroke centered on boundary (d in [-0.5, +0.5])
                float stroke_d = fabsf(dp) - 0.5f;
                if (stroke_d < aa_px) {
                    float rcov = fminf(1.0f, fmaxf(0.0f, 0.5f - stroke_d / aa_px));
                    col = blend_over_f(col, 1.0f, 1.0f, 1.0f, 0.075f * alpha * rcov);
                }

                // 3. 13 crisp white bars (only inside pill bounding area)
                if (dp < 0.5f) {
                    for (int i = 0; i < NUM_BARS; i++) {
                        if (bar_op[i] <= 0.01f) continue;
                        if (fabsf(px - bar_cx[i]) > bar_hw + aa_px) continue;
                        if (fabsf(py - bar_cy[i]) > bar_hh[i] + aa_px) continue;
                        float br = bar_hw < bar_hh[i] ? bar_hw : bar_hh[i];
                        float bd = sd_rounded_box(px, py, bar_cx[i], bar_cy[i], bar_hw, bar_hh[i], br);
                        if (bd < aa_px) {
                            float bcov = fminf(1.0f, fmaxf(0.0f, 0.5f - bd / aa_px));
                            col = blend_over_f(col, 1.0f, 1.0f, 1.0f, bar_op[i] * bcov);
                        }
                    }
                }
            }

            o->pixels[py_i * BUF_W + px_i] = col;
        }
    }
}

static void drain_wayland_events(PillOsd *o) {
    if (!o->display) return;
    while (wl_display_prepare_read(o->display) != 0) {
        wl_display_dispatch_pending(o->display);
    }
    wl_display_flush(o->display);
    struct pollfd pfd = { .fd = wl_display_get_fd(o->display), .events = POLLIN };
    if (poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN)) {
        wl_display_read_events(o->display);
        wl_display_dispatch_pending(o->display);
    } else {
        wl_display_cancel_read(o->display);
    }
}

void bw_osd_hide(void);

static int ensure_wayland(PillOsd *o) {
    if (o->unsupported) return -1;
    if (o->closed) {
        bw_osd_hide();
    }
    if (o->display && o->surface) return 0;
    o->display = wl_display_connect(NULL);
    if (!o->display) return -1;
    o->registry = wl_display_get_registry(o->display);
    wl_registry_add_listener(o->registry, &reg_listener, o);
    wl_display_roundtrip(o->display);
    if (!o->compositor || !o->shm || !o->layer_shell) {
        // Compositor lacks wlr-layer-shell (e.g. GNOME): disable OSD cleanly instead of retrying 60x/sec
        if (o->layer_shell) zwlr_layer_shell_v1_destroy(o->layer_shell);
        if (o->shm) wl_shm_destroy(o->shm);
        if (o->compositor) wl_compositor_destroy(o->compositor);
        if (o->registry) wl_registry_destroy(o->registry);
        wl_display_disconnect(o->display);
        memset(o, 0, sizeof(*o));
        o->unsupported = 1;
        return -1;
    }

    o->shm_size = (size_t)BUF_W * BUF_H * 4;
    int fd = memfd_create("blood-whisperer-pill", MFD_CLOEXEC);
    if (fd < 0 || ftruncate(fd, (off_t)o->shm_size) < 0) {
        if (fd >= 0) close(fd);
        bw_osd_hide();
        return -1;
    }
    void *mapped = mmap(NULL, o->shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        bw_osd_hide();
        return -1;
    }
    o->pixels = (uint32_t *)mapped;
    struct wl_shm_pool *pool = wl_shm_create_pool(o->shm, fd, (int32_t)o->shm_size);
    o->buffer = pool ? wl_shm_pool_create_buffer(pool, 0, BUF_W, BUF_H, BUF_W * 4, WL_SHM_FORMAT_ARGB8888) : NULL;
    if (pool) wl_shm_pool_destroy(pool);
    close(fd);
    if (!o->buffer) {
        bw_osd_hide();
        return -1;
    }

    o->surface = wl_compositor_create_surface(o->compositor);
    wl_surface_set_buffer_scale(o->surface, PILL_SCALE);
    struct wl_region *empty = wl_compositor_create_region(o->compositor);
    wl_surface_set_input_region(o->surface, empty);
    wl_region_destroy(empty);

    o->layer_surface = zwlr_layer_shell_v1_get_layer_surface(
        o->layer_shell, o->surface, NULL,
        ZWLR_LAYER_SHELL_V1_LAYER_OVERLAY, "blood-whisperer-pill");
    zwlr_layer_surface_v1_set_size(o->layer_surface, SURF_W, SURF_H);
    zwlr_layer_surface_v1_set_anchor(o->layer_surface, ZWLR_LAYER_SURFACE_V1_ANCHOR_BOTTOM);
    // Exact hyprwhspr bottom margin (130px)
    zwlr_layer_surface_v1_set_margin(o->layer_surface, 0, 0, 130, 0);
    zwlr_layer_surface_v1_set_exclusive_zone(o->layer_surface, -1);
    zwlr_layer_surface_v1_set_keyboard_interactivity(o->layer_surface, ZWLR_LAYER_SURFACE_V1_KEYBOARD_INTERACTIVITY_NONE);
    zwlr_layer_surface_v1_add_listener(o->layer_surface, &layer_listener, o);

    wl_surface_commit(o->surface);
    wl_display_roundtrip(o->display);
    if (!o->configured) {
        // Wait one more roundtrip before giving up on configure
        wl_display_roundtrip(o->display);
    }
    if (!o->configured) {
        bw_osd_hide();
        return -1;
    }
    o->visible = 1;
    o->closed = 0;
    o->mode = 0;
    o->last_update_s = 0.0;
    o->ag_envelope = 0.0f;
    memset(o->bar_heights, 0, sizeof(o->bar_heights));
    return 0;
}

void bw_osd_update_buckets(int mode, const float *buckets, int count, float fallback_level) {
    if (ensure_wayland(&g_osd) != 0) return;
    if (!g_osd.configured) return;
    update_state_and_bars(&g_osd, mode, buckets, (buckets && count >= NUM_BARS) ? 1 : 0, fallback_level);
    render_pill(&g_osd);
    wl_surface_attach(g_osd.surface, g_osd.buffer, 0, 0);
    wl_surface_damage_buffer(g_osd.surface, 0, 0, BUF_W, BUF_H);
    wl_surface_commit(g_osd.surface);
    drain_wayland_events(&g_osd);
}

void bw_osd_update(int mode, float level) {
    bw_osd_update_buckets(mode, NULL, 0, level);
}

void bw_osd_hide(void) {
    int keep_unsupported = g_osd.unsupported;
    if (!g_osd.display) {
        memset(&g_osd, 0, sizeof(g_osd));
        g_osd.unsupported = keep_unsupported;
        return;
    }
    if (g_osd.layer_surface) zwlr_layer_surface_v1_destroy(g_osd.layer_surface);
    if (g_osd.surface) wl_surface_destroy(g_osd.surface);
    if (g_osd.buffer) wl_buffer_destroy(g_osd.buffer);
    if (g_osd.pixels) munmap(g_osd.pixels, g_osd.shm_size);
    if (g_osd.layer_shell) zwlr_layer_shell_v1_destroy(g_osd.layer_shell);
    if (g_osd.shm) wl_shm_destroy(g_osd.shm);
    if (g_osd.compositor) wl_compositor_destroy(g_osd.compositor);
    if (g_osd.registry) wl_registry_destroy(g_osd.registry);
    wl_display_flush(g_osd.display);
    wl_display_disconnect(g_osd.display);
    memset(&g_osd, 0, sizeof(g_osd));
    g_osd.unsupported = keep_unsupported;
}
