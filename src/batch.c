#include <stdlib.h>
#include "sim.h"

// Three phases per tick: planner snapshot -> listen -> drive. Separating listen
// from step makes zero-latency messages available before sampling the controls.
typedef struct {
    int count;
    RallyConfig cfg;
    Rally *envs;
} Batch;

Batch *rally_batch_create(int n, int mode, int bits, int delay_ms, float time_penalty,
                          int strong_finish, int car, int road_profile) {
    RallyConfig cfg;
    if (n < 1 || !rally_config(&cfg, mode, bits, delay_ms, car, road_profile)) return NULL;
    if (!isfinite(time_penalty) || time_penalty < 0) return NULL;
    cfg.time_penalty = time_penalty;
    cfg.strong_finish = strong_finish;
    Batch *b = malloc(sizeof(*b));
    if (!b) return NULL;
    b->count = n;
    b->cfg = cfg;
    b->envs = calloc(n, sizeof(*b->envs));
    if (!b->envs) {
        free(b);
        return NULL;
    }
    return b;
}

void rally_batch_free(Batch *b) {
    free(b->envs);
    free(b);
}

static void publish(Rally *r, int i, float *planner, uint8_t *due) {
    due[i] = rally_due(r);
    if (due[i]) memcpy(planner + i * MAP_SIZE, rally_latest(r)->map, sizeof(r->notes[0].map));
}

void rally_batch_reset(Batch *b, const uint32_t *seeds, float *planner, uint8_t *due) {
    for (int i = 0; i < b->count; ++i) {
        Rally *r = &b->envs[i];
        rally_reset(r, b->cfg, seeds[i], 0);
        publish(r, i, planner, due);
    }
}

// Diagnostic intervention immediately after reset. Zero: straight for 600 m.
// Otherwise the sign chooses left/right, magnitude the distance to a 20 m
// radius hairpin. The arc uses the same midpoint integration as road_generate.
void rally_batch_course(Batch *b, const int32_t *entries, float *planner, uint8_t *due) {
    for (int i = 0; i < b->count; ++i) {
        Rally *r = &b->envs[i];
        Point *p = r->road.center + LEAD_IN;
        float start = fabsf((float)entries[i]);
        float curvature = entries[i] == 0 ? 0 : copysignf(1.0f / 20, entries[i]);
        for (int j = 0; j < END_M; ++j) {
            float angle = curvature * clip(j + 0.5f - start, 0, 60);
            p[j + 1] = add(p[j], forward(angle));
        }
        road_edges(&r->road);
        // Replace even the first packet; it must not describe the random road.
        rally_capture(r);
        publish(r, i, planner, due);
    }
}

static float bend(const Point *p) {
    return fabsf(cross(sub(p[0], p[-1]), sub(p[1], p[0])));
}

// Filter unmodified procedural roads, not car observations. At turn-in the
// first change of heading is a half step; the next sample has the full angle.
void rally_batch_approach(int count, const uint32_t *seeds, int approach, int road_profile, float *peak) {
    Road road;
    for (int i = 0; i < count; ++i) {
        road_generate(&road, seeds[i], 0, road_profile);
        const Point *p = road.center + LEAD_IN;
        int straight = 0;
        peak[i] = 0;
        for (int j = 1; j < STAGE_M - 1; ++j) {
            if (bend(p + j) < 0.001f) {
                ++straight;
                continue;
            }
            if (straight >= approach) peak[i] = fmaxf(peak[i], bend(p + j + 1));
            straight = 0;
        }
    }
}

// First actual bend after any generation retries. Northbound starts have x=0.
void rally_batch_openings(const Batch *b, int32_t *lengths) {
    for (int i = 0; i < b->count; ++i) {
        const Point *p = b->envs[i].road.center + LEAD_IN;
        int j = 0;
        while (j < STAGE_M && p[j+1].x == 0) ++j;
        lengths[i] = j;
    }
}

// Diagnostics only, never part of the agent's input. Centerline samples are 1 m apart.
void rally_batch_track(const Batch *b, float *track) {
    for (int i = 0; i < b->count; ++i) {
        const Rally *r = &b->envs[i];
        const Point *p = r->road.center + LEAD_IN + (int)roundf(r->progress);
        track[2*i] = r->progress;
        track[2*i+1] = bend(p);
    }
}

// Supply the same map-based brake rule as the demo, but at the learned
// sender's decision times, before any experimental shuffling or delay.
void rally_batch_warnings(Batch *b, int32_t *symbols) {
    for (int i = 0; i < b->count; ++i) {
        Rally *r = &b->envs[i];
        if (rally_due(r)) symbols[i] = rally_hint(rally_latest(r)->map, &r->cfg);
    }
}

void rally_batch_listen(Batch *b, const int32_t *symbols, float *driver) {
    int stride = b->cfg.mode == FULL || b->cfg.mode == DELAYED ? PREVIEW_SIZE : DRIVER_SIZE;
    for (int i = 0; i < b->count; ++i) {
        Rally *r = &b->envs[i];
        rally_listen(r, rally_due(r) ? symbols[i] : -1, driver + i * stride, NULL);
    }
}

void rally_batch_step(Batch *b, const float *actions, const uint32_t *reset_seeds,
                      float *rewards, uint8_t *status, float *planner, uint8_t *due) {
    for (int i = 0; i < b->count; ++i) {
        Rally *r = &b->envs[i];
        rewards[i] = rally_step(r, actions[2*i], actions[2*i+1]);
        status[i] = (uint8_t)r->status;
        if (r->status) rally_reset(r, b->cfg, reset_seeds[i], 0);
        publish(r, i, planner, due);
    }
}
