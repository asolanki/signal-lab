#include <stdlib.h>
#include "sim.h"

// Three phases per tick: planner snapshot -> listen -> drive. Separating listen
// from step makes zero-latency messages available before sampling the controls.
typedef struct {
    int count;
    RallyConfig cfg;
    Rally *envs;
} Batch;

Batch *rally_batch_create(int n, int mode, int bits, int delay_ms) {
    RallyConfig cfg;
    if (n < 1 || !rally_config(&cfg, mode, bits, delay_ms)) return NULL;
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
