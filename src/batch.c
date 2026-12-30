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

// World-space x, y and heading for recorded replays. Never an agent input.
void rally_batch_poses(const Batch *b, float *poses) {
    for (int i = 0; i < b->count; ++i) {
        const Car *c = &b->envs[i].car;
        poses[3*i] = c->pos.x;
        poses[3*i+1] = c->pos.y;
        poses[3*i+2] = c->angle;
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

// Map-match only the stretch around the car's true station. The lead-in and
// run-out cover this whole window even at the limits of a running episode.
static float local_station(const Rally *r, Point pos) {
    const Point *p = r->road.center + LEAD_IN;
    float lo = r->progress - 12, hi = r->progress + 12;
    float station = r->progress, nearest = INFINITY;
    for (int j = (int)floorf(lo); j < hi; ++j) {
        Point line = sub(p[j + 1], p[j]);
        Point from = sub(pos, p[j]);
        float t = clip(dot(from, line) / dot(line, line), fmaxf(0, lo - j), fminf(1, hi - j));
        Point delta = sub(from, mul(line, t));
        float d2 = dot(delta, delta);
        if (d2 < nearest) {
            nearest = d2;
            station = j + t;
        }
    }
    return station;
}

// Replace only the CHORD sender's XY input in the exported snapshot. The
// simulator, including its packet queue and driver observations, stays intact.
void rally_batch_localize(const Batch *b, const float *errors, float *planner) {
    for (int i = 0; i < b->count; ++i) {
        const Rally *r = &b->envs[i];
        Point pos = add(r->car.pos, xy(errors[2*i], errors[2*i+1]));
        float target = local_station(r, pos) + PREVIEW_M;
        const Point *end = r->road.center + LEAD_IN + END_M;
        Point waypoint = target < END_M ? road_at(&r->road, target)
            : add(*end, mul(sub(*end, end[-1]), target - END_M));
        Point d = sub(waypoint, pos), fwd = forward(r->car.angle);
        float *map = planner + i * MAP_SIZE;
        map[MAP_SIZE-3] = cross(fwd, d) / PREVIEW_M;
        map[MAP_SIZE-2] = dot(fwd, d) / PREVIEW_M;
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

// Clearance in metres, including a learned allowance for gentler bends.
// The sensor horizon is a limit even when every visible sample is straight.
static float clearance(const float *map, float allowance) {
    float room = PREVIEW_M;
    for (int i = 1; i < MAP_POINTS - 1; ++i) {
        const float *p = map + 2*i;
        Point a = xy(p[0]-p[-2], p[1]-p[-1]);
        Point b = xy(p[2]-p[0], p[3]-p[1]);
        float curvature = fabsf(cross(a, b)) * (PREVIEW_M * PREVIEW_M / 125.0f);
        if (curvature < 0.001f) continue;
        float radius = clip(1.0f / curvature, 20, 80);
        room = fminf(room, 5*i + allowance*(radius-20));
    }
    return room;
}

static float margin(const float *g, const float *map, float speed, float travelled) {
    float room = map ? clearance(map, g[5]) : PREVIEW_M;
    return room - travelled - (g[2] + speed*(g[3] + speed*g[4]));
}

static float pedal_adjustment(const Rally *r, const float *g, const float *x) {
    const float *msg = x + LOCAL_SIZE;
    float speed = x[7]*SPEED_UNIT;
    float travelled = 0;
    if (r->cfg.mode == DELAYED) {
        float age = msg[MAP_SIZE];
        if (age < 0) return 0;
        travelled = age * (speed + msg[MAP_SIZE-1]*SPEED_UNIT) * 0.5f;
    }
    float m = margin(g, r->cfg.mode == LOCAL ? NULL : msg, speed, travelled);
    float alpha = clip(0.5f + m / 10, 0, 1);
    return g[0] + alpha*(g[1]-g[0]);
}

// The first three values are the raw sender ABI (raw_sender.py).
enum SearchHead { AFFINE = 0, MIRRORED = 1, CHORD = 2, DIRECT, GOVERNOR };

// XY pairs, optionally followed by speed. A mirrored sender takes the larger
// of the original and reflected logits, with the same learned coefficients.
static int raw_symbol(const float *map, const float *w, int inputs, int head) {
    // A single cutoff replaces the entire affine head, including its bias.
    if (head == CHORD) return hypot(map[MAP_SIZE-3], map[MAP_SIZE-2]) >= w[0];
    if (inputs == 0) return map[MAP_SIZE-2] >= w[0];
    int coords = inputs - (inputs & 1);
    const float *p = map + MAP_SIZE - 1 - coords;
    double lateral = 0, other = 0;
    for (int i = 0; i < coords; i += 2) {
        lateral += (double)w[i]*p[i];
        other += (double)w[i+1]*p[i+1];
    }
    if (inputs & 1) other += (double)w[coords]*p[coords];
    return other + (head == MIRRORED ? fabs(lateral) : lateral) + w[inputs] >= 0;
}

// CMA-ES: each controller races the same road batch. Finish each episode in
// place rather than stepping crashed cars until the slowest candidate finishes.
// Negative ticks mean the budget ran out: never rank a partial generation.
static int race_population(Batch *b, int pop, const float *weights, int count,
                           const uint32_t *seeds, int budget, float *results, int head, int stride) {
    Rally *r = b->envs;
    const int radio = b->cfg.mode == LEARNED;
    int ticks = 0;
    // Common random numbers: generate the road once, reset all car and packet
    // state between candidates. The output stays candidate-major.
    for (int j = 0; j < count; ++j) {
        road_generate(&r->road, seeds[j], 0, b->cfg.road_profile);
        for (int i = 0; i < pop; ++i) {
            const float *w = weights + i*stride;
            rally_restart(r, b->cfg, seeds[j]);
            double reward = 0;
            while (r->status == RUNNING) {
                if (ticks == budget) return -ticks;
                float x[PREVIEW_SIZE];
                int symbol = -1;
                if (rally_due(r)) {
                    const float *map = rally_latest(r)->map;
                    if (head == DIRECT) {
                        const float *p = map + MAP_SIZE - 3; // 140 m point
                        symbol = w[9]*p[0] + w[10]*p[1] + w[11] >= 0;
                    } else if (head == GOVERNOR) {
                        symbol = margin(w+8, map, map[MAP_SIZE-1]*SPEED_UNIT, 0) >= 0;
                    } else {
                        symbol = raw_symbol(map, w+10, stride-11, head);
                    }
                }
                rally_listen(r, symbol, x, NULL);
                float steer = w[0]*(x[1]-x[5]) + w[1]*(x[2]-x[4]);
                float pedal = w[2]*(x[0]+x[6]) + w[3]*(x[1]+x[5]) + w[4]*(x[2]+x[4])
                              + w[5]*x[3] + w[6]*x[7] + w[7];
                if (radio && head == DIRECT) pedal += w[8]*(x[LOCAL_SIZE+1]-x[LOCAL_SIZE]);
                else if (radio) pedal += w[8]*x[LOCAL_SIZE] + w[9]*x[LOCAL_SIZE+1];
                else if (head == GOVERNOR) pedal += pedal_adjustment(r, w+8, x);
                reward += rally_step(r, tanhf(steer), tanhf(pedal));
                ++ticks;
            }
            float *out = results + (i*count + j)*3;
            out[0] = (float)r->status;
            out[1] = (float)r->tick;
            out[2] = (float)reward;
        }
    }
    return ticks;
}

int rally_batch_search(Batch *b, int pop, const float *weights, int count,
                       const uint32_t *seeds, int budget, float *results) {
    return race_population(b, pop, weights, count, seeds, budget, results,
                           DIRECT, b->cfg.mode == LEARNED ? 12 : 8);
}

int rally_batch_govern(Batch *b, int pop, const float *weights, int count,
                       const uint32_t *seeds, int budget, float *results) {
    return race_population(b, pop, weights, count, seeds, budget, results, GOVERNOR, 14);
}

int rally_batch_raw(Batch *b, int pop, const float *weights, int count,
                    const uint32_t *seeds, int budget, float *results, int stride, int head) {
    return race_population(b, pop, weights, count, seeds, budget, results, head, stride);
}
