#pragma once

#include <string.h>
#include "road.h"

// Scripted hints refresh every CLOCK ticks; learned, random and delayed-map packets at 1 Hz.
enum { CONTROL_HZ = 20, SUBSTEPS = 5, CLOCK = 8, SENDER_CLOCK = CONTROL_HZ, TIMEOUT = 60 * CONTROL_HZ,
       MAP_POINTS = 29, MAP_SIZE = 2 * MAP_POINTS + 1, LOCAL_SIZE = RAYS + 4,
       DRIVER_SIZE = LOCAL_SIZE + 16 + 1, PREVIEW_SIZE = LOCAL_SIZE + MAP_SIZE + 1 };
enum RallyMode { LOCAL, LEARNED, BRAKE, PACE, FULL, DELAYED, COIN };
enum RallyStatus { RUNNING, FINISHED, OFFROAD, TIMED_OUT, STALLED };
// The original three IDs are fixed-acceleration controls. The others are
// effective power at the wheels in kW, also used by the Ocean configuration.
enum RallyCar { CAR_STOCK, CAR_HIGH_LIMIT, CAR_BOOST,
                CAR_60KW = 60, CAR_120KW = 120, CAR_180KW = 180, CAR_240KW = 240 };
enum { RALLY_MASS_KG = 1400 };
// Fixed sensor units across cars: existing policies must see the same number at
// the same physical speed. Values above 1 are valid, not clipped.
enum { SPEED_UNIT = 40, STOCK_LIMIT = 40, HIGH_LIMIT = 100 };

typedef struct {
    int mode, bits, delay; // delay in driver ticks, independent of packet cadence
    float time_penalty;
    int strong_finish; // terminal reward +25/-15 instead of +10/-5
    int car;
    int road_profile;
} RallyConfig;

static inline int rally_config(RallyConfig *cfg, int mode, int bits, int delay_ms, int car, int road_profile) {
    if (road_profile != ROAD_CLASSIC && road_profile != ROAD_SPRINT) return 0;
    if ((car < CAR_STOCK || car > CAR_BOOST) &&
        car != CAR_60KW && car != CAR_120KW && car != CAR_180KW && car != CAR_240KW) return 0;
    cfg->car = car;
    cfg->road_profile = road_profile;
    if (delay_ms != 0 && delay_ms != 100 && delay_ms != 200 && delay_ms != 400) return 0;
    if (mode < LOCAL || mode > COIN) return 0;
    if (bits != 0 && bits != 1 && bits != 2 && bits != 4) return 0;
    if (mode == LEARNED && !bits) return 0;
    if ((mode == BRAKE || mode == COIN) && bits != 1) return 0;
    if (mode == PACE && bits < 2) return 0;
    if ((mode == LOCAL || mode == FULL || mode == DELAYED) && bits) return 0;
    cfg->mode = mode;
    cfg->bits = bits;
    cfg->delay = delay_ms / (1000 / CONTROL_HZ);
    cfg->time_penalty = 0.01f;
    cfg->strong_finish = 0;
    return 1;
}

typedef struct {
    Point pos;
    float angle, speed, lateral, yaw, wheel;
} Car;

typedef struct {
    float map[MAP_SIZE];
    int tick, symbol;
} Note;

typedef struct {
    Road road;
    RallyConfig cfg;
    Car car;
    float progress, best;
    int tick, last_advance, status;
    uint32_t coin_rng;
    Note notes[2]; // At most one packet in flight, one on the dashboard.
} Rally;

// A normalized map in the snapshot's own coordinate frame, never updated in transit.
static inline void rally_map(const Rally *r, float *map) {
    Point fwd = forward(r->car.angle);
    for (int i = 0; i < MAP_POINTS; ++i) {
        Point d = sub(road_at(&r->road, r->progress + i * 5), r->car.pos);
        map[2*i] = cross(fwd, d) / PREVIEW_M;
        map[2*i+1] = dot(fwd, d) / PREVIEW_M;
    }
    map[MAP_SIZE-1] = r->car.speed / SPEED_UNIT;
}

// Handwritten baselines read exactly the same sampled map and speed as a learned sender.
// Estimate a braking envelope from triples of points, not from the route generator.
static inline int rally_hint(const float *map, const RallyConfig *cfg) {
    int bits = cfg->bits;
    float speed = map[MAP_SIZE-1] * SPEED_UNIT;
    // Retain the original teacher in stock trials. Otherwise only a bend,
    // not nearing a mechanical speed limiter on a straight, warrants braking.
    float limit2 = cfg->car == CAR_STOCK ? STOCK_LIMIT * STOCK_LIMIT : INFINITY;
    int right = 0;
    for (int i = 1; i < MAP_POINTS - 1; ++i) {
        const float *p = map + 2*i;
        Point a = xy(p[0]-p[-2], p[1]-p[-1]);
        Point b = xy(p[2]-p[0], p[3]-p[1]);
        float curvature = -cross(a, b) * (PREVIEW_M * PREVIEW_M / 125.0f);
        if (fabsf(curvature) < 0.001f) continue;
        float room = fmaxf(0, 5*i - 0.8f * speed - 5);
        float candidate = 5.0f / fabsf(curvature) + 2 * 6.0f * room;
        if (candidate < limit2) {
            limit2 = candidate;
            right = curvature > 0;
        }
    }
    float limit = sqrtf(limit2);
    if (bits == 1) return speed + 2 > limit;
    // 2 bits: clear, ease off, tight left, tight right. 4 bits: speed band and direction.
    if (bits == 2) return limit >= 26 ? 0 : limit >= 16 ? 1 : 2 + right;
    return 2 * (int)clip((limit - 9) / 4, 0, 7) + right;
}

// Never shorter than the longest delay, so two slots hold every undelivered packet.
static inline int rally_clock(const Rally *r) {
    int mode = r->cfg.mode;
    return mode == LEARNED || mode == DELAYED || mode == COIN ? SENDER_CLOCK : CLOCK;
}

static inline Note *rally_latest(Rally *r) { return &r->notes[(r->tick / rally_clock(r)) & 1]; }

static inline const Note *rally_received(const Rally *r) {
    if (r->cfg.mode == LOCAL || r->tick < r->cfg.delay) return NULL;
    return &r->notes[((r->tick - r->cfg.delay) / rally_clock(r)) & 1];
}

static inline int rally_due(const Rally *r) {
    return r->cfg.mode == LEARNED && r->tick % SENDER_CLOCK == 0;
}

static inline void rally_capture(Rally *r) {
    if (r->tick % rally_clock(r) || r->cfg.mode == FULL) return;
    Note *n = rally_latest(r);
    n->tick = r->tick;
    if (r->cfg.mode == COIN) {
        n->symbol = (int)(road_rand(&r->coin_rng) >> 31);
        return;
    }
    rally_map(r, n->map);
    n->symbol = (r->cfg.mode == PACE || r->cfg.mode == BRAKE) ? rally_hint(n->map, &r->cfg) : -1;
}

static inline void rally_restart(Rally *r, RallyConfig cfg, uint32_t seed) {
    // Separate stream: replay a road's coin flips regardless of batching or policy.
    r->coin_rng = seed ^ 0xa511e9b3u;
    r->cfg = cfg;
    Car start = {xy(0, 0), 0, 12, 0, 0, 0};
    r->car = start;
    r->tick = r->last_advance = 0;
    r->progress = r->best = 0;
    r->status = RUNNING;
    rally_capture(r);
}

static inline void rally_reset(Rally *r, RallyConfig cfg, uint32_t seed, int mirror) {
    road_generate(&r->road, seed, mirror, cfg.road_profile);
    rally_restart(r, cfg, seed);
}

// Call after the sender acts and before the driver acts, including for zero latency.
// Age -1 distinguishes startup from receiving symbol 0. No planner features reach
// the driver except in the explicitly uncompressed FULL and DELAYED controls.
static inline void rally_listen(Rally *r, int symbol, float *obs, Point *endpoints) {
    if (rally_due(r)) rally_latest(r)->symbol = symbol;
    const Car *c = &r->car;
    road_rays(&r->road, c->pos, forward(c->angle), r->progress, obs, endpoints);
    obs[7] = c->speed / SPEED_UNIT;
    obs[8] = c->lateral / 10;
    obs[9] = c->yaw;
    obs[10] = c->wheel / 0.45f;
    float *message = obs + LOCAL_SIZE;
    if (r->cfg.mode == FULL) {
        rally_map(r, message);
        message[MAP_SIZE] = 0;
        return;
    }
    const Note *n = rally_received(r);
    int width = r->cfg.mode == DELAYED ? MAP_SIZE : 16;
    if (n && r->cfg.mode == DELAYED) {
        memcpy(message, n->map, sizeof(n->map));
    } else {
        memset(message, 0, width * sizeof(float));
        if (n && (unsigned)n->symbol < (1u << r->cfg.bits)) message[n->symbol] = 1;
    }
    message[width] = n ? (r->tick - n->tick) / (float)CONTROL_HZ : -1;
}

// Planar bicycle with saturated slip forces on the front and rear axles. Motor
// and brake demand share the same friction budget as cornering. No reverse gear.
static inline void rally_integrate(Car *c, float steer, float pedal, int car) {
    const float dt = 1.0f / (CONTROL_HZ * SUBSTEPS), arm = 1.3f;
    c->wheel += clip(0.45f * steer - c->wheel, -1.2f * dt, 1.2f * dt);
    int powered = car >= CAR_60KW;
    float tire = powered ? 10.5f : 9.5f;
    float limit = powered ? 200.0f / 3.6f : (car == CAR_STOCK ? STOCK_LIMIT : HIGH_LIMIT);
    float ax;
    if (pedal > 0) {
        // P = Fv. Cap launch acceleration; 1 m/s is below the power crossover
        // for even the smallest motor, so the guard only avoids dividing by zero.
        float motor = powered ? fminf(9, (car * 1000.0f / RALLY_MASS_KG) / fmaxf(c->speed, 1))
                              : (car == CAR_BOOST ? 9 : 6);
        ax = pedal * motor;
    } else {
        ax = pedal * (powered ? 10 : 8);
    }
    float grip = 0.5f * sqrtf(tire * tire - ax * ax);
    float inv_speed = 1.0f / fmaxf(c->speed, 4);
    float front = clip(65 * (c->wheel - (c->lateral + arm * c->yaw) * inv_speed), -grip, grip);
    float rear = clip(-65 * (c->lateral - arm * c->yaw) * inv_speed, -grip, grip);
    float dv = ax - front * c->wheel + c->yaw * c->lateral;
    c->lateral += (front + rear - c->yaw * c->speed) * dt;
    c->speed = clip(c->speed + dv * dt, 0, limit);
    c->yaw += (front - rear) / arm * dt;
    c->angle += c->yaw * dt;
    Point f = forward(c->angle);
    c->pos = add(c->pos, add(mul(f, c->speed * dt), mul(right_of(f), c->lateral * dt)));
}

static inline int rally_offroad(const Rally *r, float d2) {
    // Two 0.95 m radius end caps, 2.6 m apart. Most ticks need only the center bound.
    if (d2 < 2.75f * 2.75f) return 0;
    Point arm = mul(forward(r->car.angle), 1.3f);
    for (int side = -1; side <= 1; side += 2) {
        road_project(&r->road, add(r->car.pos, mul(arm, (float)side)), r->progress, &d2);
        if (d2 > 4.05f * 4.05f) return 1;
    }
    return 0;
}

static inline float rally_step(Rally *r, float steer, float pedal) {
    if (r->status != RUNNING) return 0;
    steer = clip(steer, -1, 1);
    pedal = clip(pedal, -1, 1);
    float prior = r->progress;
    for (int i = 0; i < SUBSTEPS; ++i) {
        rally_integrate(&r->car, steer, pedal, r->cfg.car);
        float offset2;
        r->progress = road_project(&r->road, r->car.pos, r->progress, &offset2);
        if (r->progress < -5 || rally_offroad(r, offset2)) r->status = OFFROAD;
        else if (r->progress >= STAGE_M) r->status = FINISHED;
        if (r->status) break;
    }
    ++r->tick;
    if (r->progress > r->best + 0.5f) {
        r->best = r->progress;
        r->last_advance = r->tick;
    }
    if (!r->status && r->tick >= TIMEOUT) r->status = TIMED_OUT;
    if (!r->status && r->tick - r->last_advance >= 2 * CONTROL_HZ) r->status = STALLED;
    // The browser also exposes the final frame, which may be a clock edge.
    rally_capture(r);
    // Dense training signal; score evaluation separately by completion and capped time.
    float reward = (r->progress - prior) * 0.1f - r->cfg.time_penalty;
    if (r->status == FINISHED) reward += r->cfg.strong_finish ? 25.0f : 10.0f;
    else if (r->status) reward -= r->cfg.strong_finish ? 15.0f : 5.0f;
    return reward;
}
