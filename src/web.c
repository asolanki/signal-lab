#include "sim.h"

// Single-instance WASM bridge. JS draws these buffers directly; it doesn't
// reimplement the physics, sensors, packet clock or teacher.
static Rally race;
static float obs[DRIVER_SIZE];
static Point rays[RAYS];
static float map_xy[MAP_POINTS * 2];
static float telemetry[17];
static float steer, pedal, cutoff;

// Approximate the displacement of the corridor from three pairs of edge rays.
// This is a fixed demo controller, not an RL checkpoint. It uses only System 1
// readings and the delivered code, never the live map, track or pending packet.
static void drive(void) {
    float near_error = (obs[6] - obs[0]) * 9.66f;
    float mid_error = (obs[5] - obs[1]) * 5.74f;
    float far_error = (obs[4] - obs[2]) * 2.59f;
    float wheel = 0.048f * near_error + 0.039f * mid_error + 0.048f * far_error;
    steer = clip((wheel - 0.08f * obs[9]) / 0.45f, -1, 1);

    int symbol = -1;
    for (int i = 0; i < (1 << race.cfg.bits); ++i) {
        if (obs[LOCAL_SIZE+i] > 0) symbol = i;
    }
    float target = 12;
    if (symbol >= 0) {
        if (race.cfg.bits == 1) target = symbol ? 10 : 26;
        if (race.cfg.bits == 2) target = symbol == 0 ? 26 : symbol == 1 ? 15 : 10;
        if (race.cfg.bits == 4) target = 9 + 4 * (symbol / 2);
    }
    if (obs[3] < 0.95f || fabsf(mid_error) > 1.1f) target = fminf(target, 11);
    pedal = clip((target - SPEED_UNIT * obs[7]) * 0.65f, -1, 1);
}

static void publish(void) {
    Rally *r = &race;
    const Note *sent = rally_latest(r);
    int symbol = rally_due(r) ? sent->map[MAP_SIZE-2] >= cutoff : -1;
    rally_listen(r, symbol, obs, rays);
    const Note *got = rally_received(r);
    if (r->tick == sent->tick) {
        for (int i = 0; i < 2 * MAP_POINTS; ++i) map_xy[i] = PREVIEW_M * sent->map[i];
    }
    float frame[] = {
        (float)r->tick, (float)r->status, r->car.pos.x, r->car.pos.y,
        r->car.angle - 1.570796327f, r->car.speed, r->car.lateral, r->car.yaw,
        r->car.wheel, steer, pedal, r->progress, (float)sent->tick,
        sent->map[MAP_SIZE-1] * SPEED_UNIT, got ? (float)got->symbol : -1, (float)sent->symbol,
        obs[DRIVER_SIZE-1]
    };
    memcpy(telemetry, frame, sizeof(frame));
}

int reset(uint32_t seed, int bits, int delay, int mirror, int car, int road_profile,
          int learned, float threshold) {
    RallyConfig cfg;
    int mode = learned ? LEARNED : bits == 0 ? LOCAL : bits == 1 ? BRAKE : PACE;
    if (!rally_config(&cfg, mode, bits, delay, car, road_profile)) return 0;
    cutoff = threshold;
    rally_reset(&race, cfg, seed, mirror);
    steer = pedal = 0;
    publish();
    return 1;
}

void step(int manual, float steering, float throttle) {
    if (race.status) return;
    if (manual) {
        steer = clip(steering, -1, 1);
        pedal = clip(throttle, -1, 1);
    } else drive();
    rally_step(&race, steer, pedal);
    publish();
}

const float *frame_ptr(void) { return telemetry; }
const float *obs_ptr(void) { return obs; }
const float *map_ptr(void) { return map_xy; }
const Point *rays_ptr(void) { return rays; }
const Point *road_ptr(void) { return race.road.center + LEAD_IN; }
int road_points(void) { return END_M + 1; }
int stage_length(void) { return STAGE_M; }
