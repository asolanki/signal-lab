#pragma once

// PufferLib 5.0 Ocean entry point. Stock PuffeRL trains one driver against a
// fixed sender. Independent simultaneous PPO policies use src/batch.c instead.
typedef float obs_t;
#include "pufferenv.h"
#include "sim.h"

#define OBS_SIZE DRIVER_SIZE
#define ACT_SIZES {13, 7}
#define NUM_ATNS 2

struct Log {
    float perf, score, episode_return, episode_length, completion, seconds, n;
};

struct Env {
    Log log;
    Agent agents[1];
    int tag, boundary_reached, num_agents;
    unsigned int rng;
    Rally race;
    float total_reward;
};

void puf_init(Env *env, Dict *kwargs) {
    int bits = (int)dict_get(kwargs, "bits");
    int mode = bits == 0 ? LOCAL : bits == 1 ? BRAKE : PACE;
    if (!rally_config(&env->race.cfg, mode, bits, (int)dict_get(kwargs, "delay_ms"),
                      (int)dict_get(kwargs, "car"), (int)dict_get(kwargs, "road_profile"))) {
        fprintf(stderr, "rally: expected bits 0/1/2/4, delay_ms 0/100/200/400, car 0/1/2/60/120/180/240, road_profile 0/1\n");
        exit(EXIT_FAILURE);
    }
    env->num_agents = 1;
    env->agents[0].policy = 0;
    env->agents[0].action_mask = NULL;
}

void puf_reset(Env *env) {
    env->total_reward = 0;
    rally_reset(&env->race, env->race.cfg, road_rand(&env->rng), 0);
    rally_listen(&env->race, -1, env->agents[0].observations, NULL);
}

void puf_step(Env *env) {
    Agent *agent = &env->agents[0];
    Rally *r = &env->race;
    float steer = (agent->actions[0] - 6) / 6;
    float pedal = (agent->actions[1] - 3) / 3;
    agent->rewards[0] = rally_step(r, steer, pedal);
    env->total_reward += agent->rewards[0];
    agent->terminals[0] = r->status != RUNNING;
    if (r->status == RUNNING) {
        rally_listen(r, -1, agent->observations, NULL);
        return;
    }
    float seconds = (r->status == FINISHED ? r->tick : TIMEOUT) / (float)CONTROL_HZ;
    env->log.perf += r->best / STAGE_M;
    env->log.score += TIMEOUT / CONTROL_HZ - seconds;
    env->log.episode_return += env->total_reward;
    env->log.episode_length += r->tick;
    env->log.completion += r->status == FINISHED;
    env->log.seconds += seconds;
    env->log.n++;
    puf_reset(env);
}

void puf_log(Log *log, Dict *out) {
    dict_set(out, "perf", log->perf);
    dict_set(out, "score", log->score);
    dict_set(out, "episode_return", log->episode_return);
    dict_set(out, "episode_length", log->episode_length);
    dict_set(out, "completion", log->completion);
    dict_set(out, "seconds", log->seconds);
    dict_set(out, "n", log->n);
}

static inline Vector2 rally_screen(Point point, Point origin) {
    Vector2 p = {480 + 6 * (point.x - origin.x), 360 + 6 * (point.y - origin.y)};
    return p;
}

void puf_render(Env *env) {
    if (!IsWindowReady()) {
        InitWindow(960, 720, "Signal Lab / Rally");
        SetTargetFPS(CONTROL_HZ);
    }
    if (WindowShouldClose()) exit(0);
    Rally *r = &env->race;
    Point center = r->car.pos;
    Point *path = r->road.center + LEAD_IN;
    int first = (int)fmaxf(0, r->progress - 90);
    int last = (int)fminf(STAGE_M, r->progress + 90);
    BeginDrawing();
    ClearBackground(BLACK);
    for (int i = first; i < last; ++i) {
        DrawLineEx(rally_screen(path[i], center), rally_screen(path[i+1], center), 60, DARKGRAY);
    }
    Point ends[RAYS];
    float distances[RAYS];
    road_rays(&r->road, center, forward(r->car.angle), r->progress, distances, ends);
    Vector2 car = rally_screen(center, center);
    for (int i = 0; i < RAYS; ++i) DrawLineEx(car, rally_screen(ends[i], center), 1, SKYBLUE);
    Rectangle body = {480, 360, 11, 26};
    Vector2 pivot = {5.5f, 13};
    DrawRectanglePro(body, pivot, r->car.angle * RAD2DEG, ORANGE);
    DrawText(TextFormat("%.0f MPH    %.0f / %d m", r->car.speed / 0.44704, r->progress, STAGE_M), 16, 16, 20, WHITE);
    EndDrawing();
    puf_web_vsync();
}

void puf_close(Env *env) {
    (void)env;
    if (IsWindowReady()) CloseWindow();
}
