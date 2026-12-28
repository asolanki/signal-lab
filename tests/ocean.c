#include <assert.h>
#include "../ocean/rally/rally.h"

// Use the actual PufferLib types and a complete episode, without a window or CUDA.
int main(void) {
    Dict args = {0};
    dict_set(&args, "bits", 2);
    dict_set(&args, "delay_ms", 400);
    dict_set(&args, "car", CAR_180KW);
    dict_set(&args, "road_profile", ROAD_CLASSIC);
    Env env = {0};
    puf_init(&env, &args);
    float obs[OBS_SIZE], actions[NUM_ATNS] = {6, 6}, reward, done;
    Agent *a = &env.agents[0];
    a->observations = obs;
    a->actions = actions;
    a->rewards = &reward;
    a->terminals = &done;
    puf_reset(&env);
    assert(obs[OBS_SIZE-1] == -1);
    for (int tick = 1; tick <= TIMEOUT; ++tick) {
        puf_step(&env);
        if (tick == CLOCK) assert(obs[OBS_SIZE-1] == 0.4f);
        if (done) break;
    }
    assert(done && reward < 0 && env.log.n == 1 && env.log.seconds == 60);
    assert(obs[OBS_SIZE-1] == -1 && env.race.tick == 0);
    puf_step(&env);
    assert(!done && reward > 0);
    assert(fabsf(env.race.car.speed - 12.45f) < 0.0001f);
    env.race.car.speed = 30;
    puf_step(&env);
    assert(env.race.car.speed > 30.21f && env.race.car.speed < 30.22f);
    dict_set(&args, "road_profile", ROAD_SPRINT);
    puf_init(&env, &args);
    puf_reset(&env);
    assert(env.race.cfg.road_profile == ROAD_SPRINT);
    free(args.items);
    puts("Pass: PufferLib 5.0 driver episode and autoreset");
}
