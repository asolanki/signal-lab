#include <assert.h>
#include <stdio.h>
#include "../src/batch.c"

static void close_enough(float x, float y) { assert(fabsf(x - y) < 0.0001f); }

static void blind_pair(void) {
    Rally left, right;
    RallyConfig cfg = {LEARNED, 2, 8, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC};
    rally_reset(&left, cfg, 42, 0);
    rally_reset(&right, cfg, 42, 1);
    float a[DRIVER_SIZE], b[DRIVER_SIZE];
    // Identical first straight, mirrored future. Swap only the hidden symbols.
    float *l = rally_latest(&left)->map, *r = rally_latest(&right)->map;
    float divergence = 0;
    for (int i = 0; i < MAP_SIZE - 1; i += 2) {
        close_enough(l[i], -r[i]);
        close_enough(l[i+1], r[i+1]);
        divergence += fabsf(l[i] - r[i]);
    }
    assert(divergence > 0.1f);
    for (int i = 0; i <= cfg.delay; ++i) {
        rally_listen(&left, 1, a, NULL);
        rally_listen(&right, 2, b, NULL);
        assert(memcmp(a, b, LOCAL_SIZE * sizeof(float)) == 0);
        if (i < cfg.delay) assert(memcmp(a, b, sizeof(a)) == 0);
        else assert(a[LOCAL_SIZE+1] && b[LOCAL_SIZE+2]);
        rally_step(&left, 0, 1);
        rally_step(&right, 0, 1);
    }
    close_enough(a[0], 5 / (20 * sinf(75 * 0.01745329252f)));
    close_enough(a[3], 1);
    close_enough(a[0], a[6]);
}

static void sprint_roads(void) {
    Batch *batch = rally_batch_create(1, LEARNED, 1, 400, 0.02f, 0, CAR_180KW, ROAD_SPRINT);
    assert(batch);
    float map[MAP_SIZE], first[DRIVER_SIZE], obs[DRIVER_SIZE];
    int straight = 0, short_start = 0, long_hairpin[2] = {0}, long_middle = 0;
    uint8_t due;
    for (uint32_t seed = 0; seed < 512; ++seed) {
        rally_batch_reset(batch, &seed, map, &due);
        Rally *r = batch->envs;
        int32_t start;
        rally_batch_openings(batch, &start);
        assert(due && ((start >= 65 && start <= 320) || start == STAGE_M));
        rally_listen(r, 0, obs, NULL);
        if (seed == 0) memcpy(first, obs, sizeof(first));
        assert(memcmp(first, obs, LOCAL_SIZE * sizeof(float)) == 0);
        const Point *p = r->road.center + LEAD_IN;
        if (start == STAGE_M) {
            ++straight;
            for (int i = 0; i <= END_M; ++i) {
                close_enough(p[i].x, 0);
                close_enough(p[i].y, -i);
            }
            while (!r->status) rally_step(r, 0, 1);
            assert(r->status == FINISHED);
        } else {
            short_start += start <= 100;
            if (start > 175 && bend(p + start + 1) > 1.0f / 26)
                ++long_hairpin[p[start+1].x > 0];
            int run = 0;
            for (int j = start + 1; j < STAGE_M; ++j) {
                if (bend(p + j) < 0.001f) ++run;
                else {
                    long_middle += run > 175;
                    run = 0;
                }
            }
            Road reflected;
            road_generate(&reflected, seed, 1, ROAD_SPRINT);
            for (int i = 0; i <= END_M; i += 5) {
                Point q = reflected.center[LEAD_IN+i];
                close_enough(q.x, -p[i].x);
                close_enough(q.y, p[i].y);
            }
        }
    }
    assert(straight > 25 && straight < 80 && short_start && long_middle);
    assert(long_hairpin[0] && long_hairpin[1]);
    rally_batch_free(batch);
}

static void straight_or_hairpin(void) {
    Batch *batch = rally_batch_create(3, LEARNED, 1, 400, 0.02f, 0, CAR_180KW, ROAD_CLASSIC);
    uint32_t seeds[] = {10, 11, 12};
    int32_t entries[] = {0, -120, 120};
    float preview[3][MAP_SIZE], local[3][DRIVER_SIZE];
    uint8_t due[3];
    rally_batch_reset(batch, seeds, &preview[0][0], due);
    rally_batch_course(batch, entries, &preview[0][0], due);
    for (int i = 0; i < 3; ++i) {
        Rally *r = &batch->envs[i];
        assert(due[i]);
        assert(memcmp(preview[i], rally_latest(r)->map, sizeof(preview[i])) == 0);
        rally_listen(r, 0, local[i], NULL);
        assert(memcmp(local[0], local[i], LOCAL_SIZE * sizeof(float)) == 0);
    }
    close_enough(preview[0][56], 0);
    close_enough(preview[0][57], 1);
    assert(preview[1][56] < 0 && preview[2][56] > 0);
    close_enough(preview[1][56], -preview[2][56]);
    close_enough(road_at(&batch->envs[0].road, STAGE_M).y, -STAGE_M);
    rally_batch_free(batch);
}

static void packet_clock(void) {
    int widths[] = {1, 2, 4};
    int delays[] = {0, 100, 200, 400};
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) {
        int bits = widths[i], lag = delays[j] / 50;
        Batch *batch = rally_batch_create(1, LEARNED, bits, delays[j], 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC);
        assert(batch);
        uint32_t seed = 0;
        uint8_t due, status;
        float planner[MAP_SIZE], driver[DRIVER_SIZE], reward, action[] = {0, 0};
        rally_batch_reset(batch, &seed, planner, &due);
        // Three packets, so the third reuses the first slot. Off-beat symbols must be ignored.
        for (int t = 0; t < 60; ++t) {
            assert(due == (t % 20 == 0));
            int32_t chosen = (t / 20 % 2) * ((1 << bits) - 1);
            if (!due) chosen = !chosen;
            rally_batch_listen(batch, &chosen, driver);
            int origin = t < lag ? -1 : (t - lag) / 20;
            int expected = origin < 0 ? -1 : (origin % 2) * ((1 << bits) - 1);
            for (int k = 0; k < 16; ++k) assert(driver[LOCAL_SIZE+k] == (k == expected));
            close_enough(driver[DRIVER_SIZE-1], origin < 0 ? -1 : (t - origin * 20) / 20.0f);
            rally_batch_step(batch, action, &seed, &reward, &status, planner, &due);
            assert(!status);
        }
        rally_batch_free(batch);
    }
    assert(!rally_batch_create(1, LEARNED, 0, 400, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC));
    assert(!rally_batch_create(1, LEARNED, 3, 100, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC));
    assert(!rally_batch_create(1, PACE, 2, 150, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC));
    assert(!rally_batch_create(1, LOCAL, 0, 0, 0.01f, 0, CAR_BOOST + 1, ROAD_CLASSIC));
    assert(!rally_batch_create(1, LOCAL, 0, 0, 0.01f, 0, CAR_180KW, ROAD_SPRINT + 1));
}

static void scripted_clock(void) {
    int modes[] = {BRAKE, PACE};
    for (int i = 0; i < 2; ++i) {
        RallyConfig cfg = {modes[i], i + 1, 4, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC};
        Rally r;
        rally_reset(&r, cfg, 0, 0);
        float obs[DRIVER_SIZE];
        for (int t = 0; t < 40; ++t) {
            assert(!rally_due(&r));
            rally_listen(&r, -1, obs, NULL);
            close_enough(obs[DRIVER_SIZE-1], t < 4 ? -1 : ((t - 4) % 8 + 4) / 20.0f);
            rally_step(&r, 0, 0);
        }
    }
}

static void preview_controls(void) {
    RallyConfig delayed = {DELAYED, 0, 8, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC};
    RallyConfig full = {FULL, 0, 0, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC};
    Rally a, b;
    rally_reset(&a, delayed, 7, 0);
    rally_reset(&b, full, 7, 0);
    float sent[2][PREVIEW_SIZE], live[PREVIEW_SIZE], obs[PREVIEW_SIZE];
    // The first map is held until the one captured at 1 s arrives, 400 ms late.
    for (int t = 0; t <= 28; ++t) {
        rally_listen(&b, -1, live, NULL);
        if (t % 20 == 0) memcpy(sent[t / 20], live, sizeof(live));
        rally_listen(&a, -1, obs, NULL);
        if (t < 8) {
            assert(obs[PREVIEW_SIZE - 1] == -1);
            for (int k = 0; k < MAP_SIZE; ++k) assert(obs[LOCAL_SIZE+k] == 0);
        } else {
            int origin = t == 28;
            assert(memcmp(obs+LOCAL_SIZE, sent[origin]+LOCAL_SIZE, MAP_SIZE * sizeof(float)) == 0);
            close_enough(obs[PREVIEW_SIZE-1], (t - origin * 20) / 20.0f);
            assert(live[PREVIEW_SIZE-2] > obs[PREVIEW_SIZE-2]);
        }
        rally_step(&a, 0, 1);
        rally_step(&b, 0, 1);
    }
}

static void independent_resets(void) {
    Batch *batch = rally_batch_create(2, LEARNED, 2, 400, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC);
    uint32_t seeds[] = {1, 2};
    uint8_t due[2], status[2];
    int32_t symbols[] = {0, 3};
    float maps[2 * MAP_SIZE], obs[2 * DRIVER_SIZE], rewards[2];
    float actions[] = {1, 1, 0, -1};
    rally_batch_reset(batch, seeds, maps, due);
    int crash = 0, stall = 0;
    for (int t = 0; t < 90; ++t) {
        rally_batch_listen(batch, symbols, obs);
        rally_batch_step(batch, actions, seeds, rewards, status, maps, due);
        crash |= status[0] == OFFROAD;
        stall |= status[1] == STALLED;
        for (int i = 0; i < 2; ++i) if (status[i]) {
            assert(due[i] && rewards[i] < 0);
            assert(batch->envs[i].tick == 0);
            assert(!rally_received(&batch->envs[i]));
            close_enough(maps[(i+1)*MAP_SIZE - 1], 12.0f / 40);
        }
    }
    assert(crash && stall);
    rally_batch_free(batch);
}

static void place_at_finish(Rally *r) {
    r->progress = STAGE_M - 0.1f;
    r->car.pos = road_at(&r->road, r->progress);
    Point dir = sub(road_at(&r->road, STAGE_M), road_at(&r->road, STAGE_M-1));
    r->car.angle = atan2f(dir.x, -dir.y);
}

static void finish_and_timeout(void) {
    RallyConfig cfg = {LOCAL, 0, 0, 0.01f, 0, CAR_HIGH_LIMIT, ROAD_CLASSIC};
    Rally r;
    rally_reset(&r, cfg, 19, 0);
    r.tick = TIMEOUT - 1;
    rally_step(&r, 0, 0);
    assert(r.status == TIMED_OUT);
    rally_reset(&r, cfg, 19, 0);
    place_at_finish(&r);
    assert(rally_step(&r, 0, 0) > 0 && r.status == FINISHED);
    assert(rally_step(&r, 0, 0) == 0 && r.tick == 1);
}

static void terminal_rewards(void) {
    float wins[] = {10, 25}, losses[] = {-5, -15};
    for (int strong = 0; strong < 2; ++strong) {
        Batch *batch = rally_batch_create(1, LOCAL, 0, 0, 0.02f, strong, CAR_HIGH_LIMIT, ROAD_CLASSIC);
        assert(batch);
        Rally *r = &batch->envs[0];
        uint32_t seed = 19;
        uint8_t due;
        float planner[MAP_SIZE];
        for (int outcome = RUNNING; outcome <= STALLED; ++outcome) {
            rally_batch_reset(batch, &seed, planner, &due);
            if (outcome == FINISHED) place_at_finish(r);
            if (outcome == OFFROAD) r->car.pos.x += 10;
            if (outcome == TIMED_OUT) r->tick = r->last_advance = TIMEOUT - 1;
            if (outcome == STALLED) {
                r->car.speed = 0;
                r->last_advance = -2 * CONTROL_HZ;
            }
            float prior = r->progress;
            float reward = rally_step(r, 0, 0);
            assert(r->status == outcome);
            float terminal = outcome == RUNNING ? 0 : outcome == FINISHED ? wins[strong] : losses[strong];
            close_enough(reward, (r->progress - prior) * 0.1f - 0.02f + terminal);
        }
        rally_batch_free(batch);
    }
}

static void speed_limits(void) {
    // An uninterrupted straight isolates the governor from bends and driver behavior.
    for (int car = CAR_STOCK; car <= CAR_BOOST; ++car) {
        Rally r;
        RallyConfig cfg;
        assert(rally_config(&cfg, BRAKE, 1, 0, car, ROAD_CLASSIC));
        rally_reset(&r, cfg, 42, 0);
        for (int i = 0; i <= END_M; ++i) r.road.center[LEAD_IN+i] = xy(0, (float)-i);
        for (int t = 0; t < CONTROL_HZ; ++t) rally_step(&r, 0, 1);
        close_enough(r.car.speed, car == CAR_BOOST ? 21 : 18);
        while (r.status == RUNNING) rally_step(&r, 0, 1);
        assert(r.status == FINISHED);
        if (car == CAR_HIGH_LIMIT) {
            // The original motor does not reach the new ceiling within 600 m.
            assert(r.car.speed > 85 && r.car.speed < 86);
            for (int i = 0; i < 300; ++i) rally_integrate(&r.car, 0, 1, car);
        }
        float limit = car == CAR_STOCK ? 40 : 100;
        close_enough(r.car.speed, limit);
        float obs[DRIVER_SIZE], map[MAP_SIZE];
        rally_listen(&r, -1, obs, NULL);
        rally_map(&r, map);
        close_enough(obs[7], limit / 40);
        close_enough(map[MAP_SIZE-1], obs[7]);
        if (car != CAR_STOCK) assert(!rally_hint(map, &cfg));
        rally_integrate(&r.car, 0, -1, car);
        close_enough(r.car.speed, limit - 0.08f);
    }

    // Equal braking plus steering must use the same friction budget on every car.
    Car stock = {xy(0, 0), 0, 35, 0, 0, 0}, boost = stock;
    for (int i = 0; i < 50; ++i) {
        rally_integrate(&stock, 1, -1, CAR_STOCK);
        rally_integrate(&boost, 1, -1, CAR_BOOST);
    }
    close_enough(stock.speed, boost.speed);
    close_enough(stock.yaw, boost.yaw);
    close_enough(stock.lateral, boost.lateral);
}

static void power_curve(void) {
    const int powers[] = {60, 120, 180, 240};
    for (int i = 0; i < 4; ++i) {
        int kw = powers[i];
        RallyConfig cfg;
        assert(rally_config(&cfg, LOCAL, 0, 0, kw, ROAD_CLASSIC));
        Car c = {0};
        rally_integrate(&c, 0, 1, kw);
        close_enough(c.speed, 0.09f);
        int steps = 1;
        while (steps < 1500 && c.speed < 100 / 3.6f) {
            rally_integrate(&c, 0, 1, kw);
            ++steps;
        }
        assert(c.speed >= 100 / 3.6f);
        if (kw == 180) assert(steps >= 375 && steps <= 385);

        // At 30 m/s the motor is power-limited in every variant.
        c.speed = 30;
        rally_integrate(&c, 0, 1, kw);
        close_enough(c.speed, 30 + 0.01f * kw * 1000 / (1400 * 30));
        c.speed = 55.55f;
        rally_integrate(&c, 0, 1, kw);
        close_enough(c.speed, 200 / 3.6f);
        rally_integrate(&c, 0, -1, kw);
        close_enough(c.speed, 200 / 3.6f - 0.1f);

        // Full brake and saturated front slip share one tire budget.
        c.wheel = 0.45f;
        rally_integrate(&c, 1, -1, kw);
        close_enough(c.lateral, 0.005f * sqrtf(10.5f * 10.5f - 100));
    }
}

int main(void) {
    power_curve();
    speed_limits();
    blind_pair();
    straight_or_hairpin();
    sprint_roads();
    packet_clock();
    scripted_clock();
    preview_controls();
    independent_resets();
    finish_and_timeout();
    terminal_rewards();
    puts("Pass: mirrored visibility, packet widths and delays, preview controls, resets and outcomes");
}
