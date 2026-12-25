#include <assert.h>
#include <stdio.h>
#include "../src/batch.c"

static void close_enough(float x, float y) { assert(fabsf(x - y) < 0.0001f); }

static void blind_pair(void) {
    Rally left, right;
    RallyConfig cfg = {LEARNED, 2, 8};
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
    for (int i = 0; i <= CLOCK; ++i) {
        rally_listen(&left, 1, a, NULL);
        rally_listen(&right, 2, b, NULL);
        assert(memcmp(a, b, LOCAL_SIZE * sizeof(float)) == 0);
        if (i < CLOCK) assert(memcmp(a, b, sizeof(a)) == 0);
        else assert(a[LOCAL_SIZE+1] && b[LOCAL_SIZE+2]);
        rally_step(&left, 0, 1);
        rally_step(&right, 0, 1);
    }
    close_enough(a[0], 5 / (20 * sinf(75 * 0.01745329252f)));
    close_enough(a[3], 1);
    close_enough(a[0], a[6]);
}

static void packet_clock(void) {
    int widths[] = {1, 2, 4};
    int delays[] = {0, 100, 200, 400};
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 4; ++j) {
        int bits = widths[i], lag = delays[j] / 50;
        Batch *batch = rally_batch_create(1, LEARNED, bits, delays[j]);
        assert(batch);
        uint32_t seed = 0;
        uint8_t due, status;
        float planner[MAP_SIZE], driver[DRIVER_SIZE], reward, action[] = {0, 1};
        rally_batch_reset(batch, &seed, planner, &due);
        for (int t = 0; t < 40; ++t) {
            assert(due == (t % 8 == 0));
            int32_t chosen = due ? (t / 8 % 2) * ((1 << bits) - 1) : -1;
            rally_batch_listen(batch, &chosen, driver);
            int origin = t < lag ? -1 : (t - lag) / 8;
            int expected = origin < 0 ? -1 : (origin % 2) * ((1 << bits) - 1);
            for (int k = 0; k < 16; ++k) assert(driver[LOCAL_SIZE+k] == (k == expected));
            close_enough(driver[DRIVER_SIZE-1], origin < 0 ? -1 : (t - origin * 8) / 20.0f);
            rally_batch_step(batch, action, &seed, &reward, &status, planner, &due);
            assert(!status);
        }
        rally_batch_free(batch);
    }
    assert(!rally_batch_create(1, LEARNED, 0, 400));
    assert(!rally_batch_create(1, LEARNED, 3, 100));
    assert(!rally_batch_create(1, PACE, 2, 150));
}

static void preview_controls(void) {
    RallyConfig delayed = {DELAYED, 0, 8}, full = {FULL, 0, 0};
    Rally a, b;
    rally_reset(&a, delayed, 7, 0);
    rally_reset(&b, full, 7, 0);
    float first[PREVIEW_SIZE], obs[PREVIEW_SIZE];
    rally_listen(&b, -1, first, NULL);
    for (int t = 0; t <= CLOCK; ++t) {
        rally_listen(&a, -1, obs, NULL);
        if (t < CLOCK) {
            assert(obs[PREVIEW_SIZE - 1] == -1);
            for (int k = 0; k < MAP_SIZE; ++k) assert(obs[LOCAL_SIZE+k] == 0);
        } else {
            assert(memcmp(obs+LOCAL_SIZE, first+LOCAL_SIZE, MAP_SIZE * sizeof(float)) == 0);
            rally_listen(&b, -1, obs, NULL);
            assert(obs[PREVIEW_SIZE-2] > first[PREVIEW_SIZE-2]);
        }
        rally_step(&a, 0, 1);
        rally_step(&b, 0, 1);
    }
}

static void independent_resets(void) {
    Batch *batch = rally_batch_create(2, LEARNED, 2, 400);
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

static void finish_and_timeout(void) {
    RallyConfig cfg = {LOCAL, 0, 0};
    Rally r;
    rally_reset(&r, cfg, 19, 0);
    r.tick = TIMEOUT - 1;
    rally_step(&r, 0, 0);
    assert(r.status == TIMED_OUT);
    rally_reset(&r, cfg, 19, 0);
    r.progress = STAGE_M - 0.1f;
    r.car.pos = road_at(&r.road, r.progress);
    Point dir = sub(road_at(&r.road, STAGE_M), road_at(&r.road, STAGE_M-1));
    r.car.angle = atan2f(dir.x, -dir.y);
    assert(rally_step(&r, 0, 0) > 0 && r.status == FINISHED);
    assert(rally_step(&r, 0, 0) == 0 && r.tick == 1);
}

int main(void) {
    blind_pair();
    packet_clock();
    preview_controls();
    independent_resets();
    finish_and_timeout();
    puts("Pass: mirrored visibility, packet widths and delays, preview controls, resets and outcomes");
}
