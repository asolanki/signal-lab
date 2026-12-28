#pragma once

#include <math.h>
#include <stdint.h>

// World axes are right/down in metres. Heading zero is north, positive clockwise.
typedef struct { float x, y; } Point;
static inline Point xy(float x, float y) { Point p = {x, y}; return p; }
static inline Point add(Point a, Point b) { return xy(a.x + b.x, a.y + b.y); }
static inline Point sub(Point a, Point b) { return xy(a.x - b.x, a.y - b.y); }
static inline Point mul(Point a, float k) { return xy(a.x * k, a.y * k); }
static inline Point right_of(Point a) { return xy(-a.y, a.x); }
static inline float dot(Point a, Point b) { return a.x * b.x + a.y * b.y; }
static inline float cross(Point a, Point b) { return a.x * b.y - a.y * b.x; }
static inline float clip(float x, float a, float b) { return fminf(b, fmaxf(a, x)); }
static inline Point forward(float angle) { return xy(sinf(angle), -cosf(angle)); }

enum RoadProfile { ROAD_CLASSIC, ROAD_SPRINT };
enum { STAGE_M = 600, PREVIEW_M = 140, LEAD_IN = 32, END_M = STAGE_M + PREVIEW_M + 2,
       ROAD_SAMPLES = LEAD_IN + END_M + 1, HALF_WIDTH = 5, RAY_M = 20, RAYS = 7 };

typedef struct {
    Point center[ROAD_SAMPLES];  // indexed by LEAD_IN + metres from the start line
    Point edge[2][ROAD_SAMPLES];
} Road;

static inline uint32_t road_rand(uint32_t *state) {
    // One independent deterministic stream per stage, including seed zero.
    uint32_t z = (*state += 0x9e3779b9u);
    z = (z ^ (z >> 16)) * 0x85ebca6bu;
    z = (z ^ (z >> 13)) * 0xc2b2ae35u;
    return z ^ (z >> 16);
}

static inline int road_separated(const Point *p) {
    // A four-metre sampling stride needs four metres of extra clearance.
    for (int i = 0; i <= STAGE_M + 24; i += 4) {
        for (int j = -LEAD_IN; j <= i - 24; j += 4) {
            Point d = sub(p[i], p[j]);
            if (dot(d, d) < 15 * 15) return 0;
        }
    }
    return 1;
}

static inline void road_edges(Road *road) {
    for (int i = 0; i < ROAD_SAMPLES; ++i) {
        Point t = sub(road->center[i + (i + 1 < ROAD_SAMPLES)], road->center[i - (i > 0)]);
        Point offset = mul(right_of(t), HALF_WIDTH / sqrtf(dot(t, t)));
        road->edge[0][i] = sub(road->center[i], offset);
        road->edge[1][i] = add(road->center[i], offset);
    }
}

static inline void road_generate(Road *road, uint32_t seed, int mirror, int profile) {
    Point *p = road->center + LEAD_IN;
    for (int i = -LEAD_IN; i <= 0; ++i) p[i] = xy(0, (float)-i);
    // Draw once per stage, not per retry of a self-intersecting road.
    // Classic must consume exactly the original random sequence.
    int sprint = profile == ROAD_SPRINT;
    if (sprint && road_rand(&seed) % 10 == 0) {
        for (int i = 1; i <= END_M; ++i) p[i] = xy(0, (float)-i);
        road_edges(road);
        return;
    }
    do {
        int i = 0;
        float angle = 0;
        int straight = 65 + (int)(road_rand(&seed) % (sprint ? 320 - 65 + 1 : 36));
        while (i < END_M) {
            Point tangent = forward(angle);
            while (straight-- > 0 && i < END_M) {
                p[i + 1] = add(p[i], tangent);
                ++i;
            }
            if (i >= STAGE_M - 25) {
                straight = END_M - i;
                continue;
            }
            // Mix isolated hairpins, sweepers, and a linked reversal (chicane).
            int type = (int)(road_rand(&seed) % 3);
            float sign = (road_rand(&seed) & 1) ? 1.0f : -1.0f;
            if (mirror) sign = -sign;
            for (int bend = 0; bend <= (type == 2) && i < STAGE_M; ++bend) {
                float radius = (type == 0 ? 20 : type == 1 ? 45 : 30) + (road_rand(&seed) % 16);
                float sweep = (type == 0 ? 2.55f : type == 1 ? 0.7f : 0.48f)
                              + 0.01f * (road_rand(&seed) % 56);
                int steps = (int)(radius * sweep);
                float turn = sign / radius;
                for (int j = 0; j < steps && i < STAGE_M; ++j) {
                    p[i + 1] = add(p[i], forward(angle + 0.5f * turn));
                    angle += turn;
                    ++i;
                }
                sign = -sign;
            }
            straight = 55 + (int)(road_rand(&seed) % (sprint ? 320 - 55 + 1 : 120));
        }
    } while (!road_separated(p));
    road_edges(road);
}

static inline Point road_at(const Road *road, float distance) {
    int i = (int)floorf(distance);
    const Point *p = &road->center[LEAD_IN + i];
    return add(p[0], mul(sub(p[1], p[0]), distance - i));
}

// Track only the current stretch, even if another arm of a hairpin is nearby.
static inline float road_project(const Road *road, Point pos, float previous, float *offset2) {
    const Point *p = road->center + LEAD_IN;
    int i = (int)floorf(previous);
    float best = previous;
    *offset2 = 1e10f;
    for (int j = i - 2; j <= i + 2; ++j) {
        Point line = sub(p[j + 1], p[j]);
        Point from = sub(pos, p[j]);
        float t = clip(dot(from, line) / dot(line, line), 0, 1);
        Point delta = sub(from, mul(line, t));
        float d2 = dot(delta, delta);
        if (d2 < *offset2) {
            *offset2 = d2;
            best = j + t;
        }
    }
    return best;
}

// Distances to the first road edge; observer-relative directions at ±75°, ±35°, ±15°, 0°.
static inline void road_rays(const Road *road, Point pos, Point fwd, float progress,
                             float *distances, Point *endpoints) {
    static const Point directions[RAYS] = {
        {-0.96592583f, 0.25881905f}, {-0.57357644f, 0.81915204f}, {-0.25881905f, 0.96592583f},
        {0, 1}, {0.25881905f, 0.96592583f}, {0.57357644f, 0.81915204f}, {0.96592583f, 0.25881905f}
    };
    int here = LEAD_IN + (int)floorf(progress);
    int first = here > 28 ? here - 28 : 0;
    for (int k = 0; k < RAYS; ++k) {
        Point dir = add(mul(fwd, directions[k].y), mul(right_of(fwd), directions[k].x));
        float range = RAY_M;
        for (int side = 0; side < 2; ++side) {
            const Point *edge = road->edge[side];
            Point a = sub(edge[first], pos);
            float u = cross(dir, a);
            for (int j = first + 1; j <= here + 29; ++j) {
                Point b = sub(edge[j], pos);
                float v = cross(dir, b);
                if (u * v <= 0 && u != v) {
                    float d = cross(a, b) / (v - u);
                    if (d >= 0 && d < range) range = d;
                }
                a = b;
                u = v;
            }
        }
        distances[k] = range / RAY_M;
        if (endpoints) endpoints[k] = add(pos, mul(dir, range));
    }
}
