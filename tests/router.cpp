// clang++ -std=c++20 -fsyntax-only tests/router.cpp
#include "../kernels/aeon4_route.h"

constexpr bool matches_full_rescan(unsigned seed, unsigned levels, bool same_lane) {
  constexpr float floor_score = -__builtin_inff();
  float row[256] = {};
  bool selected[256] = {};
  Aeon4Ranks cache[32] = {};
  for (unsigned id = 0; id < 256; ++id) {
    seed = seed * 1664525u + 1013904223u;
    row[id] = float((seed >> 8) % levels) - float(levels / 2);
    if (same_lane && id % 32 == 19)
      row[id] += float(levels * 2);
  }
  for (unsigned rank = 0; rank < 8; ++rank) {
    unsigned expected = 256, winner = 256;
    for (unsigned id = 0; id < 256; ++id)
      if (!selected[id] && (expected == 256 || row[id] > row[expected]))
        expected = id;
    for (unsigned lane = 0; lane < 32; ++lane) {
      auto &q = cache[lane];
      if (!q.left)
        q = aeon4_refill(row, lane, q.taken, floor_score);
      const unsigned expert = lane + 32 * q.first.slot;
      if (winner == 256 || q.first.score > row[winner] ||
          (q.first.score == row[winner] && expert < winner))
        winner = expert;
    }
    if (winner != expected)
      return false;
    selected[winner] = true;
    cache[winner % 32] = aeon4_pop(cache[winner % 32]);
  }
  return true;
}

static_assert(matches_full_rescan(0, 1, false));  // Every score tied.
static_assert(matches_full_rescan(1, 1, true));   // Two refills with ties.
static_assert(matches_full_rescan(2, 1024, true));
static_assert(matches_full_rescan(3, 5, false));
static_assert(matches_full_rescan(4, 65536, false));
