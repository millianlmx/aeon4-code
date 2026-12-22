#pragma once

// A lane owns slots l, l+32, ..., l+224. Insert in ascending slot order:
// a strict comparison gives an earlier expert priority for equal scores.
struct Aeon4Pick {
  float score;
  unsigned slot;
};

struct Aeon4Ranks {
  Aeon4Pick first, second, third;
  unsigned taken, left;
};

constexpr Aeon4Ranks aeon4_insert(Aeon4Ranks q, Aeon4Pick item) {
  if (item.score > q.first.score) {
    q.third = q.second;
    q.second = q.first;
    q.first = item;
  } else if (item.score > q.second.score) {
    q.third = q.second;
    q.second = item;
  } else if (item.score > q.third.score) {
    q.third = item;
  }
  return q;
}

template <class Row>
constexpr Aeon4Ranks aeon4_refill(Row row, unsigned lane, unsigned taken, float floor_score) {
  const Aeon4Pick empty = {floor_score, 0};
  Aeon4Ranks q = {empty, empty, empty, taken, 3};
  for (unsigned slot = 0; slot < 8; ++slot) {
    const float score = (taken & (1u << slot)) ? floor_score : row[lane + 32 * slot];
    q = aeon4_insert(q, {score, slot});
  }
  return q;
}

constexpr Aeon4Ranks aeon4_pop(Aeon4Ranks q) {
  q.taken |= 1u << q.first.slot;
  q.first = q.second;
  q.second = q.third;
  --q.left;
  return q;
}
