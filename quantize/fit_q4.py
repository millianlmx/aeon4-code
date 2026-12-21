"""Offline, 64-column affine Q4 fit for AEON4. The resulting checkpoint uses stock MLX kernels."""
from functools import cache

import mlx.core as mx
import numpy as np


# A SIMD group fits one group of weights. Each lane owns columns i and i+32.
# Search several initial grids, then optimize codes against the input covariance.
_SOURCE = r'''
    const uint id = thread_position_in_grid.x;
    const uint lane = id % 32, group = id / 32, col = group % groups;
    const uint off = group * 64 + lane;
    float2 w = float2(weights[off], weights[off + 32]);
    const uint d = ((group / ROW_GROUPS) * groups + col) * 64 + lane;
    const float2 h = float2(diag[d], diag[d + 32]);
    const float lo = simd_min(min(w.x, w.y));
    const float hi = simd_max(max(w.x, w.y));
    const float norm = simd_sum(h.x + h.y);
    const float mean = simd_sum(dot(h, w)) / norm;
    float best = INFINITY, s = 1.0f, b = lo;
    float2 q = 0;
    if (hi != lo) {
        for (int init = 0; init < STARTS; init++) {
            float step = (hi - lo) * (1.0f - 0.055f * init) / 15.0f;
            float bias = (hi + lo - 15.0f * step) * 0.5f;
            for (int i = 0; i < 6; i++) {
                float2 codes = clamp(rint((w - bias) / step), 0.0f, 15.0f);
                float qm = simd_sum(dot(h, codes)) / norm;
                float2 delta = codes - qm;
                float var = simd_sum(dot(h * delta, delta));
                if (var <= 0.0f) break;
                step = simd_sum(dot(h * delta, w - mean)) / var;
                if (step <= 0.0f) break;
                bias = mean - step * qm;
                float rs = float(T(step)), rb = float(T(bias));
                float2 error = (w - rb) - rs * codes;
                float loss = simd_sum(dot(h * error, error));
                if (loss < best) {
                    best = loss; s = rs; b = rb; q = codes;
                }
            }
        }
    }
    if (CORRECT && hi != lo) {
        const uint base = col * 4096 + lane;
        float2 error = (w - b) - s * q;
        float2 grad = 0, hq = 0, unit = 0;
        for (uint j = 0; j < 64; j++) {
            const uint pos = base + j * 64;
            const float2 column = float2(cov[pos], cov[pos + 32]);
            grad += column * simd_shuffle(j < 32 ? error.x : error.y, ushort(j % 32));
            hq += column * simd_shuffle(j < 32 ? q.x : q.y, ushort(j % 32));
            unit += column;
        }
        // A single coordinate move changes squared error by s*c*(s*c*Hii - 2*gradient_i).
        for (int n = 0; n < 12; n++) {
            const float2 move = clamp(rint(grad / (s * h)), -q, 15.0f - q);
            const float2 gains = move * (2.0f * grad - s * move * h);
            const float gain = simd_max(max(gains.x, gains.y));
            if (gain <= 0.0f) break;
            const uint j = simd_min(gain == gains.x ? lane : gain == gains.y ? lane + 32 : 64u);
            const float c = simd_shuffle(j < 32 ? move.x : move.y, ushort(j % 32));
            const uint pos = base + j * 64;
            const float2 change = c * float2(cov[pos], cov[pos + 32]);
            grad -= s * change;
            hq += change;
            if (j == lane) q.x += c;
            if (j == lane + 32) q.y += c;
        }
        float aa = simd_sum(dot(q, hq));
        float ab = simd_sum(dot(q, unit));
        float bb = simd_sum(unit.x + unit.y);
        float da = simd_sum(dot(q, grad));
        float db = simd_sum(grad.x + grad.y);
        float det = aa * bb - ab * ab;
        if (det > 1e-6f * aa * bb) {
            float ns = float(T(s + (da * bb - db * ab) / det));
            float nb = float(T(b + (db * aa - da * ab) / det));
            float ds = ns - s, dt = nb - b;
            if (ns > 0 && ds * (ds*aa + dt*ab - 2*da) + dt * (ds*ab + dt*bb - 2*db) < 0) {
                s = ns; b = nb;
            }
        }
    }
    uint2 bits = uint2(q) << ((lane % 8) * 4);
    bits |= simd_shuffle_down(bits, 4);
    bits |= simd_shuffle_down(bits, 2);
    bits |= simd_shuffle_down(bits, 1);
    if (lane % 8 == 0) {
        packed[group * 8 + lane / 8] = bits.x;
        packed[group * 8 + lane / 8 + 4] = bits.y;
    }
    if (lane == 0) { scales[group] = T(s); biases[group] = T(b); }
'''


@cache
def _kernel():
    return mx.fast.metal_kernel(name='aeon_affine_fit', input_names=['weights', 'diag', 'cov', 'groups'],
                                output_names=['packed', 'scales', 'biases'], source=_SOURCE)


def metric(moment, width, correlation=0.55, experts=0):
    if moment.shape == (width,) or (experts and moment.shape == (experts, width)):
        diagonal = moment.reshape(-1, 64)
    elif moment.shape == (width // 64, 64, 64):
        diagonal = np.diagonal(moment, axis1=1, axis2=2)
    else:
        raise ValueError(f'Bad activation shape {moment.shape} for width {width}')
    # Shrink noisy or rarely observed channels toward isotropic loss.
    mean = diagonal.mean(axis=1, keepdims=True)
    ratio = np.divide(1.0, mean, out=np.zeros_like(mean), where=mean > 0)
    diag = 0.85 * diagonal * ratio + 0.15
    if moment.ndim < 3 or correlation == 0:
        return mx.array(diag), mx.zeros((1,))
    cov = moment * ratio[:, :, None] * correlation
    i = np.arange(64)
    cov[:, i, i] = diag
    return mx.array(diag), mx.array(cov)


def fit(weights, moment, correlation=0.55):
    shape, dtype = weights.shape, weights.dtype
    if shape[-1] % 64 or not 0 <= correlation <= 0.85:
        raise ValueError('Expected multiples of 64 channels and correlation in [0, 0.85]')
    diag, cov = metric(moment, shape[-1], correlation, shape[0] if weights.ndim == 3 else 0)
    groups = shape[-1] // 64
    row_groups = (shape[-2] * groups if moment.ndim == 2 else weights.size // 64)
    scales = (*shape[:-1], groups)
    return _kernel()(inputs=[weights, diag, cov, groups],
                     template=[('T', dtype), ('CORRECT', cov.size > 1), ('ROW_GROUPS', row_groups),
                               ('STARTS', 3 if weights.ndim == 3 else 5)],
                     grid=(weights.size // 2, 1, 1), threadgroup=(256, 1, 1),
                     output_shapes=[(*shape[:-1], groups * 8), scales, scales],
                     output_dtypes=[mx.uint32, dtype, dtype])
