"""Frozen target head shared by teacher capture, draft training and replay."""

import mlx.core as mx


class VocabHead:
    def __init__(self, tensors, vocab_size, hidden_size):
        self.weight = tensors['head']
        self.size = vocab_size
        self.scales = tensors.get('head.scales')
        if self.scales is None:
            if self.weight.shape != (vocab_size, hidden_size):
                raise ValueError('Incompatible vocabulary head')
            self.weight = self.weight.astype(mx.float32)
        else:
            self.biases = tensors['head.biases']
            self.group_size, remainder = divmod(hidden_size, self.scales.shape[1])
            self.bits, padding = divmod(self.weight.shape[1] * 32, hidden_size)
            if (self.weight.dtype != mx.uint32 or self.weight.shape[0] != vocab_size
                    or self.scales.shape[0] != vocab_size or self.biases.shape != self.scales.shape
                    or remainder or padding):
                raise ValueError('Incompatible packed vocabulary head')

    def __call__(self, rows, begin=0, end=None):
        # Widen before projection, not after: BF16 output collapses close scores
        # at the top-16 boundary. Slice before doing any work on vocabulary rows.
        x = rows.astype(mx.float32)
        w = self.weight[begin:end]
        if self.scales is None:
            return x @ w.T
        return mx.quantized_matmul(x, w, scales=self.scales[begin:end], biases=self.biases[begin:end],
                                   group_size=self.group_size, bits=self.bits)


def head_tensors(layer):
    if not hasattr(layer, 'scales'):
        return {'head': layer.weight.astype(mx.float32)}
    if layer.mode != 'affine':
        raise ValueError('AEON4 requires an affine or unquantized output head')
    return {'head': layer.weight, 'head.scales': layer.scales.astype(mx.float32),
            'head.biases': layer.biases.astype(mx.float32)}
