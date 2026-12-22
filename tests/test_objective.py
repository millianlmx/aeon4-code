"""CPU-sized numerical checks. No target, draft checkpoint or live server."""

import json
from pathlib import Path
import random
import tempfile
import unittest

import mlx.core as mx
import numpy as np

from draft import network, objective
from draft.checkpoint import splash_weights
from draft.head import VocabHead
from draft.samples import Batch, Sample, batch, split_samples
from draft.train import _replay_turn


class ObjectiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.cpu)

    def test_histories_select_per_anchor_and_expire_after_64(self):
        ids = np.zeros(150, dtype=np.int32)
        ids[[0, 1, 2, 67, 69, 70]] = [95743, 95744, 148288, 148287, 248000, 248319]
        got = objective.proposal_widths(ids, np.array([0, 1, 2, 65, 66, 67, 130, 131]))
        np.testing.assert_array_equal(got, [95744, 148288, 248000, 248000, 95744, 148288, 148288, 95744])

    def test_logits_keep_special_tokens_and_exclude_other_lanes_vocabulary(self):
        head = VocabHead({"head": mx.arange(384, dtype=mx.float32).reshape(-1, 1)}, 384, 1)
        logits, front, tail = objective._logits(mx.ones((2, 1, 1)), head, np.array([8, 24]))
        self.assertEqual((front, tail), (24, 64))
        gathered = np.asarray(logits[:, 0])
        np.testing.assert_equal(gathered[0, [7, 8, 23, 24, -1]], [7, -np.inf, -np.inf, 64, 383])
        np.testing.assert_equal(gathered[1, [7, 8, 23, 24, -1]], [7, 8, 23, 64, 383])
        idx, ok = objective._local(mx.array([[10, 64, 383]]), mx.array([[8]]), front, tail)
        self.assertEqual(idx.tolist(), [[0, 24, 343]])
        self.assertEqual(ok.tolist(), [[False, True, True]])

    def test_prefix_credit_stops_at_first_unsupported_prediction(self):
        supported = mx.array([[True, True, False, True]])
        log_p = mx.log(mx.array([[0.5, 0.25, 0.1, 1.0]]))
        loss = objective._prefix_loss(log_p, supported)
        np.testing.assert_allclose(np.asarray(loss), [[0.5, 0.875, 0.0, 0.0]])
        gradient = mx.grad(lambda t: objective._prefix_loss(t, supported).sum())(log_p)
        np.testing.assert_allclose(np.asarray(gradient), [[-0.625, -0.125, 0.0, 0.0]])

    def test_shortlist_respects_ties_across_the_special_token_gap(self):
        logits = mx.array([[[1., 2., 1., 2., 2., 1., 1.]]])
        unary, candidates = objective._shortlist(logits, 3, 248000, 4, ordered=True)
        self.assertEqual(candidates.tolist(), [[[1, 248000, 248001, 0]]])
        self.assertEqual(unary.tolist(), [[[2., 2., 2., 1.]]])

    def test_affine_head_projects_in_fp32_and_backpropagates_through_a_slice(self):
        weights = mx.arange(384 * 64, dtype=mx.float32).reshape(384, 64) / 1024
        codes, scales, biases = mx.quantize(weights.astype(mx.bfloat16), group_size=64, bits=4)
        head = VocabHead({"head": codes, "head.scales": scales.astype(mx.float32),
                          "head.biases": biases.astype(mx.float32)}, 384, 64)
        x = mx.arange(64, dtype=mx.float32).reshape(1, 1, -1) / 64
        result = head(x.astype(mx.bfloat16), 32, 96)
        # Expand nibbles independently in FP32. Dequantizing with BF16
        # coefficients rounds each weight before casting the result to FP32.
        shifts = np.arange(0, 32, 4, dtype=np.uint32)
        values = (np.asarray(codes[32:96])[..., None] >> shifts) & 15
        reference = values.reshape(64, 64).astype(np.float32) * np.asarray(scales[32:96].astype(mx.float32))
        reference += np.asarray(biases[32:96].astype(mx.float32))
        self.assertEqual(result.dtype, mx.float32)
        np.testing.assert_allclose(np.asarray(result), np.asarray(x) @ reference.T, rtol=2e-6)
        dx = mx.grad(lambda v: head(v, 32, 96).sum())(x)
        np.testing.assert_allclose(np.asarray(dx[0, 0]), reference.sum(axis=0), rtol=2e-6)

    def test_replay_resumes_at_misses_and_scores_partial_tail_across_batches(self):
        config = dict(block_size=8, sliding_window=8, hidden_size=4, vocab_size=248320,
                      num_hidden_layers=0, rms_norm_eps=1e-6,
                      dflash_config=dict(block_size=8, mask_token_id=1, selector_top_k=16))
        weights = {"layers.0.input_layernorm.weight": mx.ones((4,)), "norm.weight": mx.ones((4,)),
                   "candidate_selector.hidden_projection.weight": mx.zeros((1, 4)),
                   "candidate_selector.predecessor_codebook": mx.zeros((1000, 1)),
                   "candidate_selector.successor_codebook": mx.zeros((1000, 1))}
        embedding = mx.ones((1000, 4))
        matrix = mx.zeros((248320, 4))
        matrix[3] = 50
        head = VocabHead({"head": matrix}, 248320, 4)
        ids = np.array([4, 5, 6, 2, 3, 3, 888, 3, 3, 999, 3, 3], dtype=np.int32)
        with tempfile.TemporaryDirectory() as folder:
            sample = Sample(Path(folder) / "tail.npz", "edit", 3)
            np.savez(sample.path, ids=ids, context=np.zeros((len(ids) - 1, 4), dtype=np.float16))
            single = _replay_turn(weights, config, embedding, head, sample, 1)
            self.assertEqual(single, _replay_turn(weights, config, embedding, head, sample, 8))
        self.assertEqual(single["cycles"], 3)
        self.assertEqual(single["accepted"], 6)
        self.assertEqual(single["support_miss"], 2)
        self.assertEqual(single["retained"], 8)

    def test_capture_offsets_and_first_complete_block(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "turn.npz"
            prompt = 12
            ids = np.arange(prompt + 8, dtype=np.int32)
            ids[-1] = 248046
            teacher = np.repeat(ids[prompt + 1:, None], 32, axis=1)
            context = np.repeat(ids[:-1, None], 4, axis=1).astype(np.float16)
            np.savez(path, ids=ids, context=context, teacher_ids=teacher,
                     teacher_logits=np.zeros((7, 32), dtype=np.float16))
            config = dict(block_size=8, sliding_window=8, hidden_size=4, vocab_size=248320)
            data = batch(Sample(path, "code", prompt), 8, random.Random(7), config)
            self.assertEqual(data.anchors.tolist(), [8])
            self.assertEqual(data.tokens.tolist(), [ids[prompt:].tolist()])
            self.assertEqual(data.teacher_ids[0, :, 0].tolist(), ids[prompt + 1:].tolist())
            self.assertEqual(data.context[:, 0].tolist(), list(range(4, 12)))
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                batch(Sample(path, "code", prompt + 1), 8, random.Random(7), config)

    def test_related_and_duplicate_captures_cannot_cross_the_holdout(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name in ("a.npz", "b.npz"):
                (root / name).touch()
            first = dict(split="train", file="a.npz", kind="agent", group="one", prompt=12)
            for held in (dict(first, split="held", file="b.npz"), dict(first, split="held", group="two")):
                with self.assertRaises(ValueError):
                    split_samples(root, json.dumps(first) + "\n" + json.dumps(held))

    def test_packed_projection_has_straight_through_gradients_but_not_rounded_codebooks(self):
        x = mx.arange(128, dtype=mx.float32).reshape(2, 64) / 1024
        key = "candidate_selector.hidden_projection.weight"
        codebook = "candidate_selector.successor_codebook"
        w = splash_weights({key: x, codebook: x})
        self.assertFalse(mx.array_equal(w[key], w[codebook]).item())
        self.assertTrue(mx.array_equal(w[codebook], x.astype(mx.bfloat16)).item())
        gradient = mx.grad(lambda t: splash_weights({key: t})[key].astype(mx.float32).sum())(x)
        np.testing.assert_array_equal(np.asarray(gradient), np.ones((2, 64)))

    def test_distillation_backpropagates_through_selector_and_quantized_backbone(self):
        rng = np.random.default_rng(42)

        def array(*shape):
            return mx.array(rng.normal(scale=0.1, size=shape).astype(np.float32))

        cfg = dict(dflash_config=dict(block_size=8, selector_top_k=16, mask_token_id=12),
                   num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                   rms_norm_eps=1e-6, rope_theta=10000, sliding_window=16)
        weights = {"norm.weight": mx.ones(64),
                   "candidate_selector.hidden_projection.weight": array(8, 64),
                   "candidate_selector.predecessor_codebook": array(384, 8),
                   "candidate_selector.successor_codebook": array(384, 8)}
        for name in ("input_layernorm", "post_attention_layernorm"):
            weights[f"layers.0.{name}.weight"] = mx.ones(64)
        for name in ("q", "k"):
            weights[f"layers.0.self_attn.{name}_norm.weight"] = mx.ones(16)
        for name in ("q", "k", "v", "o"):
            weights[f"layers.0.self_attn.{name}_proj.weight"] = array(32 if name in "kv" else 64, 64)
        for name in ("gate", "up", "down"):
            weights[f"layers.0.mlp.{name}_proj.weight"] = array(64, 64)
        for branch in ("attention_conv", "mlp_conv"):
            weights[f"layers.0.{branch}.base_kernel"] = array(2, 2, 64)
            weights[f"layers.0.{branch}.kernel_projection.weight"] = array(16, 64)
        embedding, ctx = array(384, 64), array(5, 64)
        tokens = mx.arange(8)[None]
        teacher = mx.broadcast_to(mx.arange(32), (1, 7, 32))
        data = Batch(ctx, mx.array([5]), tokens, np.array([32]), teacher, array(1, 7, 32), mx.array([0]))
        rows = network.forward(splash_weights(weights), cfg, ctx, data.anchors, tokens[:, 0], embedding)
        matrix = mx.concatenate([array(1, 64), rows[0].astype(mx.float32) * 0.02, array(376, 64) * 0.01])
        head = VocabHead({"head": matrix}, 384, 64)
        def loss(w, example):
            return objective.loss(splash_weights(w), cfg, embedding, head, example)

        value, grads = mx.value_and_grad(loss)(weights, data)
        self.assertTrue(np.isfinite(value.item()))
        for name in ("candidate_selector.hidden_projection.weight", "candidate_selector.successor_codebook",
                     "layers.0.self_attn.k_proj.weight", "layers.0.mlp.down_proj.weight"):
            grad = np.asarray(grads[name])
            self.assertTrue(np.isfinite(grad).all(), name)
            self.assertGreater(np.linalg.norm(grad), 0, name)
