"""Tiny CPU-only Qwen4 draft cases. No checkpoints required."""

import unittest

import mlx.core as mx
import numpy as np

from draft.network import forward, project, select


class NetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(mx.set_default_device, mx.default_device())
        mx.set_default_device(mx.cpu)

    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.config = {
            "dflash_config": {"block_size": 8, "mask_token_id": 9, "conv_group_size": 4},
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "rope_theta": 100,
            "sliding_window": 9,
            "rms_norm_eps": 1e-6,
        }

    def random(self, *shape):
        return mx.array(self.rng.normal(scale=0.2, size=shape).astype(np.float32))

    def layer(self):
        weights = {
            "input_layernorm.weight": mx.ones(16),
            "post_attention_layernorm.weight": mx.ones(16),
            "self_attn.q_norm.weight": mx.ones(4),
            "self_attn.k_norm.weight": mx.ones(4),
            "self_attn.q_proj.weight": self.random(16, 16),
            "self_attn.k_proj.weight": self.random(8, 16),
            "self_attn.v_proj.weight": self.random(8, 16),
            "self_attn.o_proj.weight": self.random(16, 16),
            "mlp.gate_proj.weight": self.random(24, 16),
            "mlp.up_proj.weight": self.random(24, 16),
            "mlp.down_proj.weight": self.random(16, 24),
        }
        for name in ("attention_conv", "mlp_conv"):
            weights[name + ".kernel_projection.weight"] = self.random(16, 16)
            weights[name + ".base_kernel"] = self.random(2, 2, 16)
        return {"layers.0." + k: v for k, v in weights.items()} | {"norm.weight": mx.ones(16)}

    def test_project_normalizes_after_combining_taps(self):
        weights = {"fc.weight": mx.array([[1., -2., 1., 0.], [0., 1., 0., 2.]]),
                   "hidden_norm.weight": mx.array([2., 3.])}
        taps = mx.array([[1., 1., 4., -1.], [2., 2., 2., -1.]])
        expected = np.array([[6., -3.], [0., 0.]]) / np.sqrt(5 + 1e-6)
        np.testing.assert_allclose(np.asarray(project(weights, taps)), expected, atol=1e-6)

    def test_selector_uses_global_ids_and_predecessor_per_row(self):
        weights = {
            "candidate_selector.hidden_projection.weight": mx.array([[0., 1.], [2., 0.]]),
            "candidate_selector.predecessor_codebook": mx.array([[1., 0.], [0., 0.], [0., 1.]]),
            "candidate_selector.successor_codebook": mx.array([[1., 4.], [0., 0.], [2., -1.]]),
        }
        rows = mx.array([[[2., 3.], [2., 3.]]])
        logits = mx.array([[[1., 2.], [1., 2.]]])
        tables = {name: w.astype(mx.bfloat16) for name, w in weights.items()}
        scores = select(tables, rows, logits, mx.array([[[2, 0], [2, 0]]]), mx.array([[0, 2]]))
        np.testing.assert_array_equal(np.asarray(scores), [[[7., 5.], [-3., 18.]]])
        all_edges = select(tables, rows, logits, mx.array([[[2, 0], [2, 0]]]),
                           mx.array([[[0, 0], [2, 0]]]))
        np.testing.assert_array_equal(np.asarray(all_edges[0, 1]), [[-3., 18.], [7., 5.]])

    def test_causality_and_anchor_isolation(self):
        weights = self.layer()
        embedding, context = self.random(10, 16), self.random(14, 16)
        anchors, tokens = mx.array([4, 12]), mx.array([1, 7])
        rows = forward(weights, self.config, context, anchors, tokens, embedding)
        self.assertEqual(rows.shape, (2, 7, 16))
        # Drop all target rows at and after the first anchor, and the other block.
        first = forward(weights, self.config, context[:4], anchors[:1], tokens[:1], embedding)
        np.testing.assert_allclose(np.asarray(rows[:1]), np.asarray(first), atol=2e-5)
        # Removing later masks cannot change the earlier proposals.
        self.config["dflash_config"]["block_size"] = 3
        short = forward(weights, self.config, context, anchors, tokens, embedding)
        np.testing.assert_allclose(np.asarray(rows[:, :2]), np.asarray(short), atol=2e-5)

    def test_each_proposal_sees_its_own_window_and_kv_group(self):
        # Keep the dynamic filters around attention but drop the MLP branch.
        weights = self.layer()
        weights["layers.0.mlp.down_proj.weight"] = mx.zeros((16, 24))
        weights["layers.0.self_attn.o_proj.weight"] = mx.eye(16)
        embedding, context = self.random(10, 16), self.random(12, 16)
        rows = forward(weights, self.config, context, mx.array([10]), mx.array([2]), embedding)

        def norm(x):
            return x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + 1e-6)

        def project_head(x, name, head):
            matrix = np.asarray(weights[f"layers.0.self_attn.{name}_proj.weight"])
            return x @ matrix[4 * head:4 * head + 4].T

        def rotate(x, positions):
            # Neox pairs (0, 2) and (1, 3) rotate at different rates.
            angle = np.asarray(positions)[..., None] * np.array([1., 0.1])
            paired = norm(x).reshape(*x.shape[:-1], 2, 2)
            z = (paired[..., 0, :] + 1j * paired[..., 1, :]) * np.exp(1j * angle)
            return np.concatenate([z.real, z.imag], axis=-1)

        block = np.asarray(embedding)[[2] + [9] * 7]
        conv = "layers.0.attention_conv."
        base = np.asarray(weights[conv + "base_kernel"])
        delta = norm(block) @ np.asarray(weights[conv + "kernel_projection.weight"]).T

        def filter_rows(rows, side):
            result = np.zeros_like(rows)
            for i in range(len(rows)):
                for lag in range(min(i + 1, 2)):
                    offset = 8 * side + 4 * lag
                    coeff = base[side, lag] + delta[i, offset:offset + 4].repeat(4)
                    result[i] += coeff * rows[i - lag]
            return result

        sequence = np.concatenate([np.asarray(context)[:10], filter_rows(norm(block), 0)])
        outputs = []
        for position in range(10, 18):
            start = position - 8
            source = sequence[start:position + 1]
            heads = []
            for i in range(4):
                query = rotate(project_head(source[-1], "q", i), position)
                keys = rotate(project_head(source, "k", i // 2), np.arange(start, position + 1))
                prob = np.exp(keys @ query / 2)
                heads.append((prob / prob.sum()) @ project_head(source, "v", i // 2))
            outputs.append(np.concatenate(heads))
        expected = norm(block + filter_rows(np.asarray(outputs), 1))
        np.testing.assert_allclose(np.asarray(rows[0]), expected[1:], atol=2e-5)

    def test_gradients_reach_dynamic_filters_and_shared_context(self):
        weights = self.layer()
        context, embedding = self.random(9, 16), self.random(10, 16)
        direction = self.random(2, 7, 16)

        def loss(params, features):
            rows = forward(params, self.config, features, mx.array([0, 6]), mx.array([2, 3]), embedding)
            return mx.sum(rows * direction)

        _, (grad, dx) = mx.value_and_grad(loss, argnums=(0, 1))(weights, context)
        for key in ("attention_conv.kernel_projection.weight", "mlp_conv.base_kernel",
                    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "mlp.down_proj.weight"):
            g = np.asarray(grad["layers.0." + key])
            self.assertTrue(np.isfinite(g).all(), key)
            self.assertGreater(np.linalg.norm(g), 0, key)
        self.assertGreater(np.linalg.norm(np.asarray(dx[:6])), 0)
        np.testing.assert_array_equal(np.asarray(dx[6:]), 0.)
