"""Qwen4 DFlash2 training operations on flat safetensors weights."""

import mlx.core as mx


Weights = dict[str, mx.array]


def _linear(x: mx.array, weight: mx.array) -> mx.array:
    return x.astype(weight.dtype) @ weight.T


def project(weights: Weights, taps: mx.array) -> mx.array:
    """Project concatenated target layer outputs [N, 5*H] once per capture."""
    features = _linear(taps, weights["fc.weight"])
    return mx.fast.rms_norm(features, weights["hidden_norm.weight"], 1e-6)


def select(weights: Weights, rows: mx.array, logits: mx.array,
           candidates: mx.array, previous: mx.array) -> mx.array:
    """Correct the unary logits [..., K] using global predecessor and candidate IDs."""
    prefix = "candidate_selector."
    state = _linear(rows, weights[prefix + "hidden_projection.weight"]).astype(mx.float32)
    predecessors = weights[prefix + "predecessor_codebook"][previous]
    successors = weights[prefix + "successor_codebook"][candidates]
    if previous.ndim == 2:
        # Training only needs the edge after each teacher predecessor.
        return logits + (successors @ (state * predecessors)[..., None]).squeeze(-1)
    edges = (state[..., None, :] * predecessors) @ successors.swapaxes(-1, -2)
    return logits[..., None, :] + edges


def _kernel(weights: Weights, prefix: str, x: mx.array) -> mx.array:
    # One row predicts both input and output filters, each with two taps.
    delta = _linear(x, weights[prefix + "kernel_projection.weight"])
    delta = delta.reshape(*x.shape[:2], 2, 2, -1, 1).astype(mx.float32)
    base = weights[prefix + "base_kernel"].reshape(2, 2, delta.shape[-2], -1)
    return base + delta


def _convolve(x: mx.array, kernel: mx.array) -> mx.array:
    # Every block starts with a zero predecessor, never the previous anchor's tail.
    grouped = x.reshape(*x.shape[:2], *kernel.shape[-2:])
    previous = mx.concatenate([mx.zeros_like(grouped[:, :1]), grouped[:, :-1]], axis=1)
    return (grouped * kernel[:, :, 0] + previous * kernel[:, :, 1]).reshape(x.shape)


def _visibility(anchors: mx.array, length: int, block: int, window: int) -> mx.array:
    # Splash counts the query itself in the window. Each successive proposal
    # therefore loses another old key, even though no new target rows arrive.
    row = mx.arange(block)
    key = mx.arange(length)
    start = anchors[:, None, None] + row[:, None] - (window - 1)
    past = (key < anchors[:, None, None]) & (key >= start)
    causal = mx.broadcast_to(row <= row[:, None], (anchors.size, block, block))
    return mx.concatenate([past, causal], axis=-1)[:, None, :, :]


def _attention(weights: Weights, prefix: str, config: dict, x: mx.array,
               context: mx.array, anchors: mx.array, visible: mx.array) -> mx.array:
    count, block, _ = x.shape
    length = context.shape[0]
    kv = config["num_key_value_heads"]
    share = config["num_attention_heads"] // kv
    dim = config["head_dim"]

    def heads(source, name, offset):
        y = _linear(source, weights[prefix + name + "_proj.weight"])
        y = y.reshape(*source.shape[:-1], -1, dim).swapaxes(-2, -3)
        if name != "v":
            y = mx.fast.rms_norm(y, weights[prefix + name + "_norm.weight"],
                                 config["rms_norm_eps"])
            y = mx.fast.rope(y, dim, traditional=False, base=config["rope_theta"],
                             scale=1.0, offset=offset)
        return y.astype(mx.float32)

    # Fold all queries of each KV head into a single matrix for the shared
    # prefix. Only the eight local keys and values vary by anchor.
    queries = heads(x, "q", anchors).reshape(count, kv, share * block, dim).swapaxes(0, 1)
    keys = heads(x, "k", anchors).swapaxes(0, 1)
    values = heads(x, "v", anchors).swapaxes(0, 1)
    past_keys = heads(context, "k", 0)
    past_values = heads(context, "v", 0)
    past = queries.reshape(kv, -1, dim) @ past_keys.swapaxes(-1, -2)
    local = queries @ keys.swapaxes(-1, -2)
    scores = mx.concatenate([past.reshape(kv, count, share * block, length), local], axis=-1)
    scores = scores.reshape(kv, count, share, block, length + block)
    scores = mx.where(visible, scores * (dim ** -0.5), -mx.inf)
    prob = mx.softmax(scores, axis=-1).reshape(kv, count, share * block, length + block)
    shared = prob[..., :length].reshape(kv, count * share * block, length) @ past_values
    output = shared.reshape(queries.shape) + prob[..., length:] @ values
    output = output.swapaxes(0, 1).reshape(count, kv * share, block, dim)
    output = output.swapaxes(1, 2).reshape(count, block, -1)
    return _linear(output, weights[prefix + "o_proj.weight"])


def forward(weights: Weights, config: dict, context: mx.array, anchors: mx.array,
            tokens: mx.array, embedding: mx.array) -> mx.array:
    """Return [anchors, block-1, hidden] proposal states, excluding the anchor.

    `context` is one projected sequence slice. `anchors` are positions relative
    to its first row and `tokens` are the corresponding pending token IDs.
    """
    flash = config["dflash_config"]
    block = flash["block_size"]
    masks = mx.full((anchors.size, block - 1), flash["mask_token_id"], dtype=tokens.dtype)
    ids = mx.concatenate([tokens[:, None], masks], axis=1)
    x = embedding[ids].astype(weights["layers.0.input_layernorm.weight"].dtype)
    visible = _visibility(anchors, context.shape[0], block, config["sliding_window"])
    eps = config["rms_norm_eps"]
    for i in range(config["num_hidden_layers"]):
        layer = f"layers.{i}."
        h = mx.fast.rms_norm(x, weights[layer + "input_layernorm.weight"], eps)
        kernel = _kernel(weights, layer + "attention_conv.", h)
        h = _convolve(h, kernel[:, :, 0])
        h = _attention(weights, layer + "self_attn.", config, h, context, anchors, visible)
        x = (x + _convolve(h, kernel[:, :, 1])).astype(x.dtype)

        h = mx.fast.rms_norm(x, weights[layer + "post_attention_layernorm.weight"], eps)
        kernel = _kernel(weights, layer + "mlp_conv.", h)
        h = _convolve(h, kernel[:, :, 0])
        gate = _linear(h, weights[layer + "mlp.gate_proj.weight"])
        up = _linear(h, weights[layer + "mlp.up_proj.weight"])
        h = _linear((gate * mx.sigmoid(gate)) * up, weights[layer + "mlp.down_proj.weight"])
        x = (x + _convolve(h, kernel[:, :, 1])).astype(x.dtype)
    return mx.fast.rms_norm(x[:, 1:], weights["norm.weight"], eps)
