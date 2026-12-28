#!/usr/bin/env python3
"""Export a Whisper large-v3-turbo decoder token fixture.

ENCODER_F32 is a headerless little-endian float32 [1500, 1280] matrix,
normally the final, normalized encoder output. An intermediate y.f32 from
prepare_encoder_fixture.py can be used as a labeled approximation instead.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from prepare_encoder_fixture import Checkpoint, WIDTH, gelu, norm, save

SOURCE_ROWS = 1500
HEAD_WIDTH = 64
FFN_WIDTH = 5120
VOCAB = 51866
MAX_PROMPT_ROWS = 448
DECODER_LAYERS = 4
# Turbo generation_config.json: start of transcript, English, transcribe,
# no timestamps. Turbo's additional language shifts the last two IDs.
PROMPT = (50258, 50259, 50360, 50364)


class DecoderCheckpoint(Checkpoint):
    def tensor(self, name, shape):
        name = "model.decoder." + name
        item = self.header.get(name)
        if item is None or item.get("dtype") != "F16" or item.get("shape") != list(shape):
            raise ValueError(f"expected F16 checkpoint tensor {name} with shape {shape}; got {item}")
        begin, end = item["data_offsets"]
        size = math.prod(shape)
        if begin < 0 or end - begin != size * 2 or self.start + end > len(self.map):
            raise ValueError(f"invalid data offsets for {name}")
        return np.frombuffer(self.map, dtype="<f2", count=size,
                             offset=self.start + begin).reshape(shape).astype(np.float32)


def attention(q, k, v, mask=None):
    result = np.empty_like(q)
    for start in range(0, WIDTH, HEAD_WIDTH):
        head = slice(start, start + HEAD_WIDTH)
        scores = (q[:, head] @ k[:, head].T) * np.float32(HEAD_WIDTH ** -0.5)
        if mask is not None:
            scores[mask] = -np.inf
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        result[:, head] = scores @ v[:, head]
    return result


def save_parameters(read, outdir, fixture_name, checkpoint_name, width, inputs=None):
    shape = (width,) if inputs is None else (width, inputs)
    weight = read(checkpoint_name + ".weight", shape)
    bias = read(checkpoint_name + ".bias", (width,))
    save(outdir, fixture_name + "_w", weight)
    save(outdir, fixture_name + "_b", bias)
    return weight, bias


def project(x, params):
    w, b = params
    return x @ w.T + b


def generate_layer(checkpoint, encoder, x, causal, outdir, index):
    prefix = f"layers.{index}."

    def layer(name, shape):
        return checkpoint.tensor(prefix + name, shape)

    def parameters(fixture_name, checkpoint_name, width, inputs=None):
        return save_parameters(layer, outdir, fixture_name, checkpoint_name, width, inputs)

    save(outdir, "x", x[-1])
    save(outdir, "prompt_x", x)
    self_norm = parameters("self_norm", "self_attn_layer_norm", WIDTH)
    self_w = np.concatenate([layer(f"self_attn.{kind}_proj.weight", (WIDTH, WIDTH))
                             for kind in ("q", "k", "v")])
    self_b = np.concatenate((layer("self_attn.q_proj.bias", (WIDTH,)),
                             np.zeros(WIDTH, dtype=np.float32),
                             layer("self_attn.v_proj.bias", (WIDTH,))))
    save(outdir, "self_qkv_w", self_w)
    save(outdir, "self_qkv_b", self_b)
    q, k, v = np.split(project(norm(x, *self_norm), (self_w, self_b)), 3, axis=-1)
    kv = np.concatenate((k, v), axis=-1)
    save(outdir, "self_cache", kv[:-1])
    save(outdir, "ref_kv", kv[-1])
    self_out = parameters("self_out", "self_attn.out_proj", WIDTH, WIDTH)
    x = x + project(attention(q, k, v, causal), self_out)

    cross_norm = parameters("cross_norm", "encoder_attn_layer_norm", WIDTH)
    cross_q = parameters("cross_q", "encoder_attn.q_proj", WIDTH, WIDTH)
    cross_out = parameters("cross_out", "encoder_attn.out_proj", WIDTH, WIDTH)
    k_w = layer("encoder_attn.k_proj.weight", (WIDTH, WIDTH))
    v_w = layer("encoder_attn.v_proj.weight", (WIDTH, WIDTH))
    v_b = layer("encoder_attn.v_proj.bias", (WIDTH,))
    save(outdir, "cross_kv_w", np.concatenate((k_w, v_w)))
    save(outdir, "cross_kv_b", np.concatenate((np.zeros_like(v_b), v_b)))
    # Keep the separate reference projections used by the original fixture.
    k = encoder @ k_w.T
    v = project(encoder, (v_w, v_b))
    save(outdir, "cross_cache", np.concatenate((k, v), axis=-1))
    q = project(norm(x, *cross_norm), cross_q)
    x += project(attention(q, k, v), cross_out)

    ffn_norm = parameters("ffn_norm", "final_layer_norm", WIDTH)
    up = parameters("up", "fc1", FFN_WIDTH, WIDTH)
    down = parameters("down", "fc2", WIDTH, FFN_WIDTH)
    x += project(gelu(project(norm(x, *ffn_norm), up)), down)
    save(outdir, "ref_y", x[-1])
    return x


def generate(checkpoint, encoder, outdir, layers=1, prompt_tokens=PROMPT):
    token_w = checkpoint.tensor("embed_tokens.weight", (VOCAB, WIDTH))
    positions = checkpoint.tensor("embed_positions.weight", (MAX_PROMPT_ROWS, WIDTH))
    rows = len(prompt_tokens)
    x = token_w[list(prompt_tokens)] + positions[:rows]
    save(outdir, "token_w", token_w)

    causal = np.triu(np.ones((rows, rows), dtype=bool), k=1)
    for index in range(layers):
        layer_dir = outdir / f"layer_{index}" if index else outdir
        if index:
            layer_dir.mkdir(exist_ok=True)
        # All positions continue to the next block; files snapshot only the last step.
        x = generate_layer(checkpoint, encoder, x, causal, layer_dir, index)

    final_norm = save_parameters(checkpoint.tensor, outdir, "final_norm", "layer_norm", WIDTH)
    save(outdir, "ref_logits", norm(x[-1], *final_norm) @ token_w.T)


def prompt_token(value):
    token = int(value)
    if not 0 <= token < VOCAB:
        raise argparse.ArgumentTypeError(f"token ID must be in [0, {VOCAB - 1}]")
    return token


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, metavar="CHECKPOINT")
    parser.add_argument("encoder", type=Path, metavar="ENCODER_F32")
    parser.add_argument("outdir", type=Path, metavar="OUTDIR")
    parser.add_argument("--layers", type=int, choices=range(1, DECODER_LAYERS + 1), default=1,
                        help="number of decoder blocks to export (default: 1)")
    parser.add_argument("--prompt-tokens", type=prompt_token, nargs="+", default=PROMPT,
                        metavar="ID", help=f"1 to {MAX_PROMPT_ROWS} prompt token IDs; defaults to the English transcription prompt")
    parser.add_argument("--intermediate-encoder-layer", type=int, metavar="INDEX",
                        help="zero-based layer index for an intermediate encoder input")
    args = parser.parse_args()
    if len(args.prompt_tokens) > MAX_PROMPT_ROWS:
        parser.error(f"--prompt-tokens accepts at most {MAX_PROMPT_ROWS} token IDs")
    layer_index = args.intermediate_encoder_layer
    if layer_index is None and args.encoder.name == "y.f32":
        # Existing encoder fixtures name later blocks layer_N/y.f32.
        name = args.encoder.parent.name
        if name.startswith("layer_") and name[6:].isdecimal():
            layer_index = int(name[6:])
    if layer_index is not None and not 0 <= layer_index < 32:
        parser.error("intermediate encoder layer index must be in [0, 31]")
    dtype = np.dtype("<f4")
    expected_bytes = SOURCE_ROWS * WIDTH * dtype.itemsize
    if args.encoder.stat().st_size != expected_bytes:
        parser.error(f"{args.encoder} must contain exactly {expected_bytes} bytes")
    encoder = np.fromfile(args.encoder, dtype=dtype).reshape(SOURCE_ROWS, WIDTH)
    args.outdir.mkdir(parents=True, exist_ok=True)
    checkpoint = DecoderCheckpoint(args.checkpoint)
    try:
        generate(checkpoint, encoder, args.outdir, args.layers, args.prompt_tokens)
    finally:
        checkpoint.close()

    logits = f"block {args.layers - 1} output, decoder-global norm, tied token head"
    logits += "; full-model decoder head" if args.layers == DECODER_LAYERS else "; not full-model logits"
    metadata = {
        "encoder_file": str(args.encoder),
        "encoder_output": ("intermediate" if layer_index is not None else "final_supplied"),
        "encoder_intermediate_layer": layer_index,
        "encoder_approximation": layer_index is not None,
        "prompt_tokens": args.prompt_tokens,
        "cached_prompt_rows": len(args.prompt_tokens) - 1,
        "decoder_layer": 0,
        "decoder_layers": args.layers,
        "cache_layout": "row-major [K|V], head-major within K and V",
        "ref_logits": logits,
    }
    (args.outdir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
