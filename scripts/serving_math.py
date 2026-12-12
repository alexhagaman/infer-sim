import json
import argparse
from collections.abc import Sequence

PRECISION_BYTES = {"fp16": 2.0, "int8": 1.0, "int4": 0.5}


def compute_vram_gb(
    params_b: float,
    precision: str,
    layers: int,
    kv_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
) -> dict[str, float]:
    """Compute weights, KV-cache, and total VRAM footprint in GiB."""
    if precision not in PRECISION_BYTES:
        raise ValueError(f"Unsupported precision: {precision}")
    bytes_per_param = PRECISION_BYTES[precision]
    weights_gb = (params_b * 1e9 * bytes_per_param) / (1024**3)
    kv_bytes_per_tok = 2 * layers * kv_heads * head_dim * max(bytes_per_param, 1.0)
    kv_gb = (kv_bytes_per_tok * seq_len * batch_size) / (1024**3)
    overhead_gb = weights_gb * 0.08 + 0.6
    return {
        "weights_gb": round(weights_gb, 3),
        "kv_gb": round(kv_gb, 3),
        "overhead_gb": round(overhead_gb, 3),
        "total_gb": round(weights_gb + kv_gb + overhead_gb, 3),
    }


def routing_cost_per_million(
    small_pct: float,
    small_cost: float = 0.15,
    large_cost: float = 1.20,
) -> float:
    """Calculate blended $/1M tokens for a two-tier model router."""
    w = min(max(small_pct, 0.0), 100.0) / 100.0
    return round(w * small_cost + (1.0 - w) * large_cost, 4)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compute LLM serving VRAM footprint.")
    parser.add_argument("--params-b", type=float, default=70.0)
    parser.add_argument("--precision", choices=list(PRECISION_BYTES), default="int4")
    parser.add_argument("--layers", type=int, default=80)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    res = compute_vram_gb(
        args.params_b,
        args.precision,
        args.layers,
        args.kv_heads,
        args.head_dim,
        args.seq_len,
        args.batch_size,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
