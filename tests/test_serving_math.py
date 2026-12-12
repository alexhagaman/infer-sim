from scripts.serving_math import compute_vram_gb, routing_cost_per_million


def test_int4_quantization_halves_weight_footprint():
    fp16 = compute_vram_gb(8.0, "fp16", 32, 8, 128, 4096, 1)
    int4 = compute_vram_gb(8.0, "int4", 32, 8, 128, 4096, 1)
    assert int4["weights_gb"] < fp16["weights_gb"] * 0.3


def test_routing_cost_blends_linearly():
    assert routing_cost_per_million(100.0) == 0.15
    assert routing_cost_per_million(0.0) == 1.2
    assert routing_cost_per_million(50.0) == 0.675
