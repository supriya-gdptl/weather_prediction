from datetime import datetime
import time
import statistics
import torch

from aurora import AuroraSmallPretrained, AuroraPretrained, Batch, Metadata

def get_small_model():
    model = AuroraSmallPretrained()
    model.load_checkpoint()
    model.eval()
    return model

def get_pretrained_model():
    model = AuroraPretrained()
    model.load_checkpoint()
    model.eval()
    return model

def get_data():
    batch = Batch(
        surf_vars={k: torch.randn(1, 2, 17, 32) for k in ("2t", "10u", "10v", "msl")},
        static_vars={k: torch.randn(17, 32) for k in ("lsm", "z", "slt")},
        atmos_vars={k: torch.randn(1, 2, 4, 17, 32) for k in ("z", "u", "v", "t", "q")},
        metadata=Metadata(
            lat=torch.linspace(90, -90, 17),
            lon=torch.linspace(0, 360, 32 + 1)[:-1],
            time=(datetime(2020, 6, 1, 12, 0),),
            atmos_levels=(100, 250, 500, 850),
        ),
    )
    return batch

def run_basic_inference(model, batch):
    with torch.inference_mode():
        prediction = model(batch)
    # prediction.surf_vars: torch.Size([1, 1, 16, 32])
    # prediction.static_vars["lsm"].shape: torch.Size([16, 32])
    print(prediction.surf_vars["2t"].shape)

def measure_inference_latency(model, batch):
    # Benchmark configuration
    WARMUP_RUNS = 5
    NUM_RUNS = 30

    latencies = []

    model.eval()
    # Determine the model's device.
    device = next(model.parameters()).device

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    with torch.inference_mode():

        # Step 1: Warm-up
        for _ in range(WARMUP_RUNS):
            _ = model(batch)

        synchronize()

        # Step 2: Measure inference latency
        for i in range(NUM_RUNS):

            synchronize()
            start = time.perf_counter()

            prediction = model(batch)

            synchronize()
            end = time.perf_counter()

            latency_ms = (end - start) * 1000
            latencies.append(latency_ms)

            del prediction

    # Step 3: Calculate statistics
    latencies_sorted = sorted(latencies)

    print("\nAurora Inference Benchmark")
    print("--------------------------")
    print(f"Device: {device}")
    print(f"Warm-up runs: {WARMUP_RUNS}")
    print(f"Measured runs: {NUM_RUNS}")
    print(f"Mean latency: {statistics.mean(latencies):.2f} ms")
    print(f"Median latency: {statistics.median(latencies):.2f} ms")
    print(f"Minimum latency: {min(latencies):.2f} ms")
    print(f"Maximum latency: {max(latencies):.2f} ms")
    print(f"Std deviation: {statistics.stdev(latencies):.2f} ms")
    print(f"P90 latency: {latencies_sorted[int(0.9 * (NUM_RUNS - 1))]:.2f} ms")

def count_parameters(model):
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_bytes = param_bytes + buffer_bytes

    print(f"Total parameters:     {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Parameter memory:     {param_bytes / (1024 ** 2):.2f} MB ({param_bytes / (1024 ** 3):.2f} GB)")
    print(f"Total weight+buffers: {total_bytes / (1024 ** 2):.2f} MB ({total_bytes / (1024 ** 3):.2f} GB)")

if __name__ == '__main__':
    model = get_pretrained_model()
    batch = get_data()
    # run_basic_inference(model, batch)
    measure_inference_latency(model, batch)
    # count_parameters(model)