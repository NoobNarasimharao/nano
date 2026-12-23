import time

import torch

from model.config import NanoConfig
from model.nanolm import NanoLM


def main():

    print("=" * 50)
    print("NANO GPU BENCHMARK")
    print("=" * 50)

    print("PyTorch:", torch.__version__)

    print("CUDA runtime:", torch.version.cuda)

    print(
        "CUDA available:",
        torch.cuda.is_available()
    )

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is unavailable."
        )

    device = torch.device("cuda")

    properties = (
        torch.cuda.get_device_properties(0)
    )

    print("GPU:", properties.name)

    print(
        "VRAM:",
        round(
            properties.total_memory / 1024**3,
            2
        ),
        "GB"
    )

    bf16 = torch.cuda.is_bf16_supported()

    print("BF16:", bf16)

    config = NanoConfig.base(
        vocab_size=32768
    )

    model = NanoLM(config).to(device)

    print(
        "Parameters:",
        f"{model.count_parameters():,}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        fused=True
    )

    batch_size = 2
    seq_len = 512
    steps = 20
    warmup = 3

    tokens = torch.randint(
        0,
        config.vocab_size,
        (batch_size, seq_len + 1),
        device=device
    )

    x = tokens[:, :-1]
    y = tokens[:, 1:]

    model.train()

    torch.cuda.reset_peak_memory_stats()

    start = None

    for step in range(steps + warmup):

        if step == warmup:

            torch.cuda.synchronize()

            start = time.perf_counter()

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=bf16
        ):

            _, loss = model(x, y)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        if step % 5 == 0:

            print(
                f"Step {step:02d} | "
                f"Loss: {loss.item():.4f}"
            )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    total_tokens = (
        batch_size * seq_len * steps
    )

    speed = total_tokens / elapsed

    print("\nBENCHMARK RESULTS")

    print(
        "Training throughput:",
        f"{speed:,.0f} tokens/sec"
    )

    print(
        "Peak allocated VRAM:",
        round(
            torch.cuda.max_memory_allocated()
            / 1024**3,
            2
        ),
        "GB"
    )

    print(
        "Peak reserved VRAM:",
        round(
            torch.cuda.max_memory_reserved()
            / 1024**3,
            2
        ),
        "GB"
    )

    print(
        "Estimated 100M token time:",
        round(100_000_000 / speed / 3600, 2),
        "hours"
    )

    print(
        "Estimated 1B token time:",
        round(1_000_000_000 / speed / 3600, 2),
        "hours"
    )


if __name__ == "__main__":

    main()