"""Check that PyTorch can really use the GPU.  Run:  python check_gpu.py"""

import torch


def main():
    print("PyTorch:", torch.__version__)
    if not torch.cuda.is_available():
        print("No usable GPU found. This project will use the CPU.")
        return

    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU chip type:", "sm_%d%d" % torch.cuda.get_device_capability(0))
    print("Chip types this PyTorch supports:", ", ".join(torch.cuda.get_arch_list()))
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Do the same multiplication on both and compare the answers.
    torch.manual_seed(0)
    a, b = torch.rand(1000, 1000), torch.rand(1000, 1000)
    gpu_answer = (a.cuda() @ b.cuda()).cpu()
    assert torch.allclose(a @ b, gpu_answer, rtol=1e-4), "GPU and CPU answers differ!"
    print("Multiplication: GPU and CPU answers match.")

    # Train one weight for a few steps: the GPU must also handle training.
    x = torch.rand(1000, 1, device="cuda")
    layer = torch.nn.Linear(1, 1).cuda()
    optimizer = torch.optim.Adam(layer.parameters(), lr=0.1)
    losses = []
    for _ in range(200):
        optimizer.zero_grad()
        loss = ((layer(x) - 3 * x) ** 2).mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 100, "Training on the GPU did not work!"
    print(f"Tiny training run on the GPU: error fell from {losses[0]:.4f} to {losses[-1]:.6f}.")


if __name__ == "__main__":
    main()
