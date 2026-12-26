"""Check that PyTorch can use the GPU, and measure a rough matrix-multiply speed.

    python common/check_gpu.py
"""
import time

import torch
import transformers

print(f"PyTorch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch sees no GPU. Check that `nvidia-smi` works; its driver must be version 560 or newer.")

props = torch.cuda.get_device_properties(0)
bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GiB, bf16 supported: {bf16}")
if props.total_memory < 20 * 2**30:
    print("This GPU has less than 20 GiB: train Whisper Small with batch_size 8 and accumulate 2.")

dtype = torch.bfloat16 if bf16 else torch.float16
size, repeats = 8192, 50
x = torch.randn(size, size, device="cuda", dtype=dtype)
for _ in range(5):  # warm-up, so one-time setup isn't timed
    x @ x
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(repeats):
    x @ x
torch.cuda.synchronize()
seconds = time.perf_counter() - start
print(f"{str(dtype).removeprefix('torch.')} matrix multiply: {2 * size**3 * repeats / seconds / 1e12:.0f} TFLOPS")
