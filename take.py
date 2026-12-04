import torch
import time
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument("--gb", type=float, default=20)
args = parser.parse_args()

torch.cuda.set_device(args.gpu)
device = torch.device(f"cuda:{args.gpu}")

size = int(args.gb * 1024**3)

# 分配显存
buffer = torch.empty(size, dtype=torch.uint8, device=device)
buffer.zero_()
torch.cuda.synchronize()

print(f"GPU: {torch.cuda.get_device_name(device)}", flush=True)
print(f"Allocated: {args.gb} GiB", flush=True)
print("Press Ctrl+C to release GPU memory.", flush=True)

try:
    time.sleep(48 * 3600)
except KeyboardInterrupt:
    print("\nStopped manually.")
finally:
    del buffer
    torch.cuda.empty_cache()
    print("GPU memory released.")