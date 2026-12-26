# Progress

**Phase:** 0 · Foundations (week 1)
**Next step:** naive 512x512 matmul in C++ vs NumPy, timed.

## Setup
- [x] NVIDIA driver: 620.73.04, RTX 2060 visible, 6144 MiB (2026-12-23)
- [x] Build tools, SSH server package, monitoring tools installed (2026-12-23)
- [ ] Never sleep, lid closed OK
- [ ] SSH from the Mac
- [x] `/data`: 1TB disk erased, ext4, label `data`, mounts at boot with `nofail`, 907GB free (2026-12-23)
- [ ] Health checks
- [x] Python env: `.venv`, uv, torch 2.16.0+cu132, transformers 5.27.1, fp16 matmul runs on the 2060 (2026-12-26)
- [ ] llama.cpp baseline

## Lessons
- [x] 1. Dot product and matrix x vector: check passes, logic by John (2026-12-23)
- [x] 2. Softmax: check passes, logic by John (2026-12-23)
- [x] 3. Attention for 3 tokens: check passes, logic by John (2026-12-24)
- [x] 4. Matrix multiplication: check passes, logic by John (2026-12-24)
- [x] 5. Inside Qwen2.5-0.5B (2026-12-26): attention, heads, layers on a real sentence. By-hand attention matches the model in all 24 layers; John explained layers, heads and feed-forward back.

## Decisions
- Maths starts from zero, pictures first.
- Logic first (2026-12-23): John writes the steps in plain English, Claude translates them literally into code, then John explains the code back. This replaces "John writes the engine code".
- Local inference only for now; cloud stays in phase 5.
- One short X post a day; the detail lives in `log/`.

## Open questions
- None yet
