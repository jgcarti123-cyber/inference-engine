# Progress

**Phase:** 0 · Foundations (week 1)
**Next step:** lesson 3 (attention by hand for 3 tokens).

## Setup
- [x] NVIDIA driver: 620.73.04, RTX 2060 visible, 6144 MiB (2026-12-23)
- [x] Build tools, SSH server package, monitoring tools installed (2026-12-23)
- [ ] Never sleep, lid closed OK
- [ ] SSH from the Mac
- [x] `/data`: 1TB disk erased, ext4, label `data`, mounts at boot with `nofail`, 907GB free (2026-12-23)
- [ ] Health checks
- [ ] Python env (uv, PyTorch)
- [ ] llama.cpp baseline

## Lessons
- [x] 1. Dot product and matrix x vector: check passes, logic by John (2026-12-23)
- [x] 2. Softmax: check passes, logic by John (2026-12-23)
- [ ] 3. Attention by hand for 3 tokens

## Decisions
- Maths starts from zero, pictures first.
- Logic first (2026-12-23): John writes the steps in plain English, Claude translates them literally into code, then John explains the code back. This replaces "John writes the engine code".
- Local inference only for now; cloud stays in phase 5.
- One short X post a day; the detail lives in `log/`.

## Open questions
- None yet
