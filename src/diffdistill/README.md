# Модули пакета

| Модуль | Назначение |
|---|---|
| runtime.py | MPS policy, CPU noise, metadata, SHA-256 |
| prepare.py | Pinned assets, checksums, deterministic splits |
| models.py | Frozen teacher, independent student, CNN discriminator |
| diffusion.py | Nested DDIM grid and exact progressive target |
| baseline.py | Teacher generation, synchronization, timings, visual grid |
| metrics.py | Inception-2048 FID with content-verified feature cache |
| cli.py | prepare / baseline / fid commands |

Полный training loop и EMA-resume относятся к этапу 2. CPU используется для шума, файлов и float64 Frechet; генератор работает на MPS.
