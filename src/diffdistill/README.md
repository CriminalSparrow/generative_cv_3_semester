# Модули пакета

| Модуль | Назначение |
|---|---|
| runtime.py | Auto device CUDA → MPS → CPU, noise, metadata, SHA-256 |
| prepare.py | Pinned assets, checksums, deterministic splits |
| models.py | Frozen teacher, independent student, CNN discriminator |
| diffusion.py | Nested DDIM grid and exact progressive target |
| baseline.py | Teacher generation, synchronization, timings, visual grid |
| metrics.py | Inception-2048 FID with content-verified feature cache |
| cli.py | Подготовка данных, baseline, пилот, обучение и оценка |
| data.py | Индексы CIFAR и воспроизводимый порядок мини-батчей |
| training.py | Обучение PD, ветвление, GAN, EMA и восстановление |
| evaluation.py | Итоговые FID, скорость, примеры и контрольные суммы |
| diversity.py | Precision, recall и расстояния до соседей |

Устройство генератора
и экстрактора FID выбирается автоматически: CUDA → MPS → CPU. CPU также
используется для исходных шумов, файлов и float64 Frechet.
