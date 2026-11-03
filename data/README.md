# Локальные данные

Всё, кроме этого README, исключено из Git. `prepare` создаёт mirror/, CIFAR train/test NPZ, split-indices.npz и PNG-референсы cifar10-test/ и cifar10-val/. Данные не аугментируются перед FID. Нормализация для будущего обучения: uint8 / 127.5 - 1.

Источник, лицензии и версии: `../docs/data_and_licenses.md`. Manifests и хеши находятся в отслеживаемом `../results/`. Скачанные каталоги зеркала не являются исходным кодом проекта.
