# Дистилляция диффузионных моделей: этап 1

Учебный проект: **Progressive Distillation**, CIFAR-10 32×32,
замороженный `google/ddpm-cifar10-32`.
Репозиторий: [generative_cv_3_semester](https://github.com/CriminalSparrow/generative_cv_3_semester).
Обучение учеников относится к этапу 2 и здесь
не выдаётся за выполненный эксперимент.

Фактический baseline на Apple M3 Pro: **FID 32.175** (2048 generated /
10 000 test), **32 NFE**, **246.10 с** на всю выборку. Медиана отдельного
тайминга: **133.77 мс/изображение при batch=32** (3 повтора). Это throughput,
не измеренная batch=1 latency; FID учебной выборки не сравнивается с FID-50k.

## Материалы сдачи

- [Промежуточный отчёт, 6 страниц](reports/stage1_report.pdf).
- [Численные результаты](results/baseline/metrics.json),
  [окружение](results/baseline/environment.json),
  [сетка из первых 64 изображений](results/baseline/samples.png).
- [Теория и формулы](docs/method.md),
  [план и протокол экспериментов](docs/experiments.md),
  [источники и лицензии](docs/data_and_licenses.md).
- Личный конспект: `private/defense/guide.md`. Весь каталог `private/`
  исключён из Git и доступен только локально.

## Запуск с нуля

Требуется Python 3.11+. Все команды выполняются из корня репозитория.
Устройство выбирается автоматически: **CUDA GPU → MPS → CPU**.
Этот порядок используется и для генерации, и для извлечения признаков FID.
Модель и данные скачиваются из публичных источников, HF-токен не нужен.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -m diffdistill.cli prepare
.venv/bin/python -m diffdistill.cli baseline --output results/reproduction
.venv/bin/python -m diffdistill.cli fid --output results/reproduction
.venv/bin/python scripts/build_report.py \
  --results results/reproduction --output reports/reproduced_report.pdf
```

Каждый запуск требует новый output-каталог, включая повтор после сбоя.
Это сохраняет исходный `results/baseline/` и исключает смешивание старых
метрик с частично перезаписанными изображениями. Для следующего повтора
выберите другое имя вместо `results/reproduction`.

Для ручного выбора используйте `--device cuda:0`, `--device mps` или
`--device cpu`. Параметр `--metric-device` отдельно задаёт устройство FID.
В результатах записывается фактически использованное устройство.

Для первого smoke-прогона (не использовать его FID как итоговую оценку):

```bash
.venv/bin/python -m diffdistill.cli baseline \
  --num-samples 32 --batch-size 16 --output results/smoke
```

FID использует совместимые с TensorFlow веса Inception из `torch-fidelity`,
2048 признаков, RGB uint8 и штатный resize библиотеки. Это **не** FID по
обычному классификатору torchvision. Число синтетических изображений и
размер референса явно записываются в JSON. На этапе 1 один seed генерации;
три повтора измерения времени не являются тремя независимыми FID-прогонами.

## Проверки

```bash
.venv/bin/ruff check src scripts tests
.venv/bin/ruff format --check src scripts tests
.venv/bin/pytest -q
.venv/bin/python scripts/verify_submission.py
# Дополнительно, только в локальной рабочей копии с личным конспектом:
.venv/bin/python scripts/verify_submission.py --include-private
```

Тесты проверяют согласие DDIM с Diffusers, точность двухшаговой цели,
точное NFE, независимость учителя/ученика, градиенты, воспроизводимость
шума и FID на распределениях с аналитически известным расстоянием.
Регрессионные тесты защищают предыдущие результаты от перезаписи,
проверяют полную выборку, ревизию и хеш весов, происхождение FID-кеша
и возможность проверить публичную сдачу без ignored-файлов.

Дополнительно выполнен `scripts/check_mps_training.py`: реальный backward
через PD, полный 4-шаговый генератор и CNN-дискриминатор на MPS. Нормы
PD/GAN-градиентов проверены раздельно: конечны и ненулевые; у учителя
градиентов нет, buffers D на G-update неизменны, **optimizer updates = 0**.
Результат:
`results/mps-readiness.json`; это техническая проверка, не обучение ученика.

## Структура

| Каталог | Содержимое |
|---|---|
| `src/diffdistill/` | Данные, модели, DDIM, distillation target, baseline, FID |
| `configs/` | Фактическая конфигурация baseline и план этапа 2 |
| `docs/` | Формулы, методика, ограничения и критерии успеха |
| `scripts/` | Воспроизводимая сборка отчёта и проверка сдачи |
| `tests/` | Численные и контрактные проверки |
| `results/` | Метрики, конфигурация, визуальные результаты, manifests |
| `reports/` | PDF для сдачи |
| `data/`, `models/` | Крупные локальные активы, исключены из Git |
| `private/` | Только личная подготовка к защите, исключена из Git |

В скачанных весах разрешён только safetensors. Учитель не обучается;
его точная ревизия и SHA-256 сохранены. Реальные изображения CIFAR-10
и веса не включаются в Git. Размер выборки, сетка времени и вариант
сэмплера являются частью определения нашего baseline.
