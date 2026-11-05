# Сервисные скрипты

- `build_report.py`: создаёт шестистраничный PDF из завершённых метрик; нужны Arial или DejaVu Sans. `--results` выбирает каталог запуска, `--output` - PDF. Без аргументов собирается исходный baseline.
- `verify_submission.py`: проверяет публичные артефакты, страницы, происхождение, размеры выборок и согласованность FID/NFE/тайминга; работает без `.git` и приватных файлов. Локальный `--include-private` дополнительно проверяет конспект и Git ignore.
- `check_mps_training.py`: реальный PD/GAN backward на MPS без optimizer updates; отдельно проверяет конечные ненулевые нормы PD/GAN/D, замороженные spectral-norm buffers и отсутствие градиента учителя. Результат - `results/mps-readiness.json`.

Запускать из корня проекта через `.venv/bin/python scripts/<name>.py`. Для визуальной проверки PDF используйте `pdftoppm -r 110 -png reports/stage1_report.pdf tmp/pdfs/page`.
