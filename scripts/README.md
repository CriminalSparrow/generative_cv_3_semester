# Сервисные скрипты

- `build_report.py`: создаёт шестистраничный PDF из завершённых метрик; нужны Arial или DejaVu Sans. `--results` выбирает каталог запуска, `--output` - PDF. Без аргументов собирается исходный baseline.
- `report_diagrams.py`: векторные схемы U-Net, дистилляции и дискриминатора, встроенные в PDF.
- `verify_submission.py`: проверяет публичные артефакты, страницы, происхождение, размеры выборок и согласованность FID/NFE/тайминга; работает без `.git` и приватных файлов. Локальный `--include-private` дополнительно проверяет конспект и Git ignore.
- `check_mps_training.py`: проверка PD/GAN backward без optimizer updates; устройство выбирается автоматически или через `--device`. Название сохранено для совместимости. Проверяет конечные ненулевые нормы PD/GAN/D, замороженные buffers и отсутствие градиента учителя. Новые результаты сохраняются в `results/readiness-<timestamp>.json` или в новый файл `--output`; фактическое устройство указано внутри. Исходная проверка на MPS остаётся в `results/mps-readiness.json`.

Запускать из корня проекта через `.venv/bin/python scripts/<name>.py`. Для визуальной проверки PDF используйте `pdftoppm -r 110 -png reports/stage1_report.pdf tmp/pdfs/page`.
