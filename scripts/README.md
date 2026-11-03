# Сервисные скрипты

- `build_report.py`: создаёт шестистраничный PDF из завершённых фактических метрик; нужны Arial или DejaVu Sans.
- `verify_submission.py`: проверяет артефакты, число страниц, согласованность NFE/FID, документацию каталогов и Git-ignore личных файлов.
- `check_mps_training.py`: реальный PD/GAN backward на MPS без optimizer updates; сохраняет `results/mps-readiness.json`.

Запускать из корня проекта через `.venv/bin/python scripts/<name>.py`. Для визуальной проверки PDF используйте `pdftoppm -r 110 -png reports/stage1_report.pdf tmp/pdfs/page`.
