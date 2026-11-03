# Проверки

`test_diffusion.py`: согласие с независимым DDIMScheduler, точность PD-цели на промежуточном и clean endpoint, NFE, копирование весов, градиенты, D, fixed noise и JSON metadata. `test_metrics.py`: аналитические свойства Frechet distance.

`.venv/bin/pytest -q` работает без загрузки моделей/датасета и без GPU. Фактический teacher run дополнительно проверяет реальные веса и архитектуру.
