# C1 TinyStories: GPU reproduction

Рабочий запуск рассчитан на Google Colab с T4 и использует CUDA для модели, forward/backward, валидации и генерации. CPU используется для скачивания и токенизации данных, дискового I/O и orchestration; поэтому требование «100% вычислений на GPU» относится к тензорным вычислениям, а не к обслуживающей части pipeline.

## Быстрый smoke-test

```powershell
$env:PYTHONPATH = (Get-Location).Path
python -m pytest checks -q
$smokeOut = Join-Path $env:TEMP ("c1-smoke-" + [guid]::NewGuid())
python -m scripts.c1_experiment --allow-cpu --steps 1 --eval-every 1 --eval-batches 1 --batch-size 1 --seq-len 8 --train-stories 1 --val-stories 1 --test-stories 1 --generation-prompts 1 --generation-tokens 2 --data data/smoke --output $smokeOut
```

В `data/smoke` лежат одинаковые искусственные последовательности токенов для проверки запуска; они предназначены только для smoke-test и не используются в оценке качества. Полный запуск требует CUDA и не использует `--allow-cpu`.

## Основная серия на T4

В Colab клонируйте этот репозиторий в папку `/content/c1` (или загрузите его архивом и распакуйте туда же), затем выполните установку из `requirements-colab.txt`:

```bash
git clone https://github.com/George0Grape/Paraskevov_Oberemok_deep_learning_project /content/c1
cd /content/c1
python -m pip install -r requirements-colab.txt
```

Ноутбук `notebooks/c1_gpu_reproduction.ipynb` содержит этот же порядок действий:

```bash
cd /content/c1
python -m scripts.c1_experiment --width 64 --layers 1 --seed 1 --steps 2000 --eval-every 200 --eval-batches 30 --batch-size 8 --seq-len 128 --train-stories 50000 --val-stories 2000 --test-stories 2000 --generation-prompts 50 --generation-tokens 64 --data /content/c1/main_data --output /content/c1/main_results
```

Для фактически выполненной сетки используйте `notebooks/c1_gpu_reproduction.ipynb` или batch-скрипт из ноутбука: widths `{64,256}`, layers `{1,4,8}`, seeds `{1,2,3}`. Каждый локальный run сохраняет `config.json`, `dataset_manifest.json`, `metrics.jsonl`, `generations.json` и `summary.json`; соответствующий `checkpoint.pt` входит во внешний архив, описанный в `../colab_results/checkpoint_manifest.json`. Измеренное суммарное время 18 запусков — 1139 с (примерно 19 мин), без первоначальной загрузки и токенизации; добавьте время на подготовку и выгрузку. Пилоты не смешиваются с основной таблицей.

## Анализ и артефакты

```bash
python -m scripts.c1_analyze --runs /content/c1/main_results --out /content/c1/analysis
```

Скрипт проверяет наличие ровно 18 комбинаций, строит `runs.csv`, `aggregate.csv` и графики loss/perplexity. Человеческая оценка в итоговую серию не включалась. Количественные выводы отчёта используют автоматические метрики TinyStories и агрегат WikiText-2.

## Команды для таблиц и материалов

Из корня `project_source/` таблица основной серии воспроизводится командой анализа выше. Из корня комплекта отчёт и слайды собираются так:

```bash
python build_report.py
python build_slides.py
```

Первая команда использует `colab_results/analysis/aggregate.csv`, а вторая — те же таблицы и графики.

## WikiText-2 GPU-контроль

Ноутбук `notebooks/wikitext2_gpu_control.ipynb` и скрипт `scripts/wikitext2_experiment.py` подготовлены для контрольного запуска на официальном `Salesforce/wikitext`, конфигурация `wikitext-2-raw-v1`.

Трёхseed-прогон WikiText-2 на Tesla T4 подтверждён набором `colab_results/wikitext2_verified` с log, runs.csv и aggregate.csv.

Три запуска на официальном WikiText-2 уже выполнены. Для полного восстановления исходного набора доказательств остаётся перенести из Colab generation JSON и checkpoint контрольного запуска.

```bash
cd /content/c1
python -m scripts.wikitext2_experiment --width 256 --layers 4 --seed 1 --steps 2000 --eval-every 200 --eval-batches 30 --batch-size 8 --seq-len 128 --generation-prompts 50 --generation-tokens 64 --data /content/c1/wikitext2_data --output /content/c1/wikitext2_results
python -m scripts.wikitext2_analyze --runs /content/c1/wikitext2_results --out /content/c1/wikitext2_analysis
```

GPU выполняет forward/backward, validation и генерацию. Загрузка датасета, токенизация, запись файлов и управление экспериментом остаются на CPU.

## Состав контрольных материалов

WikiText-2 контроль представлен агрегированными метриками из Colab-прогона: `wikitext2_batch.log`, `runs.csv` и `aggregate.csv`. Основная серия TinyStories содержит `generations.json` для 18 запусков.

## Воспроизводимость

Доказательством метрик служит colab_results/wikitext2_verified.

