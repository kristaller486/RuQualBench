# RuQualBench2 🐸🐸

## Описание

Бенчмарк для оценки качества русского языка у LLM. Через LLM-судью считаем количество типичных для LLM ошибок в ответах на набор случайных вопросов.

В качестве судьи используется [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) в режиме `high_compute` с максимальным ризонингом (`reasoning_effort = "max"`), рекомендуется делать 2 прогона плюс третий адаптивный прогон бенчмарка с настройками по-умолчанию из-за разброса между генерациями.

## Как использовать

### Настройка

Скопируйте `.env.example` → `.env`, `providers.default.toml` → `providers.toml`, `judges.default.toml` → `judges.toml` и пропишите нужные API-ключи.

Для сопоставимости с лидербордом судья должен работать с максимальным ризонингом (`extra_body = { reasoning_effort = "max" }` в `judges.toml`) и `judge_mode = "high_compute"`.

### Запуск бенчмарка

```bash
uv run python main.py --help
```

```text
usage: main.py [-h] [--model MODEL] [--test-provider TEST_PROVIDER]
               [--providers-file PROVIDERS_FILE] [--test-temp TEST_TEMP]
               [--extra-body EXTRA_BODY] [--dataset-path DATASET_PATH]
               [-v VERBOSE_NAME] [--variant VARIANT] [--primary-variant]
               [-n NUM_RUNS] [--continue CONTINUE_TIMESTAMP] [--no-regenerate]
               [--adaptive-run FROM-TO] [--adaptive-rel-se ADAPTIVE_REL_SE]
               [--adaptive-abs-se ADAPTIVE_ABS_SE] [--judge JUDGE_PROFILE]
               [--judges-file JUDGES_FILE] [--judge-model JUDGE_MODEL]
               [--judge-mode {single,high_compute,legacy}]
               [--judge-temp JUDGE_TEMP] [--verifier-temp VERIFIER_TEMP]
               [--judge-workers JUDGE_WORKERS] [--debug-logs {0,1,2}]
               [--save-reasoning-dir SAVE_REASONING_DIR]
               [reevaluate_files ...]

RuQualBench v2 — бенчмарк качества русского языка. Подкоманды: `generate`
(только генерация в logs_v2/generations/), `eval` (только оценка в
logs_v2/evaluations/), `v1` (legacy).

positional arguments:
  reevaluate_files      Шорткат для `eval`: JSON-файлы генераций/оценок или
                        glob-шаблоны

options:
  -h, --help            show this help message and exit
  --model MODEL         Имя тестируемой модели (используется вместе с --test-
                        provider)
  --test-provider TEST_PROVIDER
                        Провайдер тестируемой модели из
                        providers.toml/providers.default.toml
  --providers-file PROVIDERS_FILE
                        Явный путь к TOML-файлу провайдеров вместо
                        автоматического выбора
  --test-temp TEST_TEMP
                        Температура генерации тестируемой модели (если не
                        задана и TEST_MODEL_TEMPERATURE пуст — не передаётся в
                        API, используется дефолт разработчика/провайдера)
  --extra-body EXTRA_BODY
                        JSON объект для extra_body тестируемой модели
                        (например: '{"top_p": 0.95}')
  --dataset-path DATASET_PATH
                        Путь к JSON файлу датасета (по умолчанию:
                        datasets/v2_lite.json)
  -v, --verbose-name VERBOSE_NAME
                        Красивое имя модели для отображения в лидерборде
                        (опционально)
  --variant VARIANT     Метка варианта замера той же модели, например: bf16,
                        fp8, 'unsloth Q4', temp=1.0
  --primary-variant     Пометить этот вариант как базовый для отображения в
                        основной строке лидерборда
  -n, --num-runs NUM_RUNS
                        Фиксированное количество прогонов (без адаптивного
                        режима; по умолчанию для нового запуска используется
                        --adaptive-run 2-3, для --continue и переоценки
                        файлов: 1)
  --continue CONTINUE_TIMESTAMP
                        Продолжить существующую серию прогонов по timestamp
                        (из logs_v2/evaluations/)
  --no-regenerate       Сгенерировать ответы один раз (1 файл в generations/),
                        оценить судьей N раз (N файлов в evaluations/)
  --adaptive-run FROM-TO
                        Адаптивное число прогонов FROM-TO (например: 2-3 или
                        2-10; по умолчанию: 2-3; отключить: off). После FROM
                        прогонов добавляет новые до TO, пока разброс Взвеш./1K
                        превышает порог
  --adaptive-rel-se ADAPTIVE_REL_SE
                        Порог относительной SE (SE/mean) по Взвеш./1K для
                        адаптивных прогонов (по умолчанию: 0.05)
  --adaptive-abs-se ADAPTIVE_ABS_SE
                        Минимальный абсолютный порог SE по Взвеш./1K для
                        адаптивных прогонов (по умолчанию: 0.15)
  --judge JUDGE_PROFILE
                        Профиль судьи из judges.toml/judges.default.toml
                        (например: local_deepseek, hydrogen,
                        openrouter_deepseek)
  --judges-file JUDGES_FILE
                        Явный путь к TOML-файлу профилей судей вместо
                        автоматического выбора
  --judge-model JUDGE_MODEL
                        Переопределить модель-оценщик (при передаче без
                        --judge использует настройки из .env)
  --judge-mode {single,high_compute,legacy}
                        Режим оценки судьи v2: single, high_compute (3+1 с
                        верификатором), legacy
  --judge-temp JUDGE_TEMP
                        Переопределить температуру судьи (по умолчанию: из
                        профиля судьи или дефолт модели/API)
  --verifier-temp VERIFIER_TEMP
                        Переопределить температуру верификатора в режиме
                        high_compute (по умолчанию: как --judge-temp)
  --judge-workers JUDGE_WORKERS
                        Переопределить число параллельных воркеров судьи
  --debug-logs {0,1,2}  Уровень отладки: 0 - стандартный, 1 - сырой ответ
                        судьи, 2 - сырой ответ и промпт
  --save-reasoning-dir SAVE_REASONING_DIR
                        Внешняя директория для сохранения <think>-трейсов
                        судьи (например: exp/reasoning)
```

Раздельный запуск генерации и оценки:

```bash
# Только генерация ответов в logs_v2/generations/
uv run python main.py generate --model qwen/qwen3.8-27b --test-provider openrouter -n 2

# Только оценка готовых генераций в logs_v2/evaluations/
uv run python main.py eval "logs_v2/generations/qwen3.8-27b*.json" --judge deepseek_api
```

### Веб-интерфейс и лидерборд

Локальный запуск лидерборда и просмотрщика ошибок:

```bash
docker compose -f web/docker-compose.yml up --build
```

Сборка и публикация статического лидерборда на Hugging Face (Space + Dataset с трейсами, метаданные моделей задаются в `models_meta.json`):

```bash
# Локальная проверка экспорта и сборки без заливки
uv run python scripts/publish_hf.py --dry-run

# Полная публикация (Space + Dataset с трейсами и архивом logs_v2)
uv run python scripts/publish_hf.py --with-raw-logs
```

### Режим сервера / API для бенчмарка

```bash
uv run python -m server
```

## Citing RuQualBench

```bibtex
@misc{kristaller,
   author = {kristaller},
   title = {RuQualBench: A benchmark for evaluating the quality of the Russian language in LLM responses},
   url = {https://github.com/kristaller486/ruqualbench}
}
```