# Восстановление геометрии помещений по плану этажа

Дополнительный демонстрационный модуль поиска известных планировок (DINOv2 + Qdrant): [описание и запуск](documentation/layout_retrieval.md). Исходный решатель сохранён.

Веб-интерфейс: [инструкция запуска](documentation/layout_web_ui.md).

По одному **PNG или JPEG** сервис восстанавливает контуры помещений, оси и толщину стен, двери и окна. Он сохраняет цветную маску и геометрию в JSON, а на плане выделяет стыки и проёмы для ручной проверки. Эталонная маска нужна только для оценки качества.

[Быстрый запуск](#быстрый-запуск) · [Формат результата](#формат-результата) · [Оценка качества](#оценка-качества) · [Материалы проекта](#материалы-проекта)

![Слева направо — исходный план, маска сегментации и восстановленная геометрия поверх плана](deliverables/ensemble_768/examples/success.png)

*Слева — исходный план, в центре — маска, справа — геометрия. Зелёным обведены проёмы с автоматической привязкой к стенам.*

## Результаты

[Скрипт заказчика](experiments/eval_s.py) оценивает итоговую геометрию, преобразованную из JSON обратно в маску (стадия `vec`). Итоговый балл **S от 0 до 100** учитывает качество сегментации, распознавание дверей и окон, точность границ и полноту восстановления помещений. Чем выше S, тем лучше.

| Выборка | Планов, шт. | Бейзлайн U-Net 512, S из 100 | Ансамбль, S из 100 |
|---|---:|---:|---:|
| [Валидационная](documentation/validation.md) | 400 | 50,56 | **67,60** |
| [Тестовая](deliverables/ensemble_768/customer_test_metrics.json) | 400 | 49,75 | **66,54** |

[Разбор метрик по стадиям](documentation/report.md#оценка-скриптом-заказчика) · [Проверка связности стен и привязки проёмов](documentation/validation.md#связность-стен-и-привязка-проёмов)

## Быстрый запуск

- [Docker](#docker) — рекомендуемый способ после клонирования репозитория. Веса готовятся автоматически.
- [Python из готового архива](#python-из-готового-архива) — если у вас есть `inference_bundle.zip`.
- [Python из исходников](#сборка-из-исходников) — если нужно самостоятельно собрать веса и архив.

### Docker

Запустите Docker Desktop. На Windows выберите режим Linux-контейнеров. Образ работает на CPU. Docker автоматически выбирает `linux/arm64` для Apple Silicon или `linux/amd64` для Intel и AMD.

В терминале macOS или PowerShell выполните две команды из корня репозитория.

```bash
docker build -t floorplan .
docker run --rm --network none floorplan selftest
```

Интернет нужен при первой сборке для загрузки зависимостей и весов Raster2Seq (1,45 ГБ, проверка SHA-256). Команда `selftest` проверяет модели и оценщик без сети. Её баллы относятся к синтетическим примерам.

Перейдите в папку с планом и замените `flat.png` именем своего файла. Сохраните кавычки, если в пути есть пробелы.

```bash
docker run --rm -v "${PWD}:/data" floorplan solve "/data/flat.png"
```

Откройте **`output/flat_overlay.png`** в папке с планом, чтобы проверить результат. Справку по командам выводит `docker run --rm floorplan`.

### Python из готового архива

`inference_bundle.zip` передаётся отдельно от Git. Внутри есть код, конфигурация и четыре файла весов. Распакуйте архив, поместите план рядом с `solve.py` и выполните команды из этой папки в окружении Python 3.9.

```bash
python3 -m pip install -r requirements.txt
python3 solve.py flat.png --out output
```

## Формат результата

| Файл в `output/` | Содержимое |
|---|---|
| `flat_mask.png` | Маска исходного размера до исправления геометрии. Фон чёрный, помещения голубые, стены жёлтые, двери фиолетовые, окна зелёные |
| `flat_geometry.json` | Итоговые контуры помещений, стены и проёмы после проверки стыков |
| `flat_overlay.png` | Геометрия и проблемные участки поверх исходного плана |
| `flat_review.json` | Списки участков для проверки, исправленные стыки и признак вызова Raster2Seq |

В `flat_geometry.json` указаны `plan_id`, `width` и `height`. Координаты `[x, y]` заданы в пикселях исходного изображения от левого верхнего угла.

- `rooms` — замкнутые полигоны помещений, отверстия `holes` и площадь `area_px2` в пикселях².
- `walls` — оси стен `centerline` и толщина `width_px` в пикселях.
- `openings` — тип проёма, полигон, ось, ссылка на стену `wall_id` и статус привязки `attachment`.

### Как читать наложение

| Цвет | Что проверить в `*_review.json` |
|---|---|
| Розовый | Возможные разрывы стен, `gap_candidates` |
| Оранжевый | Возможные двойные стены, `double_wall_candidates` |
| Фиолетовый | Помещения с возможным выходом наружу, `rooms_open_to_exterior` |
| Жёлтый контур проёма | Опора с одной стороны (`attachment: provisional`), `single_support_openings` |
| Красный контур проёма | Проём без ссылки на стену (`wall_id: null`), `unlinked_openings` |

Голубая заливка обозначает помещения, тёмно-синие линии — оси стен, бирюзовые — достроенные участки. Ярко-синим показана заделка разрывов на маске. [Пример диагностики](deliverables/ensemble_768/examples/wall_review.png)

## Как работает решение

1. Две U-Net с разрешениями 512 и 768 объединяют предсказания для исходного и зеркального плана. PIDNet-S уточняет двери и окна.
2. Алгоритм закрывает короткие разрывы, выделяет полигоны помещений, строит оси стен и оценивает их толщину.
3. Если крупная область помещения осталась без полигона, Raster2Seq предлагает дополнительные контуры.
4. Алгоритм проверяет стыки, уточняет привязки проёмов и отмечает места для ручной проверки. Поэтому итоговая геометрия может отличаться от исходной маски.

[Схема архитектуры (PDF)](documentation/floorplan_ensemble_architecture.pdf) · [Конфигурация ансамбля](deliverables/ensemble_768/solution_config.json)

## Ограничения и диагностика ошибок

**[Анализ ошибок финального ансамбля](documentation/error_analysis.md)** сопоставляет исходные планы, эталоны, маски и геометрию. В примерах показано, где исправить стык, проверить проём или удалить лишний полигон.

Замкнутый полигон комнаты не гарантирует, что стены вокруг неё соединены. Проверка ищет выход к краю изображения при условно закрытых дверях и окнах. Такой выход допустим, например, на открытой террасе.

| Диагностика ансамбля на 400 тестовых планах | До проверки стыков, шт. | После проверки стыков, шт. |
|---|---:|---:|
| Кандидаты в разрывы стен | 248 | 141 |
| Кандидаты в двойные стены | 1 | 1 |
| Проёмы со ссылкой на стену без пересечения с ней | 35 | 0 |

Из 7 289 найденных проёмов на тестовой выборке 220 получили предварительную привязку, 376 остались без ссылки на стену. Даже при пересечении с проёмом стена может быть выбрана неверно. [Пример ошибки](deliverables/ensemble_768/examples/failure.png) · [Разбор исправлений](documentation/validation.md#примеры-на-val)

### Время обработки

Замер на Mac с Apple Silicon (CPU, `linux/arm64`, без сети) включает старт контейнера, загрузку моделей и запись файлов. Каждый запуск `solve` использует уже собранный образ.

| Тестовый план | Вызов Raster2Seq | Медиана времени за 3 запуска, с/план |
|---|---|---:|
| `colorful_11527` | Нет | 2,83 |
| `colorful_11260` | Да | 24,39 |

Это ориентиры для двух конкретных изображений. Поле `raster2seq_called` в `*_review.json` показывает, запускалась ли дополнительная модель. [Замеры на тестовой выборке и их условия](documentation/report.md#ошибки-и-время-выполнения)

## Оценка качества

### В Docker

Перейдите в папку с подкаталогами `images` и `masks`, где лежат планы и эталонные маски с совпадающими именами. Для сравнения на одном наборе выполните обе команды.

```bash
docker run --rm -v "${PWD}:/data" floorplan eval --images /data/images --gt /data/masks --out /data/ensemble
docker run --rm -v "${PWD}:/data" floorplan eval --images /data/images --gt /data/masks --ckpt baseline --out /data/baseline
```

Если результаты `solve` уже лежат в `output`, их можно оценить без запуска моделей. Для одного плана `flat.png` оставьте в `masks` только соответствующий эталон `flat.png`. Каждый лишний эталон без предсказания будет сравниваться с пустой маской.

```bash
docker run --rm -v "${PWD}:/data" floorplan eval --masks /data/output --gt /data/masks --out /data/saved
```

В файле `report.json` из каталога `--out` проверьте, что `stage = vec`, `n_plans` совпадает с размером выборки, `missing = 0`, а список `failures` пуст. Метрики отдельных планов записаны в `per_plan.csv`.

Для поднабора укажите `--split` и `--part`. Чтобы сохранить индексные маски, добавьте `--save-preds` к запуску с `--images` и используйте новый каталог `--out`. Папку этих масок можно передать в `--masks` вместо папки результатов `solve`.

### Воспроизведение оценки

<details>
<summary>Пересчитать результаты на test по архивам предсказаний без запуска моделей</summary>

Поместите 400 эталонных масок в `src/plans_dataset/test/masks/`. Из корня репозитория на macOS или Linux выполните команды ниже. Скрипту подготовки нужны новые каталоги, поэтому `mktemp` выделяет отдельную папку для каждого запуска.

```bash
python3 -m pip install -r requirements.txt
mkdir -p archive
run=$(mktemp -d archive/recheck_XXXXXX)
python3 experiments/prepare_customer_masks.py deliverables/ensemble_768/test_predictions.zip --out "$run/ensemble"
python3 experiments/prepare_customer_masks.py deliverables/ensemble_768/baseline_test_predictions.zip --baseline --out "$run/baseline"
python3 experiments/eval_s.py --gt src/plans_dataset/test/masks --masks "$run/ensemble" --out "$run/results_ensemble"
python3 experiments/eval_s.py --gt src/plans_dataset/test/masks --masks "$run/baseline" --out "$run/results_baseline"
```

В отчёте `raw` — исходная маска, `clean` — маска после заделки разрывов, `vec` — растеризованная геометрия из JSON.

[Аудит пересечений](deliverables/overlap_audit.json) выявил два точных совпадения RGB с обучающей выборкой. На оставшихся 398 планах теста итоговый балл S на стадии `vec` составил 66,66 из 100 у ансамбля и 49,93 из 100 у бейзлайна. Для пересчёта добавьте к обеим командам `eval_s.py` параметр `--split deliverables/ensemble_768/test_without_exact_rgb_matches.json` и укажите отдельные пути `--out`.

</details>

## Дополнительные инструкции

### Сборка из исходников

**Для локального запуска из Git подготовьте веса Raster2Seq до первого вызова `solve.py`.** Они исключены из Git, и без них обработка прервётся на первом плане, которому потребуется эта модель. В Docker и готовом архиве веса уже есть.

На macOS или Linux выполните команды из корня репозитория в окружении Python 3.9.

```bash
python3 -m pip install -r requirements.txt
mkdir -p archive
curl -fL --retry 5 -C - https://huggingface.co/haopt/Raster2Seq/resolve/main/cubicasa5k/checkpoint.pth -o archive/raster2seq.pth
python3 build_pipeline.py --raster-checkpoint archive/raster2seq.pth
```

Скрипт проверяет контрольные суммы, сохраняет веса в `models/raster2seq/cubicasa5k_ema.pt` и создаёт `deliverables/ensemble_768/inference_bundle.zip`. После сборки можно выполнить `python3 solve.py flat.png --out output` из корня проекта. Архив исключён из Git и при `git pull` не обновляется.

### Запуск бейзлайна U-Net 512

Для отдельного запуска бейзлайна из корня репозитория с установленными зависимостями используйте `predict.py`. Для финального ансамбля используйте `solve.py`.

```bash
python3 predict.py flat.png --output flat_mask.png --geometry flat_geometry.json
```

## Материалы проекта

- [Отчёт](documentation/report.md) · [Направления развития](documentation/report.md#направления-развития) · [Анализ ошибок](documentation/error_analysis.md)
- [Валидация и диагностика геометрии](documentation/validation.md) · [Метрики валидации в JSON](deliverables/ensemble_768/customer_validation_metrics.json)
- [Предсказания ансамбля](deliverables/ensemble_768/test_predictions.zip) · [Предсказания бейзлайна](deliverables/ensemble_768/baseline_test_predictions.zip)
- [Сравнение архитектур](documentation/architecture_experiments.md) · [Журнал экспериментов](documentation/experiment_log.md)
- [Анализ данных](notebooks/01_EDA.ipynb) · [Обучение бейзлайна](notebooks/02_Baseline.ipynb)

## Источники и лицензии

U-Net и PIDNet-S обучены на локальной адаптации [CubiCasa5K](https://github.com/CubiCasa/CubiCasa5k/blob/master/LICENSE). Исходный код [PIDNet](experiments/vendor_pidnet/pidnet_license.txt) и [Raster2Seq](vendor/raster2seq/LICENSE) распространяется по лицензии MIT. [Веса Raster2Seq](https://huggingface.co/haopt/Raster2Seq) опубликованы на условиях [CC BY-NC 4.0](vendor/raster2seq/LICENSE-CHECKPOINTS). Версии пакетов Docker закреплены в [constraints-docker.txt](constraints-docker.txt).
