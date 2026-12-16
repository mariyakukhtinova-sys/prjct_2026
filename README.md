# Сегментация планов этажей

## Готовое решение

Основная конфигурация объединяет U‑Net 512 и 768, оценки проёмов от PIDNet‑S и условное добавление полигонов Raster2Seq. На 400 тестовых планах скрипт заказчика дал **S = 66,54** для финального ансамбля и **S = 49,75** для бейзлайна на зачётной стадии `vec`. [Результаты оценки](deliverables/ensemble_768/customer_test_metrics.json)

[Валидация по скрипту заказчика и проверка геометрии](documentation/validation.md) охватывает все 400 планов `val`. Ансамбль получил **S = 67,60**, бейзлайн — **50,56**. В отчёте приведены метрики до и после проверки стыков, привязка проёмов и примеры ошибок.

## Комплект для сдачи

- [Отчёт](documentation/report.md), [схема архитектуры](documentation/floorplan_ensemble_architecture.pdf), [сводка сравнений](documentation/architecture_experiments.md) и [журнал экспериментов](documentation/experiment_log.md).
- [Предсказания ансамбля](deliverables/ensemble_768/test_predictions.zip), [предсказания бейзлайна](deliverables/ensemble_768/baseline_test_predictions.zip) и [зафиксированная конфигурация](deliverables/ensemble_768/solution_config.json).
- Ноутбуки [EDA](notebooks/01_EDA.ipynb) и [бейзлайна](notebooks/02_Baseline.ipynb).

Архив инференса `inference_bundle.zip` передаётся вместе с репозиторием отдельным файлом.

## Запуск

Распакуйте `inference_bundle.zip` и запустите команды из его корня. Те же команды работают из корня собранного проекта. Проверенная среда включает Python 3.9 и CPU.

```bash
python3 -m pip install -r requirements.txt
python3 solve.py plan.png --out output
```

В архив входят код, конфигурация и четыре файла весов. После установки зависимостей для запуска нужен только исходный PNG или JPEG. В каталоге результатов будут цветная маска исходного размера, JSON геометрии, наложение на план и JSON с участками для ручной проверки. Все координаты в пикселях исходного изображения.

На наложении голубым показаны помещения, тёмно-синим — оси стен, бирюзовым — достроенные участки. Ярко-синим отмечены пиксели заделки на маске. Розовый указывает на возможные разрывы, оранжевый — на подозрительные параллельные участки. Фиолетовым обведены помещения с возможным выходом наружу.

Зелёный контур обозначает автоматическую привязку проёма. Жёлтый означает предварительную привязку с опорой с одной стороны (`attachment: provisional`), красный — отсутствие ссылки на стену. Для проверки используйте списки `single_support_openings`, `unlinked_openings` и `rooms_open_to_exterior` в файле `*_review.json`.

## Запуск в Docker

Установите и запустите Docker Desktop. На Windows выберите режим Linux-контейнеров. На macOS поддерживаются Apple Silicon и Intel. Docker выбирает архитектуру автоматически (`linux/arm64` или `linux/amd64`). Образ работает на CPU.

Из корня репозитория выполните в терминале macOS или Windows PowerShell две команды. Для первой сборки нужен интернет. Docker скачивает зависимости и веса Raster2Seq (1,45 ГБ) с проверкой SHA-256. Базовый образ закреплён по дайджесту, версии пакетов указаны в [constraints-docker.txt](constraints-docker.txt).

```bash
docker build -t floorplan .
docker run --rm --network none floorplan selftest
```

`selftest` проверяет запуск моделей на синтетическом плане, чтение результатов и формулу скрипта заказчика. Справку выводит `docker run --rm floorplan`.

Перейдите в папку с данными. Пример для одного плана предполагает, что в ней есть `images/flat.png` и единственная эталонная маска `masks/flat.png`. Для самого `solve` эталон не нужен. В обоих терминалах `${PWD}` обозначает текущую папку. Кавычки нужны для путей с пробелами.

```bash
docker run --rm -v "${PWD}:/data" floorplan solve /data/images/flat.png
docker run --rm -v "${PWD}:/data" floorplan eval --masks /data/output --gt /data/masks --out /data/saved
```

Первая команда сохраняет результат в `output`. Вторая читает `*_mask.png`, `*_geometry.json` и `*_review.json`, восстанавливает стадии `raw`, `clean`, `vec` без запуска моделей и пишет отчёт в `saved/report.json`. В зачёт идёт растеризованная геометрия `vec`. Можно также передать в `--masks` папку готовых масок в формате `eval_s.py`.

Для оценки всего набора с запуском моделей используйте папки `images` и `masks` с совпадающими именами планов.

```bash
docker run --rm -v "${PWD}:/data" floorplan eval --images /data/images --gt /data/masks
```

Отчёт сохраняется в `eval_s_out`. Параметр `--ckpt baseline` выбирает бейзлайн. Для каждого запуска с `--save-preds` задавайте отдельный `--out`. При оценке сохранённых результатов каждый эталон без предсказания учитывается как пустая маска. Для поднабора укажите `--split` и `--part` или поместите в `masks` только нужные эталоны.

## Сборка архива

Исходники Raster2Seq уже включены в репозиторий в `vendor/raster2seq/`. Для сборки скачайте веса CubiCasa5K и запустите команды из корня проекта. Скрипт проверяет контрольные суммы весов и сохраняет EMA-тензоры для инференса. Лицензии и ссылки на исходные модели входят в архив.

```bash
curl -fL https://huggingface.co/haopt/Raster2Seq/resolve/main/cubicasa5k/checkpoint.pth -o /tmp/floorplan_raster2seq_cubicasa5k.pth
python3 build_pipeline.py --raster-checkpoint /tmp/floorplan_raster2seq_cubicasa5k.pth
```

## Воспроизведение оценки

Для повторной оценки разместите эталонные маски в `src/plans_dataset/test/masks/`. Индексные PNG для каждой стадии готовятся из сохранённых архивов предсказаний. Скрипт заказчика хранится в репозитории. [Код оценки](experiments/eval_s.py)

```bash
python3 experiments/prepare_customer_masks.py deliverables/ensemble_768/test_predictions.zip --out archive/customer_recheck/ensemble
python3 experiments/prepare_customer_masks.py deliverables/ensemble_768/baseline_test_predictions.zip --baseline --out archive/customer_recheck/baseline
python3 experiments/eval_s.py --gt src/plans_dataset/test/masks --masks archive/customer_recheck/ensemble --out archive/customer_recheck/results_ensemble
python3 experiments/eval_s.py --gt src/plans_dataset/test/masks --masks archive/customer_recheck/baseline --out archive/customer_recheck/results_baseline
```

| Вариант | Исходная маска `raw` | После заделки `clean` | Геометрия `vec` |
|---|---:|---:|---:|
| Бейзлайн U‑Net 512 | 59,83 | 59,83 | 49,75 |
| Финальный ансамбль | 70,46 | 70,54 | **66,54** |

Скрипт заказчика берёт в зачёт `vec`, маску, растеризованную из итогового JSON. На 398 планах без двух точных совпадений RGB с train результат составляет **66,66** у ансамбля и **49,93** у бейзлайна. Для воспроизведения этого среза добавьте к обеим командам оценки `--split deliverables/ensemble_768/test_without_exact_rgb_matches.json`. [Отчёт и протокол](documentation/report.md) · [Аудит пересечений](deliverables/overlap_audit.json)

Для ранних прогонов с одними агрегатами в журнале приведена локальная оценка (mIoU и F1 проёмов считались по пикселям маски сегментации, границы — с допуском 2 пикселя исходного изображения, полнота комнат — по полигонам).

### Источники и лицензии

U‑Net и PIDNet‑S дообучены на локальной адаптации CubiCasa5K. Исходники PIDNet и Raster2Seq входят в репозиторий с лицензиями MIT. Веса Raster2Seq CubiCasa5K под CC BY-NC 4.0 загружаются из источника авторов при сборке. Подготовленный чекпойнт и архив инференса исключены из Git. [Лицензия CubiCasa5K](https://github.com/CubiCasa/CubiCasa5k/blob/master/LICENSE) · [Лицензия PIDNet](experiments/vendor_pidnet/pidnet_license.txt) · [Лицензия кода Raster2Seq](vendor/raster2seq/LICENSE) · [Лицензия весов Raster2Seq](vendor/raster2seq/LICENSE-CHECKPOINTS) · [Публикация весов](https://huggingface.co/haopt/Raster2Seq)

## Маска для одного изображения

Нужны Python, PyTorch, NumPy, Pillow и OpenCV. Запустите скрипт из корня проекта.

```bash
python3 predict.py plan.png
```

Скрипт загружает обученную U‑Net из `models/unet_baseline/baseline_weighted_ce.pt` и сохраняет `plan_mask.png` рядом с исходным изображением. Поддерживаются PNG и JPEG. Цветная маска имеет исходный размер изображения. Палитра задаёт чёрный фон, голубые помещения, жёлтые стены, фиолетовые двери и зелёные окна.

Параметр `--output` задаёт путь к маске.

```bash
python3 predict.py plan.jpg --output result.png
```

## Маска и геометрия

Чтобы сохранить ещё и геометрию, передайте `--geometry`.

```bash
python3 predict.py plan.png --geometry plan_geometry.json
```

JSON содержит `plan_id`, `width`, `height`, `rooms`, `walls` и `openings`. Координаты заданы в исходных пикселях, начало координат в левом верхнем углу. У помещения есть замкнутый полигон, список отверстий и площадь в пикселях². Стена задана осью и оценкой толщины. Проём содержит тип, полигон, ось и `wall_id`. Значение `null` у `wall_id` означает, что автоматическая привязка требует проверки.

Обучение исходной U‑Net описано в [ноутбуке бейзлайна](notebooks/02_Baseline.ipynb). Сравнение архитектур приведено в [журнале экспериментов](documentation/experiment_log.md).
