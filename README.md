# Сегментация планов этажей

## Готовое решение

Основная конфигурация объединяет U‑Net 512 и 768, оценки проёмов от PIDNet‑S и условное добавление полигонов Raster2Seq. На 400 тестовых планах скрипт заказчика дал **S = 66,48** для финального ансамбля и **S = 49,75** для бейзлайна на зачётной стадии `vec`. [Результаты оценки](deliverables/ensemble_768/customer_test_metrics.json)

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

На наложении голубым показаны помещения, тёмно-синим — оси стен, зелёным — проёмы с привязкой, красным — проёмы без привязки. Розовый отмечает возможные разрывы, оранжевый — подозрительные параллельные участки. Ярко-синий показывает достроенные пиксели стены, если выбранный режим использует заделку. Метки разрывов и двойных стен помогают выбрать места для проверки человеком.

## Запуск в Docker

Нужен только Docker. Образ работает на CPU и сам скачивает при сборке веса Raster2Seq (1,45 ГБ, проверяются по SHA-256). Базовый образ закреплён по дайджесту, версии всех пакетов перечислены в `constraints-docker.txt`.

```bash
docker build -t floorplan .
```

Один план. Результаты появятся в `<папка>/output`.

```bash
docker run --rm -v <папка>:/data floorplan solve /data/plan.png
```

Оценка скриптом заказчика на наборе планов. Пайплайн вызывается через функцию `predict` из `eval_predict.py`, отчёт сохраняется в `<папка>/eval_s_out`. Параметр `--ckpt baseline` оценивает бейзлайн тем же способом, `--split` и `--part` передаются в `eval_s.py` без изменений.

```bash
docker run --rm -v <папка с images и masks>:/data floorplan eval --images /data/images --gt /data/masks
```

Команда `docker run --rm floorplan` выводит справку, `docker run --rm floorplan selftest` проверяет формулу скрипта заказчика.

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
| Финальный ансамбль | 70,46 | 70,54 | **66,48** |

Скрипт заказчика берёт в зачёт `vec`, маску, растеризованную из итогового JSON. На 398 планах без двух точных совпадений RGB с train результат составляет **66,60** у ансамбля и **49,93** у бейзлайна. Для воспроизведения этого среза добавьте к обеим командам оценки `--split deliverables/ensemble_768/test_without_exact_rgb_matches.json`. [Отчёт и протокол](documentation/report.md) · [Аудит пересечений](deliverables/overlap_audit.json)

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
