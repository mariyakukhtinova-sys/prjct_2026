#!/usr/bin/env python
"""
Проверка одного пайплайна метрикой S. нужны numpy и opencv.
Свой код разработчик не вписывает сюда, а отдаёт функцией predict.
Формулу ниже менять нельзя — у всех должен получиться один и тот же S.

    S = 50 * mIoU4
      + 20 * mean(F1 двери, F1 окна)
      + 20 * mean(BF1 стены, BF1 помещения)
      + 10 * R помещений

Маски приводятся к длинной стороне 1024 (ближайший сосед). Пиксели эталона
255 не входят в подсчёт. mIoU4 — по суммарной матрице ошибок всего набора,
классы room / wall / door / window. F1 проёмов — объекты: 8-связность,
компоненты меньше 20 px отбрасываются, жадное сопоставление 1:1 при IoU >= 0.3.
BF1 — граница стен и помещений, допуск 3 px, точность и полнота копятся по
всему набору. R помещений — доля эталонных комнат (4-связность, площадь
от 200 px, IoU >= 0.5), найденных один к одному.

S — одно число по всему набору, не среднее S по планам. Совпавшая маска даёт 100.

Что должен сделать разработчик. В своём файле (модель, постобработка и
векторизация остаются у него) одна функция:

    def predict(image_path, ckpt=None):
        # индексная маска uint8, лучше того же размера, что картинка
        # 0 фон, 1 помещение, 2 стена, 3 дверь, 4 окно
        return mask

Если пайплайн отдаёт несколько стадий, в зачёт идёт vec — растеризованная
геометрия на выходе:

        return {"raw": raw, "clean": clean, "vec": vec}

Запуск на одном и том же наборе картинок и эталонных масок:

    python eval_s.py --images my_plans_new/images --gt my_plans_new/masks ^
        --split my_plans_new/split.json --part test ^
        --predict path\\to\\pipeline.py --ckpt path\\to\\best.pt

--ckpt передаётся аргументом ckpt или checkpoint, если он есть в сигнатуре.
Иначе путь кладётся в переменную PLAN_CHECKPOINT_PATH.

Если модель уже прогнана и лежат только маски, тот же расчёт без импорта кода:

    python eval_s.py --gt my_plans_new/masks --split my_plans_new/split.json ^
        --masks path\\to\\preds

Имена масок: <stem>.png, <stem>_idx.png или стадии <stem>_raw.png,
<stem>_clean.png, <stem>_vec.png. Префиксы plan_ / mask_ / image_ / img_
при сопоставлении с эталоном снимаются.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
BG, ROOM, WALL, DOOR, WINDOW = range(5)
NUM_CLASSES = 5
IGNORE = 255
CLASS_NAMES = ["background", "room", "wall", "door", "window"]
DISPLAY_COLORS = np.array([[0, 0, 0], [0, 255, 255], [255, 255, 0], [128, 0, 128], [0, 255, 0]], np.uint8)
MASK_EXT = {".png", ".tif", ".tiff"}
STAGES = ("raw", "clean", "vec", "pred")
STAGE_RE = re.compile(r"_(raw|clean|vec|pred)$")
COLS = [
    "S", "miou4", "iou_room", "iou_wall", "iou_door", "iou_window",
    "objf1_door", "objf1_window", "bf1_wall", "bf1_room", "rooms_R",
]
# Палитра ноутбука бейзлайна (RGB) -> класс сегментации. Нужна, если сдали цветную маску.
PROTO = np.array([
    [0, 0, 0], [0, 255, 255], [255, 255, 0], [255, 128, 0], [0, 0, 255],
    [128, 0, 128], [255, 0, 0], [0, 255, 0], [255, 127, 80], [0, 128, 0],
], np.int32)
PROTO_CLS = np.array([BG, ROOM, WALL, WALL, DOOR, DOOR, WINDOW, WINDOW, DOOR, WINDOW], np.uint8)


def strip_prefix(stem, prefixes=("plan_", "mask_", "img_", "image_")):
    for p in prefixes:
        if stem.startswith(p):
            return stem[len(p):]
    return stem


def _boundary(mask):
    m = mask.astype(np.uint8)
    er = cv2.erode(m, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (m > 0) & (er == 0)


def _matched(src, ref, tol):
    if not src.any() or not ref.any():
        return 0
    dist = cv2.distanceTransform((~ref).astype(np.uint8), cv2.DIST_L2, 3)
    return int((dist[src] <= tol).sum())


def _greedy_match(pred_lab, n_p, gt_lab, n_g, keep_p, keep_g, thr):
    if not len(keep_p) or not len(keep_g):
        return 0
    both = (pred_lab > 0) & (gt_lab > 0)
    inter = np.bincount(pred_lab[both].astype(np.int64) * n_g + gt_lab[both], minlength=n_p * n_g).reshape(n_p, n_g)
    ap = np.bincount(pred_lab.ravel(), minlength=n_p)
    ag = np.bincount(gt_lab.ravel(), minlength=n_g)
    iou = inter / np.maximum(ap[:, None] + ag[None] - inter, 1)
    cand = sorted(((iou[i, j], i, j) for i in keep_p for j in keep_g if iou[i, j] >= thr), reverse=True)
    up, ug = set(), set()
    for _, i, j in cand:
        if i not in up and j not in ug:
            up.add(i)
            ug.add(j)
    return len(up)


def _components(binary, min_area, connectivity):
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=connectivity)
    keep = np.array([i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area], np.int64)
    return lab, n, keep


class FullMetrics:
    """mIoU4, объектный F1 (IoU>=0.3), BF1 (3 px), R комнат (IoU>=0.5). Суммы по всему набору."""

    def __init__(self, room_min_area=200):
        self.cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
        self.bf = {c: np.zeros(4, np.int64) for c in (WALL, ROOM)}
        self.obj = {c: np.zeros(3, np.int64) for c in (DOOR, WINDOW)}
        self.rooms = np.zeros(2, np.int64)
        self.room_min_area = room_min_area

    def update(self, pred, gt):
        s = 1024 / max(gt.shape)
        size = (round(gt.shape[1] * s), round(gt.shape[0] * s))
        gt = cv2.resize(gt, size, interpolation=cv2.INTER_NEAREST)
        pred = cv2.resize(pred, size, interpolation=cv2.INTER_NEAREST)
        valid = gt != IGNORE
        pv = np.where(pred < NUM_CLASSES, pred, BG)
        self.cm += np.bincount(gt[valid].astype(np.int64) * NUM_CLASSES + pv[valid],
                               minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
        for c in self.bf:
            bp, bg = _boundary(pv == c) & valid, _boundary(gt == c) & valid
            self.bf[c] += [_matched(bp, bg, 3), bp.sum(), _matched(bg, bp, 3), bg.sum()]
        for c in self.obj:
            lp, n_p, kp = _components((pv == c) & valid, 20, 8)
            lg, n_g, kg = _components(gt == c, 20, 8)
            tp = _greedy_match(lp, n_p, lg, n_g, kp, kg, 0.3)
            self.obj[c] += [tp, len(kp) - tp, len(kg) - tp]
        lp, n_p, kp = _components((pv == ROOM) & valid, self.room_min_area, 4)
        lg, n_g, kg = _components(gt == ROOM, self.room_min_area, 4)
        self.rooms += [_greedy_match(lp, n_p, lg, n_g, kp, kg, 0.5), len(kg)]

    def result(self):
        tp = np.diag(self.cm).astype(float)
        iou = tp / np.maximum(tp + (self.cm.sum(0) - tp) + (self.cm.sum(1) - tp), 1)
        r = {f"iou_{CLASS_NAMES[c]}": iou[c] for c in (ROOM, WALL, DOOR, WINDOW)}
        r["miou4"] = float(np.mean([iou[c] for c in (ROOM, WALL, DOOR, WINDOW)]))
        for c, (t, f_p, f_n) in self.obj.items():
            r[f"objf1_{CLASS_NAMES[c]}"] = 2 * t / max(2 * t + f_p + f_n, 1)
        for c, (po, pa, go, ga) in self.bf.items():
            pr, rc = po / max(pa, 1), go / max(ga, 1)
            r[f"bf1_{CLASS_NAMES[c]}"] = 2 * pr * rc / max(pr + rc, 1e-9)
        r["rooms_R"] = self.rooms[0] / max(self.rooms[1], 1)
        r["S"] = (50 * r["miou4"] + 20 * (r["objf1_door"] + r["objf1_window"]) / 2
                  + 20 * (r["bf1_wall"] + r["bf1_room"]) / 2 + 10 * r["rooms_R"])
        return {k: float(v) for k, v in r.items()}


def strip_key(stem: str) -> str:
    if stem.endswith("_idx"):
        stem = stem[:-4]
    return strip_prefix(stem)


def load_split(path: str, part: str) -> set[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data[part] if isinstance(data, dict) else data
    keys = set()
    for item in items:
        if not isinstance(item, str):
            raise SystemExit(f"split: ожидаются имена файлов строками, встретилось {type(item).__name__}")
        keys.add(strip_key(Path(item).stem))
    return keys


def index_dir(folder: Path, exts: set[str]) -> dict[str, Path]:
    if not folder.is_dir():
        raise SystemExit(f"нет папки {folder}")
    out = {}
    for f in sorted(folder.iterdir()):
        if not f.is_file() or f.suffix.lower() not in exts:
            continue
        key = strip_key(f.stem)
        if key in out:
            raise SystemExit(f"два файла сводятся к одному ключу {key!r}: {out[key].name} и {f.name}")
        out[key] = f
    return out


def index_preds(folder: Path) -> dict[str, dict[str, Path]]:
    """stem -> {stage: path}. Файл без суффикса стадии считается итоговой маской pred."""
    if not folder.is_dir():
        raise SystemExit(f"нет папки предсказаний {folder}")
    out: dict[str, dict[str, Path]] = {}
    for f in sorted(folder.iterdir()):
        if not f.is_file() or f.suffix.lower() not in MASK_EXT:
            continue
        stem = f.stem[:-4] if f.stem.endswith("_idx") else f.stem
        m = STAGE_RE.search(stem)
        if m:
            stage, base = m.group(1), stem[:m.start()]
        else:
            stage, base = "pred", stem
        key = strip_prefix(base)
        slot = out.setdefault(key, {})
        if stage in slot:
            raise SystemExit(f"две маски {key}/{stage} в {folder}: {slot[stage].name} и {f.name}")
        slot[stage] = f
    if not out:
        raise SystemExit(f"в {folder} нет png-масок")
    return out


def _quantize(rgb: np.ndarray, proto: np.ndarray, cls: np.ndarray):
    out = np.empty(rgb.shape[:2], np.uint8)
    err = 0.0
    n = 0
    for y in range(0, rgb.shape[0], 256):
        chunk = rgb[y:y + 256].astype(np.int32)
        dist = ((chunk[:, :, None, :] - proto[None, None]) ** 2).sum(-1)
        k = dist.argmin(-1)
        err += float(dist.min(-1).sum())
        n += k.size
        out[y:y + 256] = cls[k]
    return out, err / max(n, 1)


def as_index(mask: np.ndarray, where: str) -> np.ndarray:
    """Индекс 0..4 / 255, либо цветная маска в палитре DISPLAY_COLORS или ноутбука."""
    if mask.ndim == 3 and mask.shape[2] == 4:
        mask = mask[:, :, :3]
    if mask.ndim == 3 and (mask[:, :, 0] == mask[:, :, 1]).all() and (mask[:, :, 1] == mask[:, :, 2]).all():
        mask = mask[:, :, 0]
    if mask.ndim == 2:
        vals = set(np.unique(mask).tolist())
        if not vals <= {0, 1, 2, 3, 4, 255}:
            raise SystemExit(f"{where}: в маске значения {sorted(vals)}, нужны 0..4 и 255")
        return mask.astype(np.uint8)
    if mask.ndim != 3 or mask.shape[2] != 3:
        raise SystemExit(f"{where}: ожидается HxW или HxWx3, получено {mask.shape}")
    rgb = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB) if mask.dtype == np.uint8 else mask
    candidates = (
        (DISPLAY_COLORS.astype(np.int32), np.arange(5, dtype=np.uint8)),
        (PROTO, PROTO_CLS),
    )
    best = None
    for proto, cls in candidates:
        idx, err = _quantize(rgb, proto, cls)
        if best is None or err < best[0]:
            best = (err, idx)
    if best[0] > 50:
        raise SystemExit(
            f"{where}: это не индексная маска и не известная палитра "
            f"(средняя ошибка цвета {best[0]:.0f}). Нужны классы 0 фон, 1 помещение, 2 стена, 3 дверь, 4 окно."
        )
    return best[1]


def read_mask(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise SystemExit(f"не читается маска {path}")
    return as_index(m, str(path))


def fit_to(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    if pred.shape != gt.shape:
        pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    return pred


def score_pairs(pairs) -> dict[str, float]:
    """pairs — пары (предсказание, эталон), уже одного размера, индексные маски."""
    metric = FullMetrics()
    n = 0
    for pred, gt in pairs:
        metric.update(fit_to(pred, gt), gt)
        n += 1
    if n == 0:
        raise SystemExit("нет ни одной пары предсказание/эталон")
    return metric.result()


def final_stage(stages: set[str]) -> str:
    if "vec" in stages:
        return "vec"
    if stages == {"pred"} or len(stages) == 1:
        return next(iter(stages))
    raise SystemExit(
        "несколько стадий и нет vec: " + ", ".join(sorted(stages))
        + ". Верните из predict ключ vec или одну маску — в зачёт идёт геометрия на выходе."
    )


def parse_predict(spec: str) -> tuple[Path, str]:
    """file.py или file.py:func. Двоеточие диска в C:\\... не считается именем функции."""
    m = re.match(r"^(.*\.py)(?::([A-Za-z_]\w*))?$", spec.strip().strip('"'), flags=re.IGNORECASE)
    if not m:
        raise SystemExit(f"--predict: ожидалось файл.py или файл.py:функция, получено {spec!r}")
    path = Path(m.group(1))
    if not path.is_file():
        raise SystemExit(f"нет файла пайплайна {path}")
    return path, m.group(2) or "predict"


def load_predict(path: Path, func: str):
    sys.path.insert(0, str(path.resolve().parent))
    mod_name = "submission_" + re.sub(r"\W", "_", path.stem)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"не импортируется {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, func):
        raise SystemExit(f"в {path} нет функции {func}")
    return getattr(module, func)


def call_predict(fn, image: Path, ckpt: str | None):
    params = [
        p for p in inspect.signature(fn).parameters.values()
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]
    names = [p.name for p in params]
    if ckpt and "ckpt" in names:
        return fn(str(image), ckpt=ckpt)
    if ckpt and "checkpoint" in names:
        return fn(str(image), checkpoint=ckpt)
    if ckpt and len(names) >= 2:
        return fn(str(image), ckpt)
    if ckpt:
        os.environ["PLAN_CHECKPOINT_PATH"] = ckpt
    return fn(str(image))


def normalize_output(out, where: str) -> dict[str, np.ndarray]:
    if isinstance(out, (str, Path)):
        return {"pred": read_mask(Path(out))}
    if isinstance(out, np.ndarray):
        return {"pred": as_index(out, where)}
    if isinstance(out, dict) and out:
        masks = {}
        for key, val in out.items():
            if isinstance(val, (str, Path)):
                masks[str(key)] = read_mask(Path(val))
            elif isinstance(val, np.ndarray):
                masks[str(key)] = as_index(val, f"{where}[{key}]")
            else:
                raise SystemExit(f"{where}: стадия {key} имеет тип {type(val).__name__}, нужна маска")
        return masks
    raise SystemExit(f"{where}: predict должен вернуть маску или словарь масок, получено {type(out).__name__}")


def collect_plans(gt_dir: Path, split: str | None, part: str) -> list[tuple[str, Path]]:
    keep = load_split(split, part) if split else None
    plans = []
    for key, path in index_dir(gt_dir, MASK_EXT).items():
        if keep is not None and key not in keep:
            continue
        plans.append((key, path))
    if not plans:
        raise SystemExit("нет эталонных масок (проверьте --gt, --split и --part)")
    return plans


def pred_stages(index: dict) -> set[str]:
    stages = {stage for slot in index.values() for stage in slot}
    return stages or {"pred"}


def masks_for_pred(sub, key: str, gt: np.ndarray) -> tuple[dict[str, np.ndarray], bool]:
    """Нет файла — пустая маска по каждой стадии, которую сдача вообще отдаёт.

    Иначе пропущенный план выпал бы из суммы и S стал бы выше, чем есть.
    """
    slot = sub["index"].get(key, {})
    masks = {}
    for stage in sub["stages"]:
        if stage in slot:
            masks[stage] = read_mask(slot[stage])
        else:
            masks[stage] = np.zeros_like(gt)
    return masks, not slot


def _metric_line(row: dict) -> str:
    return (
        f"{row['stage']:<8}{row['S']:8.2f}{row['miou4']:8.3f}"
        f"{row['iou_room']:7.3f}{row['iou_wall']:7.3f}{row['iou_door']:7.3f}{row['iou_window']:7.3f}"
        f"{row['objf1_door']:7.3f}{row['objf1_window']:7.3f}{row['bf1_wall']:7.3f}{row['bf1_room']:7.3f}"
        f"{row['rooms_R']:7.3f}"
    )


def format_report(rows: list[dict], n_plans: int, missing: int, failures: list[str]) -> str:
    final = next(r for r in rows if r["final"])
    lines = [
        f"Планов: {n_plans}",
        "S = 50*mIoU4 + 20*mean(F1 двери, F1 окна) + 20*mean(BF1 стены, BF1 помещения) + 10*R помещений",
        "S — по суммарной матрице набора, не среднее по планам.",
        "",
        f"S = {final['S']:.2f}  (стадия {final['stage']})",
        "",
        f"{'стадия':<8}{'S':>8}{'mIoU4':>8}{'room':>7}{'wall':>7}{'door':>7}{'win':>7}"
        f"{'F1d':>7}{'F1w':>7}{'BFw':>7}{'BFr':>7}{'R':>7}",
    ]
    for row in rows:
        lines.append(_metric_line(row))
    if missing:
        lines.append(
            f"\nНет маски у {missing} из {n_plans}. На пропущенных планах подставлена пустая маска, S ниже."
        )
    if failures:
        lines.append("\nОшибки пайплайна (эти планы не вошли в S):")
        lines.extend("  " + item for item in failures)
    return "\n".join(lines) + "\n"


def write_outputs(out: Path, text: str, payload: dict, per_plan: list[dict]):
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(text, encoding="utf-8")
    (out / "report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    if per_plan:
        keys = []
        for row in per_plan:
            for k in row:
                if k not in keys:
                    keys.append(k)
        with open(out / "per_plan.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sorted(per_plan, key=lambda r: r.get("S", 0)))
    print(text)
    print(f"отчёт: {out / 'report.txt'}")
    print(f"по планам (трудные сверху): {out / 'per_plan.csv'}")


def evaluate(a) -> int:
    if bool(a.predict) == bool(a.masks):
        raise SystemExit("укажите ровно одно: --predict файл.py или --masks папка")
    plans = collect_plans(Path(a.gt), a.split, a.part)
    if a.limit:
        plans = plans[:a.limit]

    if a.predict:
        if not a.images:
            raise SystemExit("для --predict нужен --images")
        images = index_dir(Path(a.images), IMG_EXT)
        path, func = parse_predict(a.predict)
        fn = load_predict(path, func)
        ckpt = a.ckpt
        index = stages = None
    else:
        images = fn = ckpt = None
        index = index_preds(Path(a.masks))
        stages = pred_stages(index)

    save_dir = None
    if a.save_preds:
        save_dir = Path(a.out) / "preds"
        save_dir.mkdir(parents=True, exist_ok=True)

    pooled: dict[str, FullMetrics] = {}
    per_plan_rows = []
    missing = 0
    failures = []
    seconds = []
    expected_stages = None

    for i, (key, gt_path) in enumerate(plans, 1):
        gt = read_mask(gt_path)
        print(f"[{i}/{len(plans)}] {key}", flush=True)
        t0 = time.perf_counter()
        try:
            if index is not None:
                masks, missed = masks_for_pred({"index": index, "stages": stages}, key, gt)
                if missed:
                    missing += 1
            else:
                image = images.get(key)
                if image is None:
                    raise SystemExit(f"нет картинки для ключа {key}")
                masks = normalize_output(call_predict(fn, image, ckpt), key)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001 — сбой чужого пайплайна не должен молча стать нулём
            failures.append(f"{key}: {type(exc).__name__}: {exc}")
            print(f"  ошибка — {type(exc).__name__}: {exc}", flush=True)
            continue
        seconds.append(time.perf_counter() - t0)
        got = set(masks)
        if expected_stages is None:
            expected_stages = got
        elif got != expected_stages:
            raise SystemExit(
                f"{key}: набор масок {sorted(got)} не совпал с первым планом {sorted(expected_stages)}. "
                "На каждом плане predict должен возвращать одно и то же."
            )
        row = {"plan": key, "sec": round(seconds[-1], 3)}
        for stage, pred in masks.items():
            pred = fit_to(pred, gt)
            if save_dir is not None and fn is not None:
                cv2.imwrite(str(save_dir / f"{key}_{stage}.png"), pred)
            pooled.setdefault(stage, FullMetrics()).update(pred, gt)
            one = FullMetrics()
            one.update(pred, gt)
            row[f"S_{stage}"] = round(one.result()["S"], 2)
        per_plan_rows.append(row)

    if not pooled:
        raise SystemExit("ни один план не посчитался")
    chosen = final_stage(set(pooled))
    rows = []
    for stage, metric in pooled.items():
        result = metric.result()
        rows.append({"stage": stage, "final": stage == chosen, **{k: result[k] for k in COLS}})
    rows.sort(key=lambda r: (not r["final"], r["stage"]))
    for row in per_plan_rows:
        row["S"] = row.get(f"S_{chosen}")

    text = format_report(rows, len(plans), missing, failures)
    final = next(r for r in rows if r["final"])
    payload = {
        "S": final["S"],
        "stage": final["stage"],
        "n_plans": len(plans),
        "missing": missing,
        "sec_median": float(np.median(seconds)) if seconds else None,
        "failures": failures,
        "stages": rows,
    }
    write_outputs(Path(a.out), text, payload, per_plan_rows)
    return 2 if failures else 0


def _toy_mask() -> np.ndarray:
    m = np.zeros((400, 500), np.uint8)
    m[40:360, 40:460] = WALL
    m[60:340, 60:440] = ROOM
    m[340:360, 180:280] = DOOR
    m[40:60, 160:280] = WINDOW
    return m


def _self_test() -> None:
    import tempfile

    gt = _toy_mask()
    same = score_pairs([(gt, gt)])
    if abs(same["S"] - 100) > 1e-6:
        raise SystemExit(f"одинаковые маски должны давать S=100, получено {same['S']}")
    broken = gt.copy()
    broken[gt == DOOR] = WALL
    worse = score_pairs([(broken, gt)])
    if not (worse["S"] < same["S"] and worse["objf1_door"] == 0 and worse["iou_door"] == 0):
        raise SystemExit(f"стёртая дверь не обнулила F1/IoU двери: {worse}")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        gt_dir, img_dir = root / "gt", root / "images"
        good_dir, bad_dir = root / "good", root / "bad"
        for d in (gt_dir, img_dir, good_dir, bad_dir):
            d.mkdir()
        cv2.imwrite(str(gt_dir / "mask_flat1.png"), gt)
        cv2.imwrite(str(img_dir / "plan_flat1.png"), np.full((400, 500, 3), 255, np.uint8))
        cv2.imwrite(str(good_dir / "flat1_vec.png"), gt)
        cv2.imwrite(str(bad_dir / "flat1.png"), broken)
        code = (
            "import cv2\n"
            "from pathlib import Path\n"
            "def predict(image_path, ckpt=None):\n"
            "    m = cv2.imread(str(Path(ckpt) / 'flat1_vec.png'), cv2.IMREAD_UNCHANGED)\n"
            "    return {'vec': m}\n"
        )
        pipe = root / "pipe.py"
        pipe.write_text(code, encoding="utf-8")
        def run(out, **kw):
            base = dict(gt=str(gt_dir), images=None, split=None, part="test", limit=0,
                        predict=None, ckpt=None, masks=None, out=str(out), save_preds=False)
            base.update(kw)
            return evaluate(argparse.Namespace(**base))

        out = root / "out"
        rc = run(out, images=str(img_dir), predict=str(pipe), ckpt=str(good_dir))
        report = json.loads((out / "report.json").read_text(encoding="utf-8"))
        if rc != 0 or abs(report["S"] - 100) > 1e-6 or report["stage"] != "vec":
            raise SystemExit(f"пайплайн не получил S=100 по vec: {report}")

        out_good = root / "out_good"
        run(out_good, masks=str(good_dir))
        good = json.loads((out_good / "report.json").read_text(encoding="utf-8"))
        if abs(good["S"] - 100) > 1e-6:
            raise SystemExit(f"папка масок не получила S=100: {good}")

        out_bad = root / "out_bad"
        run(out_bad, masks=str(bad_dir))
        bad = json.loads((out_bad / "report.json").read_text(encoding="utf-8"))
        door = next(s for s in bad["stages"] if s["final"])
        if bad["S"] >= 100 or door["objf1_door"] != 0:
            raise SystemExit(f"маска без двери должна быть хуже: {bad}")

        gt2, pred2 = root / "gt2", root / "pred2"
        gt2.mkdir()
        pred2.mkdir()
        cv2.imwrite(str(gt2 / "a.png"), gt)
        cv2.imwrite(str(gt2 / "b.png"), gt)
        cv2.imwrite(str(pred2 / "a.png"), gt)
        out2 = root / "out2"
        run(out2, gt=str(gt2), masks=str(pred2))
        half = json.loads((out2 / "report.json").read_text(encoding="utf-8"))
        if half["S"] >= 100:
            raise SystemExit(f"пропущенный план не снизил S: {half['S']}")
    print("self-test: S=100 на совпавшей маске, дырка в сдаче и стёртая дверь снижают S")


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if "--self-test" in argv:
        _self_test()
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="эталон: индексные PNG (0..4, 255=игнор) или цветные")
    ap.add_argument("--images", help="картинки планов; обязательны вместе с --predict")
    ap.add_argument("--split", help="split.json; без него берутся все маски из --gt")
    ap.add_argument("--part", default="test")
    ap.add_argument("--predict", help="файл.py разработчика с функцией predict (или файл.py:другое_имя)")
    ap.add_argument("--ckpt", help="чекпойнт: уйдёт в predict(..., ckpt=) или в PLAN_CHECKPOINT_PATH")
    ap.add_argument("--masks", help="папка уже посчитанных масок, вместо --predict")
    ap.add_argument("--out", default="eval_s_out")
    ap.add_argument("--limit", type=int, default=0, help="взять только первые N планов")
    ap.add_argument("--save-preds", action="store_true", help="сохранить маски, которые вернул пайплайн")
    ap.add_argument("--self-test", action="store_true", help="проверка формулы на синтетической маске")
    return evaluate(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
