import argparse
import json
from pathlib import Path, PurePosixPath
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from experiments.run_raster2seq_macos import CHECKSUM, REVISION, inference_state, portable_checkout, sha256_file
from solution import BASELINE, FINAL_CONFIG, ROOT, load_config


SOURCE_SHA256 = '8c6dfd4523b4264a359fbc3825720185bb7a09da3f54937730f977fbf6e7059d'
VENDOR = ROOT / 'vendor/raster2seq'
WEIGHTS = ROOT / 'models/raster2seq/cubicasa5k_ema.pt'
CANDIDATE = ROOT / 'experiments/full_resolution/ensemble_768_config.json'
RUNTIME_FILES = (
    'solve.py', 'solution.py', 'predict.py', 'floorplan_geometry.py', 'door_fusion.py', 'wall_diagnostics.py',
    'wall_cleanup.py', 'wall_repair.py', 'raster_room_fusion.py', 'requirements.txt', 'experiments/run_architectures.py',
    'experiments/run_raster2seq_macos.py', 'experiments/vendor_pidnet/pidnet.py',
    'experiments/vendor_pidnet/model_utils.py', 'experiments/vendor_pidnet/pidnet_license.txt',
)
INSTRUCTIONS = '''# Восстановление геометрии плана этажа

Проверенная среда — Python 3.9 и CPU. Из корня распакованного архива выполните команды.

```bash
python3 -m pip install -r requirements.txt
python3 solve.py plan.png --out output
```

На вход подаётся PNG или JPEG. В каталоге `output` сохраняются цветная маска исходного размера,
JSON с комнатами, стенами и проёмами, наложение на изображение и JSON для ручной проверки.
Координаты заданы в исходных пикселях. Красным отмечены проёмы без привязки (`wall_id: null`),
жёлтым — предварительные привязки с одной опорой (`attachment: provisional`).
Поле `rooms_open_to_exterior` указывает на помещения, которые стоит проверить на разрывы.

## Источники и лицензии

- U-Net и PIDNet-S дообучены на локальной адаптации [CubiCasa5K](https://github.com/CubiCasa/CubiCasa5k/blob/master/LICENSE), CC BY-NC 4.0.
- Код [PIDNet](https://github.com/XuJiacong/PIDNet) распространяется по [MIT](experiments/vendor_pidnet/pidnet_license.txt).
- Код [Raster2Seq](https://github.com/Cornell-VAILab/Raster2Seq/tree/{revision}) используется по [MIT](vendor/raster2seq/LICENSE).
  Для инференса на CPU задействованы PyTorch-оператор внимания и отложенные импорты кода обучения.
- Веса Raster2Seq CubiCasa5K опубликовали Hao Phung и Hadar Averbuch-Elor под [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
  Веса в архиве содержат EMA-тензоры инференса без состояния оптимизатора и обучения. Значения и точность тензоров сохранены.
  [Модель](https://huggingface.co/haopt/Raster2Seq) · [Примечание авторов к лицензии](vendor/raster2seq/LICENSE-CHECKPOINTS)
'''


def is_vendor_file(relative):
    if relative.as_posix() in ('predict.py', 'LICENSE', 'LICENSE-CHECKPOINTS'):
        return True
    return (relative.suffix == '.py' and relative.parts[0] in ('datasets', 'models', 'util')
            and relative.parts[:3] != ('models', 'ops', 'build'))


def vendored_files():
    required = ('predict.py', 'LICENSE', 'LICENSE-CHECKPOINTS', 'models/raster2seq.py',
                'datasets/inference_tokens.py', 'models/ops/functions/ms_deform_attn_func.py')
    missing = [name for name in required if not (VENDOR / name).is_file()]
    if missing:
        raise FileNotFoundError(f'В vendor/raster2seq отсутствуют файлы: {", ".join(missing)}')
    return sorted(path for path in VENDOR.rglob('*') if path.is_file() and is_vendor_file(path.relative_to(VENDOR)))


def stage_source(source_archive):
    if sha256_file(source_archive) != SOURCE_SHA256:
        raise ValueError(f'Некорректный архив исходников Raster2Seq {REVISION}')
    files = []
    with tarfile.open(source_archive, 'r:gz') as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if not member.isfile() or parts[0] != f'Raster2Seq-{REVISION}' or '..' in parts:
                continue
            relative = Path(*parts[1:])
            if is_vendor_file(relative):
                destination = VENDOR / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source:
                    destination.write_bytes(source.read())
                files.append(destination)
    portable_checkout(VENDOR)
    return [*files, VENDOR / 'datasets/inference_tokens.py']


def export_weights(checkpoint_path):
    if sha256_file(checkpoint_path) != CHECKSUM:
        raise ValueError('Контрольная сумма исходного чекпойнта Raster2Seq не совпала')
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    temporary = WEIGHTS.with_suffix('.pt.tmp')
    torch.save({'ema': inference_state(checkpoint['ema'])}, temporary)
    temporary.replace(WEIGHTS)


def build(source_archive, checkpoint_path):
    config = load_config(CANDIDATE)
    for path, digest in config['weights_sha256'].items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f'Веса изменились после эксперимента на validation: {path}')
    vendor_files = vendored_files() if source_archive is None else stage_source(source_archive)
    export_weights(checkpoint_path)
    config['baseline_weights_sha256'] = {path: config['weights_sha256'][path] for path in BASELINE['models']}
    config['raster_room_fusion'].update(vendor=VENDOR.relative_to(ROOT).as_posix(),
                                        weights=WEIGHTS.relative_to(ROOT).as_posix(),
                                        weights_sha256=sha256_file(WEIGHTS))
    FINAL_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    temporary_config = FINAL_CONFIG.with_suffix('.json.tmp')
    temporary_config.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary_config.replace(FINAL_CONFIG)

    write_bundle(config, vendor_files)


def write_bundle(config, vendor_files):
    """Упаковать код и подготовленные веса, проверив соответствие конфигурации."""
    raster = config['raster_room_fusion']
    if sha256_file(WEIGHTS) != raster['weights_sha256']:
        raise ValueError('Веса Raster2Seq не соответствуют конфигурации')
    bundle = FINAL_CONFIG.with_name('inference_bundle.zip')
    temporary_bundle = bundle.with_suffix('.zip.tmp')
    files = [*(ROOT / path for path in RUNTIME_FILES), *(ROOT / path for path in config['weights_sha256']),
             *vendor_files, WEIGHTS, FINAL_CONFIG]
    with ZipFile(temporary_bundle, 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in files:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr('README.md', INSTRUCTIONS.format(revision=REVISION))
    temporary_bundle.replace(bundle)
    print(bundle)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Собрать автономный архив инференса ансамбля 768')
    parser.add_argument('--raster-source', type=Path, help='Архив для восстановления vendor/raster2seq')
    parser.add_argument('--raster-checkpoint', type=Path, required=True, help='Исходные веса CubiCasa5K Raster2Seq')
    arguments = parser.parse_args()
    build(arguments.raster_source, arguments.raster_checkpoint)
