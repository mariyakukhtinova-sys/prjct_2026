"""Точка входа контейнера. Каталог с данными подключается томом в /data."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

APP = Path(__file__).resolve().parent

USAGE = '''Команды контейнера (данные подключаются томом: -v <папка>:/data):

  solve <план.png> [--out <каталог>]
      Маска, геометрия JSON, наложение и список мест для проверки по одному плану.
      По умолчанию результаты пишутся в /data/output.

  eval --images <картинки> --gt <эталонные маски> [--split <split.json> --part test]
       [--ckpt baseline] [--limit N] [--out <каталог>]
      Оценка скриптом заказчика experiments/eval_s.py через функцию predict из eval_predict.py.
      --ckpt baseline оценивает исходную U-Net 512 тем же способом. По умолчанию отчёт в /data/eval_s_out.

  eval --masks <папка> --gt <эталонные маски> [--out <каталог>]
      Принимает каталог результатов solve или готовые маски в формате eval_s.py без запуска моделей.

  selftest
      Проверка моделей, чтения результатов solve и формулы скрипта заказчика.

  Любая другая команда выполняется как есть, например: python predict.py /data/plan.png
'''


def with_default(args, flag, value):
    if any(arg == flag or arg.startswith(flag + '=') for arg in args):
        return args
    return [*args, flag, value]


def evaluate(args):
    from experiments import eval_s

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--masks', type=Path)
    parser.add_argument('--out', type=Path, default=Path('/data/eval_s_out'))
    options, rest = parser.parse_known_args(args)
    rest.extend(['--out', str(options.out)])
    if options.masks is None:
        if '--save-preds' in rest and any((options.out / 'preds').glob('*.png')):
            parser.error('В каталоге preds уже есть маски. Укажите другой --out для нового запуска')
        return eval_s.main(with_default(rest, '--predict', str(APP / 'eval_predict.py')))

    folder = options.masks
    if not any(folder.glob('*_geometry.json')) and not any(folder.glob('*_review.json')):
        return eval_s.main([*rest, '--masks', str(folder)])

    from experiments.prepare_customer_masks import prepare_solve_output

    with TemporaryDirectory() as tmp:
        try:
            prepare_solve_output(folder, Path(tmp))
        except (ValueError, KeyError, OSError) as exc:
            parser.error(f'Ошибка чтения результата solve из {folder}: {exc}')
        return eval_s.main([*rest, '--masks', tmp])


def selftest():
    from PIL import Image, ImageDraw
    from experiments import eval_s

    # На маленьком плане проверяем обе U-Net, PIDNet и принудительный вызов Raster2Seq.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = json.loads((APP / 'deliverables/ensemble_768/solution_config.json').read_text(encoding='utf-8'))
        config['raster_room_fusion']['trigger_min_area_512'] = 0
        settings = root / 'config.json'
        settings.write_text(json.dumps(config), encoding='utf-8')
        plan = Image.new('RGB', (320, 240), 'white')
        ImageDraw.Draw(plan).rectangle((32, 32, 288, 208), outline='black', width=8)
        plan.save(root / 'sample.png')
        output = root / 'output'
        subprocess.run([sys.executable, 'solve.py', root / 'sample.png', '--config', settings,
                        '--out', output], check=True)
        gt = root / 'gt'
        gt.mkdir()
        target = Image.new('L', plan.size)
        ImageDraw.Draw(target).rectangle((32, 32, 288, 208), fill=1, outline=2, width=8)
        target.save(gt / 'sample.png')
        print('\nОценка результата solve на синтетическом плане. Балл S ниже не отражает качество модели:'
              '\nплан искусственный, проверяется только, что все стадии raw, clean и vec посчитались.\n', flush=True)
        evaluate(['--masks', str(output), '--gt', str(gt), '--out', str(root)])
        report = json.loads((root / 'report.json').read_text(encoding='utf-8'))
        stages = {row['stage'] for row in report['stages']}
        if stages != {'raw', 'clean', 'vec'} or report['stage'] != 'vec' or report['missing'] or report['failures']:
            raise SystemExit('Не удалось оценить геометрию из solve')
        print('Модели и оценка результата solve на синтетическом плане прошли проверку')
    print('\nСамопроверка формулы скрипта заказчика на эталонных примерах.\n', flush=True)
    return eval_s.main(['--self-test'])


def main():
    command, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ('help', [])
    python = sys.executable
    os.chdir(APP)
    if command in ('help', '-h', '--help'):
        print(USAGE)
        return 0
    if command == 'solve':
        argv = [python, str(APP / 'solve.py'), *with_default(args, '--out', '/data/output')]
    elif command == 'eval':
        return evaluate(args)
    elif command == 'selftest':
        return selftest()
    else:
        argv = [command, *args]
    os.execvp(argv[0], argv)


if __name__ == '__main__':
    sys.exit(main())
