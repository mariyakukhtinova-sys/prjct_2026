"""Точка входа контейнера. Каталог с данными подключается томом в /data."""
import os
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent

USAGE = '''Команды контейнера (данные подключаются томом: -v <папка>:/data):

  solve <план.png> [--out <каталог>]
      Маска, геометрия JSON, наложение и список мест для проверки по одному плану.
      По умолчанию результаты пишутся в /data/output.

  eval --images <картинки> --gt <эталонные маски> [--split <split.json> --part test]
       [--ckpt baseline] [--limit N] [--out <каталог>]
      Оценка скриптом заказчика experiments/eval_s.py через функцию predict из eval_predict.py.
      --ckpt baseline оценивает исходную U-Net 512 тем же способом. По умолчанию отчёт в /data/eval_s_out.
      С --masks <папка> считаются уже готовые маски без запуска моделей.

  selftest
      Самопроверка формулы скрипта заказчика.

  Любая другая команда выполняется как есть, например: python predict.py /data/plan.png
'''


def with_default(args, flag, value):
    if any(arg == flag or arg.startswith(flag + '=') for arg in args):
        return args
    return [*args, flag, value]


def main():
    command, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ('help', [])
    python = sys.executable
    if command in ('help', '-h', '--help'):
        print(USAGE)
        return 0
    if command == 'solve':
        argv = [python, str(APP / 'solve.py'), *with_default(args, '--out', '/data/output')]
    elif command == 'eval':
        if '--predict' not in args and '--masks' not in args:
            args = ['--predict', str(APP / 'eval_predict.py'), *args]
        argv = [python, str(APP / 'experiments/eval_s.py'), *with_default(args, '--out', '/data/eval_s_out')]
    elif command == 'selftest':
        argv = [python, str(APP / 'experiments/eval_s.py'), '--self-test']
    else:
        argv = [command, *args]
    os.chdir(APP)
    os.execvp(argv[0], argv)


if __name__ == '__main__':
    sys.exit(main())
