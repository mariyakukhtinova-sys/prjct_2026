# Образ инференса ансамбля 768 на CPU. Сборка из корня проекта:
#   docker build -t floorplan .
# Запуск и оценка описаны в README, раздел «Запуск в Docker».
#
# Воспроизводимость: базовый образ закреплён по дайджесту, версии всех пакетов,
# включая транзитивные, — в constraints-docker.txt, исходный чекпойнт Raster2Seq
# проверяется по SHA-256.

ARG BASE_IMAGE=python:3.9-slim@sha256:2d97f6910b16bd338d3060f261f53f144965f755599aab1acda1e13cf1731b1b


# Загрузка исходного чекпойнта Raster2Seq (1,45 ГБ) отдельным этапом: слой не зависит
# от кода и пакетов, поэтому при пересборке берётся из кэша и не качается заново.
# Повторы и докачка нужны, потому что длинная загрузка с HuggingFace может обрываться.
FROM --platform=$BUILDPLATFORM ${BASE_IMAGE} AS download
ARG RASTER_URL=https://huggingface.co/haopt/Raster2Seq/resolve/main/cubicasa5k/checkpoint.pth
ARG RASTER_SHA256=f7c0ef9379aa8cf11349da8b2179214e0d495af758383984a2361a1309aab3b7
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/* \
 && for attempt in 1 2 3 4 5 6 7 8 9 10; do \
        curl -fL --retry 5 --retry-delay 5 -C - -o /tmp/raster2seq_cubicasa5k.pth "$RASTER_URL" && break; \
        echo "Повтор загрузки, попытка $attempt"; sleep 10; \
    done \
 && echo "$RASTER_SHA256  /tmp/raster2seq_cubicasa5k.pth" | sha256sum -c -


FROM ${BASE_IMAGE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
# PyTorch ставится из CPU-индекса: сборка с CUDA с PyPI занимает несколько гигабайт.
# OpenCV той же версии без GUI, чтобы не тянуть системные графические библиотеки.
# Встроенный pip 23.0 не принимает метаданные свежих зависимостей PyTorch, поэтому он заменяется первым.
COPY requirements.txt constraints-docker.txt ./
RUN pip install pip==26.0.1 \
 && pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
        -c constraints-docker.txt torch torchvision \
 && sed 's/^opencv-python==/opencv-python-headless==/' requirements.txt > /tmp/requirements-docker.txt \
 && pip install -r /tmp/requirements-docker.txt -c constraints-docker.txt \
 && pip check \
 && rm /tmp/requirements-docker.txt


# Подготовка весов для инференса: из чекпойнта сохраняются только EMA-тензоры.
FROM base AS raster
COPY --from=download /tmp/raster2seq_cubicasa5k.pth /tmp/raster2seq_cubicasa5k.pth
COPY . .
RUN python build_pipeline.py --raster-checkpoint /tmp/raster2seq_cubicasa5k.pth


FROM base
COPY . .
COPY --from=raster /app/models/raster2seq/cubicasa5k_ema.pt models/raster2seq/cubicasa5k_ema.pt
COPY --from=raster /app/deliverables/ensemble_768/solution_config.json deliverables/ensemble_768/solution_config.json
COPY --from=raster /app/vendor/raster2seq vendor/raster2seq
ENTRYPOINT ["python", "docker_entry.py"]
CMD ["help"]
