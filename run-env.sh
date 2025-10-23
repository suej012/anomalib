#!/bin/bash

docker stop anomalib-env || true
docker rm anomalib-env || true

docker run --gpus all -it \
  -v ~/Workspace/anomalib:/workspace \
  --shm-size=32g \
  --ipc=host \
  --network=host \
  --name anomalib-env \
  -e DISPLAY=$DISPLAY \
  -e QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  anomalib-env:latest

