#!/bin/sh

# Copyright (c) Meta Platforms, Inc. and affiliates.
# See file LICENSE.txt in the main directory.

VENV=${./.venv}
python3 -m venv $VENV

source $VENV/bin/activate

pip install --upgrade pip
pip install mlx tqdm numpy matplotlib

