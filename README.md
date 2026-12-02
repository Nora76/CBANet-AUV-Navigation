# CBANet

Core implementation of the dual-branch **Convolutional–Bidirectional Recurrent Attention Network (CBANet)** for autonomous underwater vehicle (AUV) horizontal displacement estimation.

## Structure
- `train.py`: Dual-branch CBANet architecture definition (`20 x 10` 10 Hz AHRS branch + `4 x 3` 2 Hz DVL branch), training-only Z-score standardization, learning-rate scheduling, early stopping, and validation residual calibration.
- `test.py`: Displacement inference and validation-bias calibration interface.

> **Note:** Raw field-trial datasets and trained weights are confidential due to project restrictions. Running `python train.py` or `python test.py` directly executes a model summary and forward-pass sanity check with synthetic tensors (`1,138,590` trainable parameters).
