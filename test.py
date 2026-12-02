import os
import numpy as np
from train import build_cbanet


def predict_displacements(
    data_path: str = "cbanet_splits.npz",
    weights_path: str = "checkpoints/cbanet_seed0.weights.h5",
    calib_path: str = "checkpoints/norm_and_calib_seed0.npz",
):
    model = build_cbanet()

    if not (os.path.exists(data_path) and os.path.exists(weights_path) and os.path.exists(calib_path)):
        print("[Info] Field-trial dataset/weights not present; running synthetic inference check...")
        dummy_ahrs = np.random.randn(8, 20, 10).astype(np.float32)
        dummy_dvl = np.random.randn(8, 4, 3).astype(np.float32)
        pred = model.predict([dummy_ahrs, dummy_dvl], verbose=0)
        print(f"[OK] Predicted 1-s displacement shape: {pred.shape}")
        return pred

    data = np.load(data_path)
    calib = np.load(calib_path)

    ahrs_te = (data["ahrs_test"] - calib["ahrs_mean"]) / calib["ahrs_std"]
    dvl_te = (data["dvl_test"] - calib["dvl_mean"]) / calib["dvl_std"]

    model.load_weights(weights_path)
    pred_disp = model.predict([ahrs_te, dvl_te], batch_size=256, verbose=0) - calib["val_bias"]
    print(f"Predicted displacements shape: {pred_disp.shape}")
    return pred_disp


if __name__ == "__main__":
    predict_displacements()
