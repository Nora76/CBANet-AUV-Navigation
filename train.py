import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import Input, Model, callbacks, layers, optimizers


def _sensor_branch(inp: tf.Tensor, num_heads: int = 4, key_dim: int = 100, dropout: float = 0.2) -> tf.Tensor:
    """Native-rate feature branch: Conv1D(64) -> Conv1D(128) -> MaxPool -> BiLSTM -> MHA -> GAP -> FC(128)."""
    x = layers.Conv1D(filters=64, kernel_size=3, strides=1, padding="same", activation="relu")(inp)
    x = layers.Conv1D(filters=128, kernel_size=3, strides=1, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2, strides=2)(x)
    x = layers.Bidirectional(layers.LSTM(units=100, return_sequences=True))(x)
    x = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim, dropout=dropout)(x, x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(units=128, activation="relu")(x)
    return x


def build_cbanet(
    ahrs_shape: tuple = (20, 10),
    dvl_shape: tuple = (4, 3),
    num_heads: int = 4,
    key_dim: int = 100,
    dropout: float = 0.2,
    lr: float = 1e-3,
) -> Model:
    """Build the dual-branch Convolutional-Bidirectional Recurrent Attention Network (CBANet)."""
    ahrs_in = Input(shape=ahrs_shape, name="ahrs_10hz")
    dvl_in = Input(shape=dvl_shape, name="dvl_2hz")

    ahrs_feat = _sensor_branch(ahrs_in, num_heads=num_heads, key_dim=key_dim, dropout=dropout)
    dvl_feat = _sensor_branch(dvl_in, num_heads=num_heads, key_dim=key_dim, dropout=dropout)

    fused = layers.Concatenate(name="branch_fusion")([ahrs_feat, dvl_feat])
    head = layers.Dense(units=100, activation="relu", name="fc_100")(fused)
    out = layers.Dense(units=2, activation="linear", name="disp_ne")(head)

    model = Model(inputs=[ahrs_in, dvl_in], outputs=out, name="CBANet")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr, beta_1=0.9, beta_2=0.999),
        loss="mse",
    )
    return model


def standardize_splits(x_train: np.ndarray, x_val: np.ndarray):
    """Fit channel-wise Z-score parameters strictly on the training set."""
    mean = np.mean(x_train, axis=(0, 1), keepdims=True)
    std = np.std(x_train, axis=(0, 1), keepdims=True) + 1e-8
    return (x_train - mean) / std, (x_val - mean) / std, mean, std


def main(data_path: str = "cbanet_splits.npz", save_dir: str = "checkpoints", seed: int = 0):
    tf.keras.utils.set_random_seed(seed)
    model = build_cbanet()
    model.summary()

    if not os.path.exists(data_path):
        print(f"\n[Info] '{data_path}' not found (field-trial data are confidential).")
        print("[Info] Running synthetic forward-pass verification with dummy tensors...")
        dummy_ahrs = np.random.randn(16, 20, 10).astype(np.float32)
        dummy_dvl = np.random.randn(16, 4, 3).astype(np.float32)
        pred = model.predict([dummy_ahrs, dummy_dvl], verbose=0)
        print(f"[OK] Total parameters: {model.count_params():,} | Output shape: {pred.shape}")
        return

    data = np.load(data_path)
    ahrs_tr, ahrs_va = data["ahrs_train"], data["ahrs_val"]
    dvl_tr, dvl_va = data["dvl_train"], data["dvl_val"]
    y_tr, y_va = data["y_train"], data["y_val"]

    ahrs_tr, ahrs_va, ahrs_mean, ahrs_std = standardize_splits(ahrs_tr, ahrs_va)
    dvl_tr, dvl_va, dvl_mean, dvl_std = standardize_splits(dvl_tr, dvl_va)

    os.makedirs(save_dir, exist_ok=True)
    cb_list = [
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-5, verbose=1),
        callbacks.EarlyStopping(monitor="val_loss", patience=25, restore_best_weights=True, verbose=1),
    ]

    model.fit(
        [ahrs_tr, dvl_tr],
        y_tr,
        validation_data=([ahrs_va, dvl_va], y_va),
        batch_size=256,
        epochs=200,
        callbacks=cb_list,
        verbose=1,
    )

    # Validation residual bias & covariance calibration
    val_pred = model.predict([ahrs_va, dvl_va], verbose=0)
    val_res = val_pred - y_va
    val_bias = np.mean(val_res, axis=0)
    sigma_eps = np.cov((val_res - val_bias).T)

    model.save_weights(os.path.join(save_dir, f"cbanet_seed{seed}.weights.h5"))
    np.savez(
        os.path.join(save_dir, f"norm_and_calib_seed{seed}.npz"),
        ahrs_mean=ahrs_mean,
        ahrs_std=ahrs_std,
        dvl_mean=dvl_mean,
        dvl_std=dvl_std,
        val_bias=val_bias,
        sigma_eps=sigma_eps,
    )


if __name__ == "__main__":
    main()
