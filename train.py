# train.py
"""
Entrenamiento de modelo Mallows NN con parámetros por defecto.

Uso directo (VS Code Play):
    python train.py

Opciones (si se desea, no obligatorio):
    --data-path PATH         Ruta al Parquet (por defecto: data/dataset_all_n16.parquet)
    --output-dir DIR         Directorio salida (por defecto: artifacts)
    --epochs N               Épocas (por defecto: 100)
    --batch-size N           Tamaño de batch (por defecto: 128)
    --learning-rate FLOAT    Learning rate (por defecto: 1e-3)
"""
import os
import random
import gc
import argparse

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, regularizers
from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

# Semilla reproducible
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)
gc.collect()

# Valores por defecto
DEFAULT_DATA_PATH = os.path.join("dataset_all_n16.parquet")
DEFAULT_OUTPUT_DIR = "artifacts"
DEFAULT_EPOCHS     = 100
DEFAULT_BATCH_SIZE = 128
DEFAULT_LR         = 1e-3

def parse_args():
    parser = argparse.ArgumentParser(
        description="Entrena el modelo Mallows NN y almacena los artefactos"
    )
    parser.add_argument("--data-path", type=str,
                        default=DEFAULT_DATA_PATH,
                        help=f"Ruta al Parquet (por defecto: {DEFAULT_DATA_PATH})")
    parser.add_argument("--output-dir", type=str,
                        default=DEFAULT_OUTPUT_DIR,
                        help=f"Directorio de salida (por defecto: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--epochs", type=int,
                        default=DEFAULT_EPOCHS,
                        help=f"Épocas (por defecto: {DEFAULT_EPOCHS})")
    parser.add_argument("--batch-size", type=int,
                        default=DEFAULT_BATCH_SIZE,
                        help=f"Tamaño de batch (por defecto: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--learning-rate", type=float,
                        default=DEFAULT_LR,
                        help=f"Learning rate (por defecto: {DEFAULT_LR})")
    return parser.parse_args()

class MaskedStandardScaler:
    """StandardScaler que ignora valores -1 en fit y los deja sin cambio en transform."""
    def fit(self, X):
        X = np.asarray(X, np.float32)
        mask = X != -1
        X_nan = X.copy(); X_nan[~mask] = np.nan
        self.mean_ = np.nanmean(X_nan, axis=0, keepdims=True)
        self.scale_ = np.nanstd(X_nan, axis=0, keepdims=True)
        self.scale_[self.scale_ == 0] = 1.0
        return self
    def transform(self, X):
        X = np.asarray(X, np.float32).copy()
        mask = X != -1
        Xs = (X - self.mean_) / self.scale_
        Xs[~mask] = -1
        return Xs
    def fit_transform(self, X):
        return self.fit(X).transform(X)


def build_model(emb_dim=4, l2=1e-4, drop=0.3):
    """Construye y devuelve el modelo Keras."""
    na_inp = layers.Input(shape=(1,), dtype="int32", name="n_a_cat")
    na_emb = layers.Embedding(input_dim=17, output_dim=emb_dim)(na_inp)
    na_vec = layers.Flatten()(na_emb)

    cont_inp = layers.Input(shape=(121,), name="cont_inp")
    x = layers.Concatenate()([na_vec, cont_inp])
    for units in (256, 128, 64):
        x = layers.Dense(units, activation="relu",
                         kernel_regularizer=regularizers.l2(l2))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(drop)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model({"n_a_cat": na_inp, "cont_inp": cont_inp}, out)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1) Carga de datos
    df = pd.read_parquet(args.data_path, engine="pyarrow")

    # 2) Balanceo 1:1 estratificado por n_a
    raw_counts = df.groupby(["n_a", "y"]).size().unstack(fill_value=0)
    missing = raw_counts[(raw_counts[0] == 0) | (raw_counts[1] == 0)]
    if not missing.empty:
        raise ValueError(f"Clases faltantes en n_a: {missing}")
    balanced = []
    for na, grp in df.groupby("n_a", sort=True):
        neg = grp[grp["y"] == 0]
        pos = grp[grp["y"] == 1]
        pos_sampled = pos.sample(n=len(neg), random_state=SEED, replace=False)
        balanced.append(pd.concat([neg, pos_sampled], ignore_index=True))
    df_bal = pd.concat(balanced, ignore_index=True).sample(frac=1, random_state=SEED)

    # 3) Split 80/20 estratificado
    strat = df_bal["n_a"].astype(str) + "_" + df_bal["y"].astype(str)
    tr_idx, te_idx = train_test_split(df_bal.index, test_size=0.2,
                                      stratify=strat, random_state=SEED)
    df_train = df_bal.loc[tr_idx].reset_index(drop=True)
    df_test  = df_bal.loc[te_idx].reset_index(drop=True)

    # 4) Escalado
    c_cols = [c for c in df.columns if c.startswith("c_")]
    nv_scaler = StandardScaler()
    c_scaler  = MaskedStandardScaler()

    X_nv_tr = nv_scaler.fit_transform(df_train[["n_v"]])
    X_nv_te = nv_scaler.transform(df_test[["n_v"]])
    X_c_tr  = c_scaler.fit_transform(df_train[c_cols].values)
    X_c_te  = c_scaler.transform(df_test[c_cols].values)

    X_cont_tr = np.hstack([X_nv_tr, X_c_tr]).astype(np.float32)
    X_cont_te = np.hstack([X_nv_te, X_c_te]).astype(np.float32)
    n_a_tr = (df_train["n_a"].values.astype(np.int32) - 3).reshape(-1,1)
    n_a_te = (df_test["n_a"].values.astype(np.int32) - 3).reshape(-1,1)
    y_tr   = df_train["y"].astype(np.int8).values
    y_te   = df_test["y"].astype(np.int8).values

    # 5) Guardado splits y scalers
    np.save(os.path.join(args.output_dir, "X_cont_train.npy"), X_cont_tr)
    np.save(os.path.join(args.output_dir, "X_cont_test.npy"),  X_cont_te)
    np.save(os.path.join(args.output_dir, "n_a_train_cat.npy"), n_a_tr)
    np.save(os.path.join(args.output_dir, "n_a_test_cat.npy"),  n_a_te)
    np.save(os.path.join(args.output_dir, "y_train.npy"),        y_tr)
    np.save(os.path.join(args.output_dir, "y_test.npy"),         y_te)
    np.save(os.path.join(args.output_dir, "dist_test.npy"),      df_test["dist"].values)
    joblib.dump({"nv_scaler": nv_scaler, "c_scaler": c_scaler, "na_offset": 3},
                os.path.join(args.output_dir, "scalers.pkl"))

    # 6) Entrenamiento
    model = build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(args.learning_rate),
                  loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    cb_early = callbacks.EarlyStopping(monitor="val_auc", patience=12,
                                       mode="max", restore_best_weights=True,
                                       min_delta=1e-4)
    cb_lr    = callbacks.ReduceLROnPlateau(monitor="val_auc", factor=0.5,
                                           patience=4, mode="max",
                                           min_delta=1e-4, min_lr=1e-6,
                                           verbose=1)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED)
    tr_i, val_i = next(sss.split(X_cont_tr, y_tr))
    train_in = {"n_a_cat": n_a_tr[tr_i], "cont_inp": X_cont_tr[tr_i]}
    val_inp   = ({"n_a_cat": n_a_tr[val_i], "cont_inp": X_cont_tr[val_i]},
                 y_tr[val_i])
    history = model.fit(train_in, y_tr[tr_i], validation_data=val_inp,
                        epochs=args.epochs, batch_size=args.batch_size,
                        callbacks=[cb_early, cb_lr], verbose=2)

    # 7) Guardado modelo
    model.save(os.path.join(args.output_dir, "mallows_nn.h5"))
    print(f"Entrenamiento completado. Artefactos en {args.output_dir}")

if __name__ == '__main__':
    main()