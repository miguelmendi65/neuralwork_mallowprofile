#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unión de datasets POS y NEG en un único Parquet, manteniendo:

    PK = (n_a, phi, n_v, profile_idx)   +   dist

Para los positivos: dist = 0.
Al lanzar el script sin argumentos (pulsar ▶ en VS Code) tomará los
directorios `dataset_pos/` y `dataset_neg/` en la carpeta actual y
creará `dataset_n16_PK.parquet`.

Si quieres otra ruta, pasa las flags correspondientes:
    python union_dataset.py --pos-dir datos/pos --neg-dir datos/neg
"""
from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd

# ── Constantes ────────────────────────────────────────────────────────────
MAX_N_A_DEFAULT = 16  # máximo n_a admitido

# ── Helpers ───────────────────────────────────────────────────────────────
def col_names_upper(n_a: int) -> List[str]:
    """Genera los nombres c_ij (i < j) para el triángulo superior."""
    return [f"c_{i+1}{j+1}" for i in range(n_a) for j in range(i + 1, n_a)]

def cargar_y_normalizar(folder: Path, y_label: int, *, n_a_max: int) -> List[pd.DataFrame]:
    """Carga los Parquet de `folder`, normaliza y devuelve una lista de DataFrames."""
    dfs: List[pd.DataFrame] = []
    tri_cols_max = col_names_upper(n_a_max)

    base_cols = ["n_a", "phi", "n_v", "profile_idx", "dist", *tri_cols_max]

    for file in sorted(folder.glob("n_a=*.parquet")):
        n_a = int(file.stem.split("=")[1])
        if n_a > n_a_max:
            continue

        df = pd.read_parquet(file, engine="pyarrow")

        # Columnas mínimas obligatorias
        tri_cols_na = col_names_upper(n_a)
        keep_cols = ["phi", "n_v", "profile_idx", *tri_cols_na]
        if "dist" in df.columns:        # solo NEG la trae
            keep_cols.insert(0, "dist")

        df = df[keep_cols].copy()

        # dist → 0 para POS; NaN si falta en NEG
        df["dist"] = 0.0 if y_label == 1 else df.get("dist", np.nan)

        # Metadatos y etiqueta
        df["n_a"] = int(n_a)
        df["y"] = y_label

        # Asegura enteros
        df["n_v"] = df["n_v"].astype(int)
        df["profile_idx"] = df["profile_idx"].astype(int)

        # src_id: clave legible sin comas
        df["src_id"] = (
            df["n_a"].astype(str) + "_" +
            df["phi"].map(lambda x: format(float(x), ".6g")) + "_" +
            df["n_v"].astype(str) + "_" +
            df["profile_idx"].astype(str)
        )

        # Completa triángulo faltante con -1
        for col in tri_cols_max:
            if col not in df.columns:
                df[col] = -1

        # Orden de columnas final
        df = df[base_cols + ["y", "src_id"]]
        dfs.append(df)

    return dfs

# ── Unión principal ───────────────────────────────────────────────────────
def unir_datasets(
    pos_dir: Path = Path("dataset_pos"),
    neg_dir: Path = Path("dataset_neg"),
    out_file: Path = Path("dataset_n16_PK.parquet"),
    *,
    n_a_max: int = MAX_N_A_DEFAULT,
) -> None:
    """Une POS + NEG, normaliza y guarda Parquet."""
    pos_dfs = cargar_y_normalizar(pos_dir, 1, n_a_max=n_a_max)
    neg_dfs = cargar_y_normalizar(neg_dir, 0, n_a_max=n_a_max)

    full_df = pd.concat(pos_dfs + neg_dfs, ignore_index=True)

    # Refuerza dtypes
    for col in ("n_a", "n_v", "profile_idx"):
        full_df[col] = full_df[col].astype(int)

    full_df.to_parquet(out_file, compression="snappy", index=False)
    print(f"[OK] Parquet guardado en {out_file}")
    print("Shape :", full_df.shape)

# ── CLI opcional ──────────────────────────────────────────────────────────
def _parse_args() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Une datasets POS y NEG conservando la PK completa."
    )
    p.add_argument("--pos-dir", type=Path, default=Path("dataset_pos"))
    p.add_argument("--neg-dir", type=Path, default=Path("dataset_neg"))
    p.add_argument("--out-file", type=Path, default=Path("dataset_n16_PK.parquet"))
    p.add_argument("--n-a-max", type=int, default=MAX_N_A_DEFAULT)
    return p

if __name__ == "__main__":
    # Si VS Code lanza sin args → usa todos los valores por defecto
    args = _parse_args().parse_args(sys.argv[1:])

    try:
        unir_datasets(
            pos_dir=args.pos_dir,
            neg_dir=args.neg_dir,
            out_file=args.out_file,
            n_a_max=args.n_a_max,
        )
    except Exception as exc:
        sys.exit(f"[ERROR] {exc}")
