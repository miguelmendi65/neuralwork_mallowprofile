#!/usr/bin/env python3
"""Genera un *dataset* **negativo** equilibrado a partir de un directorio de
perfiles **positivos** almacenados en formato Parquet, añadiendo la distancia
(euclídea) entre cada perfil negativo y su positivo de origen.

Cada perfil positivo representa una matriz de preferencia que **cumple** la
condición de aditividad‑transitividad:
    c_{j,k} > c_{i,k} + c_{j,i}
para todo trío de alternativas (i, j, k).

Por cada perfil positivo el script sintetiza **uno** negativo que **viola** al
menos una de dichas desigualdades, manteniendo:
* c_{ii} = 0 (diagonal nula)
* c_{ij} + c_{ji} = n_v (equilibrio de votos)
* Sin duplicar matrices ya generadas.

Además, se calcula la distancia euclídea entre los vectores triangulares del
perfil positivo (`x`) y del negativo generado (`y`):

    dist = sqrt(sum((x_i - y_i)^2))

Esta métrica se almacena en una nueva columna «``dist``» para que pueda
utilizarse como *feature* en el entrenamiento del modelo.

El resultado se escribe incrementalmente en un archivo Parquet comprimido
(Snappy) por cada valor de ``n_a``.

Ejemplo de uso::

    python generador_dato_negativo.py --pos_dir dataset_pos --out_dir dataset_neg
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Funciones de utilidad generales
# ---------------------------------------------------------------------------

def col_names_upper(n_a: int) -> List[str]:
    """Devuelve los nombres de las columnas para la parte triangular superior."""
    return [f"c_{i + 1}{j + 1}" for i in range(n_a) for j in range(i + 1, n_a)]


def upper_to_full(tri: np.ndarray, n_a: int, n_v: int) -> np.ndarray:
    """Convierte el vector triangular en la matriz completa equilibrando votos."""
    M = np.zeros((n_a, n_a), dtype=int)
    p = 0
    for i in range(n_a):
        for j in range(i + 1, n_a):
            v = int(tri[p]); p += 1
            M[i, j] = v
            M[j, i] = n_v - v
    return M


def full_to_upper(M: np.ndarray) -> np.ndarray:
    """Extrae la parte superior de una matriz cuadrada en forma de vector."""
    n_a = M.shape[0]
    return np.array([M[i, j] for i in range(n_a) for j in range(i + 1, n_a)], dtype=int)

# ---------------------------------------------------------------------------
# Generación de perfiles negativos
# ---------------------------------------------------------------------------

def mutar_a_no_perfil(M: np.ndarray, n_v: int, max_intentos: int = 100) -> Optional[np.ndarray]:
    """Perturba la matriz *M* para violar al menos una desigualdad clave."""
    n_a = M.shape[0]
    for _ in range(max_intentos):
        i, j, k = sorted(random.sample(range(n_a), 3))
        t = M[i, k] + M[j, i]
        if t >= n_v:
            continue
        M2 = M.copy()
        nuevo = random.randint(t + 1, n_v)
        M2[j, k] = nuevo
        M2[k, j] = n_v - nuevo
        return M2
    return None


def generar_dataset_neg(
    pos_dir: str | Path = "dataset_pos",
    out_dir: str | Path = "dataset_neg",
    flush_every: int = 1_000,
    max_intentos: int = 1_000,
    seed: int = 123,
) -> None:
    """Genera perfiles negativos con distancia euclídea al positivo."""
    random.seed(seed)

    pos_dir = Path(pos_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Detecta los tamaños n_a disponibles
    n_a_vals = sorted(int(p.stem.split("=")[1]) for p in pos_dir.glob("n_a=*.parquet"))
    print("n_a encontrados:", n_a_vals)

    for n_a in n_a_vals:
        print(f"\n=== Negativos para n_a={n_a} ===")

        cols = ["phi", "n_v", "profile_idx", "dist"] + col_names_upper(n_a)
        buffer = pd.DataFrame(columns=cols)
        writer: Optional[pq.ParquetWriter] = None
        seen_set: set[tuple[int, ...]] = set()
        skips = 0

        for file in pos_dir.glob(f"n_a={n_a}.parquet"):
            pf = pq.ParquetFile(file)
            for batch in pf.iter_batches(batch_size=10_000):
                pos_chunk = batch.to_pandas()

                for _, row in pos_chunk.iterrows():
                    n_v = int(row["n_v"])
                    tri_pos = row.iloc[3:].to_numpy(dtype=int)
                    Mpos = upper_to_full(tri_pos, n_a, n_v)

                    Mneg: Optional[np.ndarray] = None
                    tri_neg: Optional[tuple[int, ...]] = None
                    for _ in range(max_intentos):
                        cand = mutar_a_no_perfil(Mpos, n_v)
                        if cand is None:
                            break
                        tri_cand = tuple(full_to_upper(cand))
                        if tri_cand not in seen_set:
                            Mneg = cand
                            tri_neg = tri_cand
                            break

                    if Mneg is None or tri_neg is None:
                        skips += 1
                        continue

                    seen_set.add(tri_neg)

                    dist = float(np.linalg.norm(tri_pos - np.array(tri_neg, dtype=int)))

                    # Construye la fila completa
                    row_dict = {
                        "phi": row["phi"],
                        "n_v": row["n_v"],
                        "profile_idx": row["profile_idx"],
                        "dist": dist,
                    }
                    row_dict.update({c: v for c, v in zip(col_names_upper(n_a), tri_neg)})
                    buffer.loc[len(buffer)] = row_dict

                    if len(buffer) >= flush_every:
                        table = pa.Table.from_pandas(buffer, preserve_index=False)
                        if writer is None:
                            fname = out_dir / f"n_a={n_a}.parquet"
                            writer = pq.ParquetWriter(fname, table.schema, compression="snappy")
                        writer.write_table(table)
                        buffer.drop(buffer.index, inplace=True)

        if not buffer.empty:
            table = pa.Table.from_pandas(buffer, preserve_index=False)
            if writer is None:
                fname = out_dir / f"n_a={n_a}.parquet"
                writer = pq.ParquetWriter(fname, table.schema, compression="snappy")
            writer.write_table(table)

        if writer is not None:
            writer.close()

        print(f"   → Completado n_a={n_a}. Perfiles omitidos: {skips}")

    print("COMPLETADO!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Genera perfiles negativos a partir de positivos en Parquet, con distancia euclídea.")
    parser.add_argument("--pos_dir", default="dataset_pos", help="Directorio con perfiles positivos (Parquet).")
    parser.add_argument("--out_dir", default="dataset_neg", help="Directorio de salida para perfiles negativos.")
    parser.add_argument("--flush_every", type=int, default=1000, help="Número de registros en buffer antes de volcar.")
    parser.add_argument("--max_intentos", type=int, default=1000, help="Intentos para mutar cada perfil positivo.")
    parser.add_argument("--seed", type=int, default=123, help="Semilla para el generador aleatorio.")

    args = parser.parse_args()

    generar_dataset_neg(
        pos_dir=args.pos_dir,
        out_dir=args.out_dir,
        flush_every=args.flush_every,
        max_intentos=args.max_intentos,
        seed=args.seed,
    )
