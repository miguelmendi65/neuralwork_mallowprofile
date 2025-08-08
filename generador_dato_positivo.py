#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generador de *dataset* **positivo** a partir de perfiles de rankings
almacenados en un único archivo ZIP con ficheros Parquet.

Metodología
----------
* Cada Parquet contiene observaciones de la forma::

      ranking : list[int]  # posiciones de las alternativas (0‑based)
      votes   : int        # número de votantes con ese ranking
      n_v     : int        # votantes totales del perfil
      profile_idx : int    # identificador del perfil (0‑999)
      norm_mallows : bool  # True si el ranking fue normalizado

* El script filtra `norm_mallows == False`, un subconjunto de `phi` de interés
  y tamaños `n_a` ≤ `n_a_max`. Además, conserva solamente `profile_idx`
  múltiplos de 10 para reducir el tamaño final.

* Para cada grupo `(phi, n_a, n_v, profile_idx)` se reconstruye la **matriz de
  dominancias** y se almacena su triángulo superior en un fichero Parquet por
  tamaño `n_a`, comprimido con Snappy.

Ejemplo de uso::

    $ python generador_datos_positivos.py \
        --zip-path profiles.zip \
        --out-dir dataset_pos \
        --phi 0.1 0.4 0.5 0.6 0.7 0.75 0.8 0.85 0.9 0.95 1.0
"""
from __future__ import annotations

import io
import os
import sys
import zipfile
from argparse import ArgumentParser
from pathlib import Path
from typing import Generator, Iterable, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# --------------------------------------------------------------------------- #
# Constantes y parámetros globales
# --------------------------------------------------------------------------- #

PROFILE_IDX_KEEP: set[int] = set(range(0, 1000, 5))
N_A_MAX_DEFAULT: int = 16
FLUSH_EVERY_DEFAULT: int = 1_000

# Ruta por defecto al ZIP y valores estándar de φ
ZIP_PATH_DEF: Path = Path(__file__).with_name("profiles.zip")
PHI_VALS_DEF: list[float] = [
    0.1, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0,
]

# --------------------------------------------------------------------------- #
# Funciones auxiliares
# --------------------------------------------------------------------------- #

def col_names_upper(n_a: int) -> list[str]:
    """Devuelve los nombres de columnas `c_ij` para la parte superior."""
    return [f"c_{i+1}{j+1}" for i in range(n_a) for j in range(i + 1, n_a)]


def upper_triangle_1d(M: np.ndarray) -> np.ndarray:
    """Extrae el triángulo superior (sin diagonal) como vector 1‑D."""
    return M[np.triu_indices(M.shape[0], k=1)].astype(int)


def rankings_to_outranking_matrix(rankings: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Convierte una matriz de rankings en la matriz de dominancias ponderada."""
    n_r, n_alt = rankings.shape
    pref = np.zeros((n_alt, n_alt), dtype=int)

    # Índice inverso: posición de cada alternativa en cada ranking
    idx = np.zeros((n_r, n_alt), dtype=int)
    for alt in range(n_alt):
        idx[:, alt] = np.where(rankings == alt)[1]

    for i in range(n_alt):
        for j in range(i + 1, n_alt):
            tie = ((idx[:, i] == idx[:, j]) * weights * 0.5).sum()
            pref[i, j] = ((idx[:, i] < idx[:, j]) * weights).sum() + tie
            pref[j, i] = ((idx[:, i] > idx[:, j]) * weights).sum() + tie

    return pref


def filtrar_filas(df: pd.DataFrame) -> pd.DataFrame:
    """Conserva únicamente las filas con `profile_idx` deseados."""
    return df[df["profile_idx"].isin(PROFILE_IDX_KEEP)]


def iter_parquet_tables(
    zip_path: str | Path,                      # Ruta al archivo ZIP que contiene los ficheros Parquet
    *,
    phi: float | None = None,                  # Valor de phi a filtrar (si se especifica)
    n_a: int | None = None,                    # Valor de n_a (número de alternativas) a filtrar (si se especifica)
    norm_mallows_val: bool = True,             # Valor esperado de la columna norm_mallows
    n_a_max: int = N_A_MAX_DEFAULT,            # Valor máximo de alternativas permitido
) -> Generator[Tuple[str, pd.DataFrame], None, None]:
    """Itera sobre los Parquet del ZIP que cumplen los filtros indicados."""

    # Asegura que phi y n_a están en tipo correcto (float/int) o None
    phi = None if phi is None else float(phi)
    n_a = None if n_a is None else int(n_a)

    # Abre el archivo ZIP que contiene todos los ficheros Parquet
    with zipfile.ZipFile(zip_path) as zf:

        # Itera sobre todos los nombres de archivo dentro del ZIP
        for member in zf.namelist():

            # Salta los archivos que no terminan en ".parquet"
            if not member.endswith(".parquet"):
                continue

            # Divide la ruta del archivo en partes para extraer phi y n_a
            parts = Path(member).parts

            # --- Filtrado por phi ----------------------------------------
            # Extrae el valor phi del nombre del archivo
            phi_val = next(float(p.split("=")[1]) for p in parts if p.startswith("phi="))

            # Si se especificó un phi y no coincide con el del archivo, se descarta
            if phi is not None and phi_val != phi:
                continue

            # --- Filtrado por n_a ----------------------------------------
            # Extrae el valor n_a del nombre del archivo
            n_val = next(int(p.split("=")[1]) for p in parts if p.startswith("n_a="))

            # Si supera el límite n_a_max o no coincide con el n_a requerido, se descarta
            if n_val > n_a_max or (n_a is not None and n_val != n_a):
                continue

            # --- Lectura del archivo Parquet -----------------------------
            # Abre el archivo Parquet directamente desde el ZIP y lo convierte en tabla Arrow
            with zf.open(member) as f:
                tbl = pq.read_table(io.BytesIO(f.read()))

            # Si la columna "norm_mallows" no está en el archivo, se descarta
            if "norm_mallows" not in tbl.column_names:
                continue

            # Extrae el valor de norm_mallows de la primera fila
            raw_flag = tbl.column("norm_mallows")[0].as_py()

            # Convierte norm_mallows a booleano, manejando tipos variados
            flag = bool(raw_flag) if isinstance(raw_flag, (bool, int, np.bool_)) else str(raw_flag).lower() == "true"

            # Si no coincide con el valor True, se descarta
            if flag != norm_mallows_val:
                continue

            # Si pasa todos los filtros, devuelve el nombre del archivo y su contenido como DataFrame
            yield member, tbl.to_pandas()



def detectar_n_a_vals(zip_path: str | Path) -> list[int]:
    """Detecta los valores de `n_a` presentes en el ZIP sin descomprimir."""
    with zipfile.ZipFile(zip_path) as zf:
        return sorted(
            {
                int(p.split("=")[1])
                for name in zf.namelist() if name.endswith(".parquet")
                for p in Path(name).parts if p.startswith("n_a=")
            }
        )


def es_ranking_valido(lst: list[int], n_a: int) -> bool:
    """Comprueba que la lista es un ranking válido 0..n_a‑1 sin repeticiones."""
    return len(lst) == n_a and len(set(lst)) == n_a and min(lst) == 0 and max(lst) == n_a - 1

# --------------------------------------------------------------------------- #
# Generador dataset
# --------------------------------------------------------------------------- #

def generar_dataset(
    zip_path: str | Path,                       # Ruta al ZIP con perfiles de entrada
    phi_vals: Iterable[float],                 # Lista de valores phi a conservar
    *,
    out_dir: str | Path = "dataset_pos",       # Directorio donde guardar los ficheros generados
    flush_every: int = FLUSH_EVERY_DEFAULT,    # Número de filas tras las cuales volcar a disco
    n_a_max: int = N_A_MAX_DEFAULT,            # Tamaño máximo de alternativas a procesar
) -> None:
    """Procesa el ZIP y genera los Parquet de salida."""

    os.makedirs(out_dir, exist_ok=True)  # Crea el directorio de salida si no existe

    n_a_vals = detectar_n_a_vals(zip_path)  # Detecta todos los tamaños n_a disponibles en el ZIP

    # Calcula el número total de archivos que se procesarán (para mostrar progreso)
    with zipfile.ZipFile(zip_path) as zf:
        total_parquets = sum(
            1
            for name in zf.namelist() if name.endswith(".parquet")
            and any(f"phi={phi}" in name for phi in map(str, phi_vals))
            and any(f"n_a={n}" in name for n in map(str, n_a_vals))
        )
    print(f"Se procesarán {total_parquets} ficheros Parquet…\n")

    processed, last_print = 0, -1  # Inicializa contadores de progreso

    for n_a in n_a_vals:  # Itera por cada tamaño de alternativa
        print(f"=== n_a = {n_a} ===")

        # Crea un buffer vacío para almacenar las filas antes de volcarlas
        buffer = pd.DataFrame(columns=["phi", "n_v", "profile_idx"] + col_names_upper(n_a))
        writer: pq.ParquetWriter | None = None  # Inicializa el escritor Parquet (aún no creado)

        for phi in phi_vals:  # Itera sobre los valores phi requeridos

            # Itera sobre los archivos que cumplen con los filtros
            for _, df in iter_parquet_tables(zip_path, phi=phi, n_a=n_a, norm_mallows_val=True, n_a_max=n_a_max):
                processed += 1
                percent = processed / total_parquets * 100  # Calcula el % procesado

                # Imprime el avance si ha cambiado al menos un entero
                if int(percent) != last_print:
                    print(f"{int(percent):3d}%  ({processed}/{total_parquets})")
                    last_print = int(percent)

                df = filtrar_filas(df)  # Filtra los perfiles deseados por profile_idx
                if df.empty:
                    continue  # Si no queda nada, salta

                # Agrupa por perfil (profile_idx) y número de votantes (n_v)
                for (n_v, pidx), group in df.groupby(["n_v", "profile_idx"]):
                    rankings_list = group["ranking"].tolist()

                    # Verifica que todos los rankings del grupo sean válidos
                    if not all(es_ranking_valido(r, n_a) for r in rankings_list):
                        continue

                    rankings = np.vstack(rankings_list).astype(int)  # Convierte a matriz NumPy
                    weights = group["votes"].to_numpy()             # Extrae los pesos

                    # Calcula la matriz de dominancias y extrae el triángulo superior
                    tri = upper_triangle_1d(rankings_to_outranking_matrix(rankings, weights))

                    # Crea una nueva fila con los metadatos y el vector plano
                    row = {"phi": phi, "n_v": int(n_v), "profile_idx": int(pidx)}
                    row.update(dict(zip(col_names_upper(n_a), tri)))
                    buffer.loc[len(buffer)] = row  # Añade la fila al buffer

                    # Si el buffer alcanza el tamaño especificado, lo vuelca a disco
                    if len(buffer) >= flush_every:
                        table = pa.Table.from_pandas(buffer, preserve_index=False)

                        # Si el escritor aún no ha sido creado, lo crea
                        if writer is None:
                            fname = Path(out_dir) / f"n_a={n_a}.parquet"
                            writer = pq.ParquetWriter(fname, table.schema, compression="snappy")

                        writer.write_table(table)  # Escribe el bloque al archivo Parquet
                        buffer.drop(buffer.index, inplace=True)  # Limpia el buffer

        # Después de procesar todos los phi: vuelca lo que quede en buffer
        if not buffer.empty:
            table = pa.Table.from_pandas(buffer, preserve_index=False)
            if writer is None:
                fname = Path(out_dir) / f"n_a={n_a}.parquet"
                writer = pq.ParquetWriter(fname, table.schema, compression="snappy")
            writer.write_table(table)

        if writer is not None:
            writer.close()  # Cierra el archivo Parquet

    print("COMPLETADO!")  # Fin del proceso

# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parse_args() -> ArgumentParser:
    parser = ArgumentParser(description="Genera un dataset de perfiles positivos.")
    parser.add_argument(
        "--zip-path",
        default=str(ZIP_PATH_DEF),
        help="Ruta al archivo ZIP con Parquet (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--out-dir",
        default="dataset_pos",
        help="Directorio de salida (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--phi",
        dest="phi_vals",
        type=float,
        nargs="+",
        default=PHI_VALS_DEF,
        help="Valores de φ a conservar (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--flush-every",
        type=int,
        default=FLUSH_EVERY_DEFAULT,
        help="Volcar a disco cada N filas (por defecto: %(default)s).",
    )
    parser.add_argument(
        "--n-a-max",
        type=int,
        default=N_A_MAX_DEFAULT,
        help="Tamaño máximo de alternativas a procesar (por defecto: %(default)s).",
    )
    return parser

if __name__ == "__main__":
    args = _parse_args().parse_args()

    zip_path = Path(args.zip_path)
    if not zip_path.exists():
        print(f"[ERROR] El archivo ZIP '{zip_path}' no existe.", file=sys.stderr)
        sys.exit(1)

    generar_dataset(
        zip_path,
        args.phi_vals,
        out_dir=args.out_dir,
        flush_every=args.flush_every,
        n_a_max=args.n_a_max,
    )