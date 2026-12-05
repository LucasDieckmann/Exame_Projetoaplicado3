from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
COLUMNS = [
    "NU_ANO",
    "TP_SEXO",
    "TP_COR_RACA",
    "TP_ESCOLA",
    "SG_UF_PROVA",
    "Q006",
    "NU_NOTA_LC",
    "NU_NOTA_CH",
    "NU_NOTA_CN",
    "NU_NOTA_MT",
    "NU_NOTA_REDACAO",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Cria uma amostra compacta para publicar o Radar ENEM.")
    parser.add_argument("--source", type=Path, default=ROOT / "CSV" / "MICRODADOS_ENEM_2023.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "CSV" / "RADAR_ENEM_2023_AMOSTRA.csv.gz")
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("--size deve ser maior que zero")

    rng = np.random.default_rng(args.seed)
    sample = pd.DataFrame(columns=COLUMNS)
    rows_seen = 0

    for chunk in pd.read_csv(
        args.source,
        sep=";",
        encoding="latin1",
        usecols=COLUMNS,
        chunksize=100_000,
        low_memory=False,
    ):
        new_size = min(args.size, len(sample) + len(chunk))
        take_from_chunk = int(rng.hypergeometric(len(chunk), rows_seen, new_size))
        keep_from_sample = new_size - take_from_chunk

        old_rows = sample.sample(
            n=keep_from_sample,
            random_state=int(rng.integers(0, 2**32)),
        ) if keep_from_sample else sample.iloc[0:0]
        new_rows = chunk.sample(
            n=take_from_chunk,
            random_state=int(rng.integers(0, 2**32)),
        ) if take_from_chunk else chunk.iloc[0:0]
        sample = pd.concat([old_rows, new_rows], ignore_index=True)
        rows_seen += len(chunk)

    if sample.empty:
        raise ValueError(f"Nenhum registro foi lido de {args.source}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.output, index=False, compression="gzip", encoding="utf-8")
    print(f"Amostra salva: {args.output} ({len(sample):,} de {rows_seen:,} registros)")


if __name__ == "__main__":
    main()
