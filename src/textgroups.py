"""
textgroups.py: penanda per baris yang dipakai analisis sensitivitas (Subbab 3.3 butir 9 dan 3.11).

  - Kelompok panjang teks dari jumlah kata teks bersih: 1 kata, 2 sampai 3 kata, 4 sampai 10 kata,
    lebih dari 10 kata. Hanya untuk pelaporan; tidak ada baris yang dibuang karena panjangnya.
  - Penanda baris konflik: teks bersih yang muncul dengan lebih dari satu rating. Karena pembagian
    data berkelompok menurut teks, seluruh baris satu grup konflik selalu berada pada partisi yang
    sama, sehingga penanda yang dihitung di dalam satu data uji fold sama dengan penanda korpus.
"""

import numpy as np
import pandas as pd

from src import config


def word_count(texts):
    return pd.Series(texts).astype(str).str.split().apply(len).values


def length_group(texts):
    wc = word_count(texts)
    out = np.empty(len(wc), dtype=object)
    for name, lo, hi in config.LENGTH_GROUPS:
        out[(wc >= lo) & (wc <= hi)] = name
    return out


def length_group_order():
    return [g[0] for g in config.LENGTH_GROUPS]


def conflict_flag(texts, ratings):
    df = pd.DataFrame({"t": pd.Series(texts).astype(str).values, "r": np.asarray(ratings)})
    n_rating = df.groupby("t")["r"].transform("nunique")
    return (n_rating > 1).values
