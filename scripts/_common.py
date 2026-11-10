import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def to_portable_records(df):
    """DataFrame -> structured array TANPA dtype object.

    Kolom teks disimpan sebagai unicode lebar tetap ('<U{n}'), bukan object.
    Array object disimpan numpy sebagai pickle yang merujuk modul internal
    numpy (mis. `numpy.rec` di numpy 2.x) sehingga TIDAK bisa dibaca versi
    numpy lain. Dengan dtype tetap, np.load(..., allow_pickle=False) cukup.
    """
    import numpy as np

    dtypes = {c: f"<U{max(1, int(df[c].astype(str).str.len().max()))}"
              for c in df.columns if df[c].dtype == object}
    return df.astype({c: str for c in dtypes}).to_records(index=False, column_dtypes=dtypes)


def portable_names(names):
    import numpy as np

    return np.array([str(n) for n in names], dtype=f"<U{max(len(str(n)) for n in names)}")
