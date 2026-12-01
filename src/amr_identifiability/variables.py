"""Which columns of a data table are fully observed, partially observed or mostly missing, overall
and within groups (for example per site). For any table, not only ARMD:

    amr-mdag observed data.csv [--by site] [--missing-values "" NA unknown]

    from amr_identifiability.variables import classify_columns
    t = classify_columns(df, by="site")

Roles, from the share of missing values in a group:

    fully observed            no missing value
    nearly complete           at most `drop_share` (default 1%) missing: drop those rows (a stated
                              restriction) or treat the variable as partially observed
    partially observed        otherwise: the m-graph needs an indicator R_X for it
    mostly missing            more than `latent_share` (default 50%) missing: treat as latent or leave out

Nothing is filled in: a value is missing when the cell is empty or holds one of `missing_values`.
"""

from __future__ import annotations

from typing import Iterable, Sequence

ROLES = ("fully observed", "nearly complete", "partially observed", "mostly missing")
SHORT = {"fully observed": "full", "nearly complete": "nearly", "partially observed": "PARTIAL", "mostly missing": "MOSTLY MISSING"}


def role(share: float, drop_share: float = 0.01, latent_share: float = 0.5) -> str:
    if share == 0:
        return "fully observed"
    if share > latent_share:
        return "mostly missing"
    if share <= drop_share:
        return "nearly complete"
    return "partially observed"


def read_table(path, missing_values: Iterable[str] = ("",)):
    import pandas as pd

    path = str(path)
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, sep="\t" if path.endswith((".tsv", ".tab")) else ",", dtype=str, keep_default_na=False)
    mv = set(missing_values)
    return df.apply(lambda c: c.where(~c.astype(str).str.strip().isin(mv)) if c.dtype == object else c)


def classify_columns(df, by: str | None = None, columns: Sequence[str] | None = None,
                     drop_share: float = 0.01, latent_share: float = 0.5):
    """One row per column (and group): rows, missing, share missing, role."""
    import pandas as pd

    cols = [c for c in (columns or df.columns) if c != by]
    groups = [("all", df)] if by is None else [("all", df)] + [(str(k), g) for k, g in df.groupby(by, dropna=False)]
    rows = []
    for c in cols:
        for name, g in groups:
            n, miss = len(g), int(g[c].isna().sum())
            share = miss / n if n else 0.0
            rows.append({"variable": c, "group": name, "rows": n, "missing": miss, "share_missing": share,
                         "role": role(share, drop_share, latent_share)})
    return pd.DataFrame(rows)


def text_table(t, small_cell: int = 11) -> str:
    """Variables as rows, groups as columns: the role and the share missing."""
    groups = list(dict.fromkeys(t["group"]))
    head = ["Variable", *groups]
    lines = []
    for v, g in t.groupby("variable", sort=False):
        cells = [v]
        for name in groups:
            r = g[g["group"] == name]
            if not len(r):
                cells.append("-")
                continue
            r = r.iloc[0]
            m = r["missing"]
            amount = f"<{small_cell}" if 0 < m < small_cell else (f"{r['share_missing']:.2%}" if r["share_missing"] < 0.01 else f"{r['share_missing']:.1%}") if m else "0"
            cells.append(f"{SHORT[r['role']]} ({amount})")
        lines.append(cells)
    width = [max(len(str(x)) for x in col) for col in zip(head, *lines)]
    fmt = lambda row: "  ".join(str(x).ljust(w) for x, w in zip(row, width))  # noqa: E731
    out = [fmt(head), fmt(["-" * w for w in width])] + [fmt(r) for r in lines]
    summary = []
    for name in groups:
        sub = t[t["group"] == name]
        part = ", ".join(sub[sub["role"].isin(["partially observed", "nearly complete"])]["variable"]) or "none"
        mostly = ", ".join(sub[sub["role"] == "mostly missing"]["variable"]) or "none"
        full = ", ".join(sub[sub["role"] == "fully observed"]["variable"]) or "none"
        summary += [f"{name}:", f"  fully observed:      {full}", f"  partially observed:  {part}", f"  mostly missing:      {mostly}"]
    return "\n".join(out + [""] + summary)


def discretise(df, spec, labels: str = "range"):
    """Discretise numeric columns for the discrete estimators, leaving every missing value missing.

    spec maps a column to a number of quantile bins (an int) or to a list of cut points: the bins
    are [c0, c1), [c1, c2), ..., with -inf and +inf added at the ends. With labels="range" each
    value becomes a readable label such as "[45, 65)"; with labels="code" it becomes 0..k-1.
    Quantile cuts are computed from the recorded values only. Returns (new table, cuts used).

        df2, cuts = discretise(df, {"AGE": [18, 45, 65], "INCOME": 4})
    """
    import numpy as np
    import pandas as pd

    out = df.copy()
    used = {}
    for col, how in spec.items():
        x = pd.to_numeric(df[col], errors="coerce")
        if (x.isna() & df[col].notna()).any():
            raise ValueError(f"{col} has non-numeric values; discretise numeric columns only")
        rec = x.dropna()
        if isinstance(how, (int, np.integer)):
            cuts = sorted(set(np.quantile(rec, np.linspace(0, 1, int(how) + 1))[1:-1].tolist()))
        else:
            cuts = sorted(float(c) for c in how)
        edges = [-np.inf, *cuts, np.inf]
        code = pd.cut(x, edges, right=False, labels=False)          # NaN stays NaN
        if labels == "code":
            out[col] = code
        else:
            fmt = lambda v: "-inf" if v == -np.inf else "inf" if v == np.inf else f"{v:g}"   # noqa: E731
            names = [f"[{fmt(a)}, {fmt(b)})" for a, b in zip(edges[:-1], edges[1:])]
            out[col] = code.map(lambda k: names[int(k)] if pd.notna(k) else np.nan)
        used[col] = cuts
    return out, used
