"""Test helper: rows drawn from a random model, as the data check and the pipeline read them."""

import numpy as np
import pandas as pd

from mgraph_explorer.simulation.models import RandomModel


def sample(model: RandomModel, n: int, seed: int = 0):
    """n independent rows from the model: fully observed variables, indicators and proxies."""
    rng = np.random.default_rng(seed)
    p = model.joint()
    states = model._states()[rng.choice(len(p), size=n, p=p / p.sum())]
    g = model.graph
    col = {v: states[:, model._index[v]] for v in model.nodes}
    data = {v: col[v] for v in sorted(g.fully_observed | g.indicators)}
    for v in sorted(g.partially_observed):
        data[v + "_star"] = np.where(col["R_" + v] == 0, col[v], np.nan)
    out = pd.DataFrame(data)
    out["anon_id"] = np.arange(n)
    return out
