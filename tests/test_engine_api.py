import shutil

import pytest

from amr_identifiability import build_model
from amr_identifiability.engine import classify, effect, recover

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def test_recover_on_the_amr_models():
    z = "A, B, C, G, H, N, S, T, W"
    r = recover(build_model("M1", 1), ["Yk"], given=z.split(", "))
    assert r["recoverable"] is True and r["method"] == "Theorem 1"
    assert r["text"] == f"Σ_{{Yj}} P(Yk* | {z}, Yj*, R_Yj = 0, R_Yk = 0) P(Yj* | {z}, R_Yj = 0)"
    assert r["latex"].startswith("\\sum_{yj}")
    assert recover(build_model("M2", 1), ["Yk"])["method"] == "Theorem 3"
    assert recover(build_model("M3", 1), ["Yk"])["recoverable"] is False


def test_classify_and_effect_from_text():
    assert classify(build_model("M1"))["mechanism"] == "MNAR"
    e = effect("dag { Z -> X  Z -> Y  X -> Y }", ["X"], ["Y"])
    assert e["identifiable"] and e["adjustment"]["minimal"] == [["Z"]]
    with pytest.raises(ValueError):
        recover(build_model("M1", 1), ["nope"])


def test_layers_reads_graph_text_with_mgraph_conventions():
    """Regression: graph text was parsed without the R_X convention, so layers() saw no missingness."""
    from amr_identifiability.adapters import as_mgraph
    from amr_identifiability.engine import layers

    G = "dag { W -> X; W -> Y; X -> Y; W -> R_X; X -> R_Y }"
    a, b = layers(G, "Y"), layers(as_mgraph(G), "Y")
    assert "No variable is partially observed" not in a["mechanism"]["text"]
    assert a["mechanism"]["text"] == b["mechanism"]["text"]
    assert a["rfactorisation"]["found"] is True and a["sequential"]["found"] is True
