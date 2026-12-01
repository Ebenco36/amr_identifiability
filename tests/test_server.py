"""The local server: security checks, tables, and a whole check through the API."""

import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from amr_identifiability.dagitty import parse_dagitty
from amr_identifiability.dagitty_bridge import dagitty_available
from amr_identifiability.simulate import RandomModel
from amr_identifiability.viz.payload import model_payload

from test_data_check import sample

pd = pytest.importorskip("pandas")
GRAPH = "dag { A -> Y  A -> W  W -> R_Y  S -> R_Y  S -> W  Y -> Y_star  R_Y -> Y_star  A -> X  X -> X_star  R_X -> X_star  W -> R_X  X -> R_Y }"


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    from amr_identifiability.server import serve

    g = parse_dagitty(GRAPH)
    data = sample(RandomModel(g, seed=1), 3000, seed=2)
    data["anon_id"] = np.arange(3000) // 2
    data["site"] = np.where(np.arange(3000) % 3 == 0, "North", "South")
    path = tmp_path_factory.mktemp("srv") / "t.csv"
    data.to_csv(path, index=False)
    ready = threading.Event()
    threading.Thread(target=serve, args=({"demo": path},), kwargs={"port": 0, "ready": ready}, daemon=True).start()
    assert ready.wait(30)
    yield ready, g
    ready.httpd.shutdown()


def call(ready, path, body=None, token=True, host=None):
    req = urllib.request.Request(f"http://127.0.0.1:{ready.port}{path}", method="POST" if body is not None else "GET",
                                 data=None if body is None else json.dumps(body).encode())
    if token:
        req.add_header("X-MG-Token", ready.token)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    if host:
        req.add_header("Host", host)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def test_requests_without_the_token_or_from_another_host_are_refused(server):
    ready, _ = server
    with pytest.raises(urllib.error.HTTPError) as e:
        call(ready, "/api/status", token=False)
    assert e.value.code == 401
    with pytest.raises(urllib.error.HTTPError) as e:
        call(ready, "/api/status", host="evil.example:80")
    assert e.value.code == 403


def test_page_carries_the_token_and_tables_are_summarised_not_sent(server):
    ready, _ = server
    with urllib.request.urlopen(f"http://127.0.0.1:{ready.port}/", timeout=30) as r:
        assert ready.token in r.read().decode()
    t = call(ready, "/api/tables/demo")
    assert t["rows"] == 3000 and {c["name"] for c in t["columns"]} >= {"A", "Y_star", "R_Y", "site"}
    assert all(set(c) == {"name", "empty", "levels"} for c in t["columns"])


@pytest.mark.skipif(not dagitty_available(), reason="needs R with dagitty and jsonlite")
def test_a_whole_check_through_the_api(server):
    ready, g = server
    job = call(ready, "/api/jobs", {"table": "demo", "graph": model_payload(g, "g"), "cluster": "anon_id", "by": "site",
                                    "target": "Y", "permutations": 99, "bootstrap": 20})
    for _ in range(300):
        state = call(ready, f"/api/jobs/{job['id']}")
        if state["state"] in ("done", "error", "cancelled"):
            break
        time.sleep(0.2)
    assert state["state"] == "done", state.get("error")
    res = state["result"]
    assert set(res["groups"]) == {"All rows", "North", "South"}
    assert res["layers"]["sequential"]["found"] and res["layers"]["rfactorisation"]["found"]
    est = res["groups"]["All rows"]["estimates"]["estimates"]
    assert est["sequential_plugin"]["value"] == pytest.approx(est["rfactorisation"]["value"], abs=0.05)
    assert len(res["groups"]["All rows"]["tests"]["conditional"]) == len(res["families"]["conditional"])
