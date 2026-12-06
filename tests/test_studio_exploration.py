import numpy as np
import pytest

from test_interactive_discovery_app import modules  # noqa: F401


def test_packet_budget_includes_local_and_independent_views(modules, monkeypatch):
    import exploration as e
    monkeypatch.setattr(e, "ranked_edges", lambda x, **kw: [(0,1,1,.1),(1,2,1,.2),(0,2,1,.3)])
    # In each coarse cluster there is both a geometric split and an independent
    # direction in the baseline that the coarse question bank cannot explain.
    n = 80
    labels = np.repeat(np.arange(3), n)
    split = np.tile(np.repeat([-1., 1.], n//2), 3)
    coordinates = np.c_[labels*10, split]
    anchor = np.c_[labels, np.tile([-1., 1.], 3*n//2)]
    features = np.c_[np.ones(3*n), labels/2]
    splits = e.exploratory_reserve(labels, 42)
    a, b, c = (set(i) for i in splits)
    assert not (a & b or a & c or b & c)
    args = (labels, coordinates, anchor, features, splits)
    plans = e.plan_exploration(*args,budget=3,round_number=0,seed=42)
    assert [p["mode"] for p, _, _ in plans] == list(e.LANES)
    for plan, s, h in plans:
        assert {int(ex["id"].split("-")[-1]) for ex in plan["examples"]} <= a
        assert min((s==0).sum(), (s==1).sum(), (h==0).sum(), (h==1).sum()) >= 2
    # Small budgets rotate instead of starving the latter lanes indefinitely.
    assert [e.plan_exploration(*args,budget=1,round_number=i,seed=42)[0][0]["mode"]
            for i in range(3)] == list(e.LANES)
    # With no questions, the residual lane is not meaningful.
    prebank=e.plan_exploration(labels,coordinates,anchor,features[:,:0],splits,budget=3,round_number=0,seed=42)
    assert len(prebank)==3 and all(p["mode"]!="blind_spot" for p,_,_ in prebank)
    smaller=np.full(len(labels),-1)
    smaller[:6]=0
    assert not any(map(len,e.exploratory_reserve(smaller,42)))


def distributions(p, unknown=0):
    p=np.asarray(p)
    return np.stack(((1-unknown)*p,(1-unknown)*(1-p),np.broadcast_to(unknown,p.shape)),axis=-1)


@pytest.mark.parametrize("case,expected", [("replicates",True),("flips",False),("duplicate",False),("missing",False)])
def test_incremental_gain_requires_independent_answers(modules, case, expected):
    from exploration import validate_increment
    y=np.repeat([0,1],20)
    p=.1+.8*y
    nuisance=np.tile([.15,.85],20)
    old=p if case=="duplicate" else nuisance
    train=np.stack((distributions(old),distributions(p)),axis=1)
    held=np.stack((distributions(old),distributions(1-p if case=="flips" else p,
                                                  np.where(y==1,.95,0) if case=="missing" else 0)),axis=1)
    result=validate_increment(train,held,(y,y),1,[0])
    assert result["accepted"]==expected
    if expected:
        assert result["gain"]>.025
    if case=="duplicate":
        assert result["reason"]=="Duplicates a retained answer"


def test_unsupervised_batch_preserves_map_and_stops_after_no_gain(tmp_path, modules, monkeypatch):
    import time
    from test_interactive_discovery_app import docs_zip
    _, engine, server, _ = modules
    p=tmp_path/"sample.zip"
    p.write_bytes(docs_zip())
    studio=server.Studio(tmp_path/"settings")
    key=studio.open_dataset(str(p))[0]["id"]
    layout=lambda x, settings, dimensions, seed, progress: np.repeat(np.arange(len(x))[:,None],dimensions,axis=1)
    monkeypatch.setattr(server,"display_layout",lambda x,*a,**k:layout(x,None,2,42,None))
    monkeypatch.setattr(server,"layout",layout)
    monkeypatch.setattr(server,"cluster",lambda x,opts,**kw:np.arange(len(x))%2)
    def propose(path, frame, docs, opts, mode, audit, progress, credentials, cache):
        return {"questions":[],"merges":[],"profile":opts["discovery"]["profile"],"mode":mode,
                "exploration":{"packets":[],"proposed":1,"validated":0}}
    from types import SimpleNamespace
    monkeypatch.setattr(server,"model_suite",lambda _:SimpleNamespace(
        embedding=SimpleNamespace(provider="ollama"),embed_documents=lambda texts,**kw:np.eye(len(texts))))
    monkeypatch.setattr(server,"propose",propose)
    monkeypatch.setattr(server,"score",lambda *a,**kw:pytest.fail("An unchanged bank should not be rescored"))
    studio.start(key,"advance",{"round_count":5,"analysis":{"reference_kind":"lexical"}})
    for _ in range(400):
        s=studio.state(key)
        if s["job"]["status"] not in {"running","cancelling"}: break
        time.sleep(.02)
    assert s["job"]["status"]=="complete",s["job"]
    assert "Paused after 3 of 5" in s["job"]["phase"]
    assert [f["number"] for f in s["frames"]]==[0,1,2,3]
    assert len({f["file"] for f in s["frames"]})==1
    assert s["frames"][-1]["metrics"]["exploration"]["quiet_rounds"]==3
