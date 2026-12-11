import time

import numpy as np
import pytest

from test_interactive_discovery_app import archive, modules  # noqa: F401


def test_saved_transforms_and_equal_budget_recall(tmp_path, modules):
    _, engine, _, _ = modules
    from shortlist import audit_rankings, top_indices

    docs=["train cancelled","service suspended","train scheduled","garden bench","rocket flight"]
    v,x=engine.fit_tfidf(docs)
    semantic=np.array([[1,0],[1,.1],[-1,0],[0,1],[0,-1]],dtype=np.float32)
    blocks=engine.reference_blocks(x,4,42,np.arange(len(docs)),semantic)
    engine.save_retrieval(tmp_path,v,blocks)
    index=engine.load_retrieval(tmp_path)
    np.testing.assert_allclose(v.transform(["train cancelled"]).toarray(),
                               index.vectorizer.transform(["train cancelled"]).toarray())
    queries=["train cancelled","unseenword"]
    vectors=lambda _: np.array([[1,0],[1,0]],dtype=np.float32)
    lexical=list(index.rankings(queries,2))
    hybrid=list(index.rankings(queries,2,embed=vectors,semantic_weight=.8))
    assert lexical[0].tolist()==[0,2]
    assert lexical[1].size==0
    assert [a.tolist() for a in hybrid]==[[0,1],[0,1]]
    positive=np.array([True,True,False,False,False])[:,None]
    assert audit_rankings(positive,lexical[:1])["recall"]==.5
    assert audit_rankings(positive,hybrid[:1])["recall"]==1
    assert top_indices(np.array([0,.4,.4,.9,.4]),3).tolist()==[3,1,2]
    assert len(list(index.rankings(queries[:1],10**9))[0])==len(docs)
    assert engine.validated("discovery",{"scoring_top_k":10**9})["scoring_top_k"]==10**9
    with pytest.raises(ValueError,match="positive whole"):
        engine.validated("discovery",{"scoring_top_k":0})


def test_decision_mask_batches_overlap_and_checks_cache(tmp_path):
    from semantic_feature_discovery.models import Question, score_with_backend

    bank=[Question("Is this about a train?","Train."),Question("A rocket?","Rocket.")]
    class Backend:
        cache_identity=("shortlist-test",)
        def __init__(self):
            self.calls=[]
        def score_document(self,text,questions):
            self.calls.append((text,tuple(q.id for q in questions)))
            return [(0.8,0.1,0.1)]*len(questions)
    backend=Backend()
    mask=np.array([[1,0],[0,1],[1,1],[0,0]],dtype=bool)
    texts=["duplicate","duplicate","overlap","not checked"]
    kwargs={"cache_path":tmp_path/"scores.sqlite","candidate_mask":mask,"workers":1}
    result=score_with_backend(backend,texts,bank,**kwargs)
    assert sorted(backend.calls)==[(t,tuple(q.id for q in bank)) for t in ("duplicate","overlap")]
    assert np.isnan(result[~mask]).all()
    np.testing.assert_allclose(result[mask,0],.8)
    before=len(backend.calls)
    score_with_backend(backend,texts,bank,**kwargs)
    assert len(backend.calls)==before


@pytest.mark.parametrize("mode",["lexical","hybrid","exhaustive"])
def test_round_checks_only_shortlist_and_exports_mask(tmp_path, modules, monkeypatch, mode):
    _,engine,server,_=modules
    from semantic_feature_discovery import ModelChoice
    from semantic_feature_discovery.models import Question

    studio=server.Studio(tmp_path/"studio")
    data=tmp_path/"posts.zip"
    data.write_bytes(archive({f"{i}.txt":text for i,text in enumerate(
        ["train cancelled","train suspended","garden bench","rocket launch","quiet lake","mountain path"])}))
    key=studio.open_dataset(str(data))[0]["id"]
    q=Question("Train cancelled?","Find explicit cancellations.")
    studio.review(key,{"action":"add","text":q.text,"decision_rule":q.decision_rule})
    calls=[]
    embedding_calls=[]
    choice=ModelChoice("ollama","test")
    def vector(text):
        return [1.,.1 if "cancelled" in text else 0.] if "train" in text.lower() else [0.,1.]
    class Backend:
        cache_identity=("shortlist-workflow",)
        def score_document(self,text,questions):
            calls.append(text)
            return [(.8,.1,.1)]*len(questions)
        def close(self):
            pass
    class Suite:
        decision=embedding=choice
        def embed_documents(self,texts,**_):
            assert mode!="lexical"
            embedding_calls.append(list(texts))
            return np.array([vector(t) for t in texts],dtype=np.float32)
        def decision_backend(self,**_):
            return Backend()
    monkeypatch.setattr(server,"model_suite",lambda _:Suite())
    def query_vectors(texts,*_,**__):
        assert mode=="hybrid"
        embedding_calls.append(list(texts))
        return np.asarray([vector(t) for t in texts],dtype=np.float32)
    monkeypatch.setattr(server,"embed_documents",query_vectors)
    monkeypatch.setattr(engine,"model_suite",lambda _:pytest.fail("Sparse test groups use only the manual bank"))
    monkeypatch.setattr(server,"display_layout",lambda x,*a,**k:np.zeros((len(x),2)))
    monkeypatch.setattr(server,"layout",lambda x,o,n,*a:np.zeros((len(x),n)))
    monkeypatch.setattr(server,"cluster",lambda x,*a,**k:np.arange(len(x))//2)
    monkeypatch.setattr(studio,"_title_clusters",lambda *a,**k:None)
    studio.start(key,"advance",{"analysis":{"reference_kind":"lexical_only" if mode=="lexical" else "hybrid"},
                                "discovery":{"scoring_top_k":2,**({"scoring_mode":"exhaustive"} if mode=="exhaustive" else {})}})
    deadline=time.monotonic()+10
    while studio.inspect(key)["job"]["status"]=="running" and time.monotonic()<deadline:
        time.sleep(.02)
    result=studio.inspect(key)
    assert result["job"]["status"]=="complete",result["job"]
    frame=result["frames"][-1]
    assert frame["options"]["discovery"]["scoring_mode"]==mode
    assert len(frame["bank"])==1
    assert len(calls)==(6 if mode=="exhaustive" else 2)
    assert [len(a) for a in embedding_calls]=={"lexical":[],"hybrid":[6,1],"exhaustive":[6]}[mode]
    if mode!="exhaustive":
        report=frame["metrics"]["question_coverage"][0]
        assert (report["checked_documents"],report["total_documents"])==(2,6)
        with np.load(studio.path(key)/frame["file"]) as arrays:
            checked=arrays["checked"][:,0]
            assert checked.sum()==2
            assert (arrays["features"][~checked]==0).all()
        for i,row in enumerate(frame["selected"]):
            answer=studio.document(key,row)["features"][0]
            assert answer["checked"]==bool(checked[i])
