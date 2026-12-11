from contextlib import contextmanager
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import pytest

APP = Path(__file__).resolve().parents[1]/"apps"/"interactive-discovery"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(APP))
    import corpus
    import engine
    import server
    import credentials
    return corpus,engine,server,credentials


def archive(names):
    out=io.BytesIO()
    with zipfile.ZipFile(out,"w") as z:
        for name,text in names.items(): z.writestr(name,text)
    return out.getvalue()


def docs_zip():
    corpus={}
    rows=["path,label,title,split"]
    for label,words in [("tracks","train railway timetable locomotive"),
                        ("rocket","space launch orbit satellite")]:
        for i in range(14):
            file=f"{label}/{i}.txt"
            rows.append(f"{file},{label},{label} {i},"+("train" if i<10 else "test"))
            corpus[file]=f"{words}. This is document {i} with independent measurements and evidence."
    corpus["metadata.csv"]="\n".join(rows)
    return archive(corpus)


def test_zip_caps_and_split(modules):
    corpus,engine,_,_=modules
    with pytest.raises(ValueError,match="unsafe relative"):
        corpus.read_zip(archive({"../bad.txt":"Not a document path."}))
    docs,warnings=corpus.read_zip(docs_zip())
    assert not warnings and len(docs)==28 and docs[0]["label"]=="rocket"
    _,ids,report=corpus.preview(docs,engine.validated("filters",{
        "max_classes":1,"per_class":9,"max_documents":7,"mode":"supervised",
    }))
    assert len(ids)==7 and {docs[i]["label"] for i in ids}=={"rocket"}
    assert set(report["train"]).isdisjoint(report["test"])
    assert report["test_original"]==8
    assert sum(report["exclude_counts"].values())==21


def test_manual_key_never_saved_to_runs(tmp_path, modules):
    _,_,_,credentials=modules
    vault=credentials.CredentialStore(tmp_path)
    key="sk-or-test-only-mock"
    returned=vault.configure({"provider":"openrouter","source":"manual","key":key})
    assert returned["openrouter"]["manual_available"] and vault.key("openrouter")==key
    assert key not in (tmp_path/"credential_sources.json").read_text()
    with pytest.raises(ValueError,match="matching"):
        credentials.CredentialStore(tmp_path).key("openrouter")
    vault.configure({"provider":"openrouter","source":"environment","clear":True})
    assert not vault.public()["openrouter"]["manual_available"]


def test_saved_workflow_review_and_reclustering(tmp_path, monkeypatch, modules):
    corpus,engine,server,_=modules
    from semantic_feature_discovery.models import Question
    from semantic_feature_discovery import ModelChoice
    calls=[]
    embedding_calls=[]
    proposal_modes=[]
    q=Question("Does the article concern trains?","Look for trains as the main topic.")
    other=Question("Does the post discuss rocket launches?","Look for rocket launches.")
    class Backend:
        cache_identity=("studio-mock-v1",)
        def score_document(self,text,bank):
            calls.append((text,[x.id for x in bank]))
            return [(.85,.1,.05) if (("train" in x.text.lower())==("train" in text)) else (.1,.85,.05) for x in bank]
        def close(self): pass
    title_calls=[]
    fail_titles=False
    class Suite:
        question=decision=embedding=ModelChoice("ollama","fake")
        question_model="fake"
        @contextmanager
        def cluster_title_session(self,**kwargs):
            def title(evidence):
                if fail_titles:
                    raise RuntimeError("Fake title service unavailable")
                assert evidence["examples"]
                title_calls.append(evidence)
                return f"Topic {len(title_calls)}"
            yield title
        def decision_backend(self,**kwargs): return Backend()
        @contextmanager
        def question_session(self,**kwargs):
            def generate(examples, *, limit, mode, allow_empty):
                proposal_modes.append(mode)
                assert not any(example.get("label") in {"rocket","tracks"} for example in examples)
                return [q,other]
            yield generate
        def embed_questions(self,questions,**kwargs): return np.eye(len(questions))
        def embed_documents(self,texts,*,progress,**kwargs):
            embedding_calls.append(list(texts))
            progress(len(texts),len(texts))
            return np.random.default_rng(1).normal(size=(len(texts),70))
    monkeypatch.setattr(engine,"model_suite",lambda _:Suite())
    # Model quality is tested separately. In this workflow test, keep the
    # first of the two candidates so review, caching, and titles are exercised.
    monkeypatch.setattr(engine,"evaluate_candidates",lambda _a,_b,_c,origins,_d:{
        i:{"accepted":i==min(origins),"gain":.5 if i==min(origins) else 0.} for i in origins
    })
    monkeypatch.setattr(server,"model_suite",lambda _:Suite())
    layout_inputs=[]
    def layout(x,settings,n,seed,progress):
        layout_inputs.append((n,x.copy()))
        progress("fake layout")
        return np.column_stack([np.arange(len(x)),*[np.zeros(len(x)) for _ in range(n-1)]])
    monkeypatch.setattr(server,"layout",layout)
    monkeypatch.setattr(engine,"layout",layout)
    monkeypatch.setattr(server,"cluster",lambda x,_,**kw:np.arange(len(x))%2)
    monkeypatch.setattr(engine,"cluster",lambda x,_,**kw:np.arange(len(x))%2)
    settings=tmp_path/"settings"
    dataset=tmp_path/"corpus.zip"
    dataset.write_bytes(docs_zip())
    studio=server.Studio(settings)
    state,reused=studio.open_dataset(str(dataset))
    assert not reused
    key=state["id"]
    assert studio.path(key).parent==tmp_path/".corpus.zip.sfd"

    phase_history=[]
    embedding_phases=[]
    step_times={}
    phase_messages=[]
    real_write=server.write_json
    def record_progress(path,value):
        job=value.get("job",{}) if isinstance(value,dict) else {}
        if path.name=="state.json" and job.get("phase_count") and job.get("status")=="running":
            phase_messages.append(job["phase"])
            if job["phase"].startswith("Embedding "):
                embedding_phases.append(job["phase"])
            if value.get("question_preview"):
                assert value["question_preview"]["questions"]
                phase_messages.append("Drafts available before screening")
            if value.get("cluster_preview",{}) and value["cluster_preview"]["stage"]=="map":
                phase_messages.append("Clusters available before map")
            position=(job["phase_index"],job["phase_count"],job["phases_done"])
            if not phase_history or phase_history[-1]!=position:
                phase_history.append(position)
                step_times[position]=job["phase_durations"]
        real_write(path,value)
    monkeypatch.setattr(server,"write_json",record_progress)

    def run(cmd,body):
        phase_history.clear()
        if "discovery" in body:
            body={**body,"discovery":{"scoring_mode":"exhaustive",**body["discovery"]}}
        state=studio.start(key,cmd,body)
        for _ in range(400):
            s=studio.inspect(state["id"])
            if s["job"]["status"] not in {"running","cancelling"}:
                assert s["job"]["status"]=="complete",s["job"]
                return s
            time.sleep(.02)
        pytest.fail("Job did not finish.")

    options={"filters":{"mode":"supervised"},"analysis":{"reference_kind":"lexical"},
             "discovery":{"rounds":1,"question_cap":3}}
    baseline=run("baseline",options)
    assert not baseline["frames"][0]["clustered"] and not calls
    assert baseline["reference"]["kind"]=="hybrid"
    assert len(embedding_calls)==1 and len(embedding_calls[0])==28
    assert set(embedding_phases)=={"Embedding 28 documents for the baseline"}
    with np.load(studio.path(key)/"reference.npz") as data:
        assert data["matrix"].shape==(28,56)
    assert "mode" not in baseline["filters"]
    assert "evaluation" not in baseline["frames"][0]["metrics"]
    assert len(baseline["frames"][0]["test"])==8
    clustered=run("cluster",{})
    with np.load(studio.path(key)/clustered["frames"][0]["file"]) as f:
        assert f["analysis"].shape==(28,3) and f["display"].shape==(28,2)
    pending=run("features",{"discovery":{"review_questions":True,"question_cap":3}})
    assert pending["review"]["screen_count"]>=4
    assert "Drafts available before screening" in phase_messages
    assert studio.view(key,0)["cluster_profiles"]
    assert proposal_modes and "supervised" not in proposal_modes
    assert len(pending["frames"])==1
    assert pending["job"]["phase"]=="Review 2 questions · 1 ready to use"
    assert any("comparison 1 of " in msg and "example" in msg for msg in phase_messages)
    assert phase_history==[(1,2,0),(2,2,1)] and pending["job"]["phases_done"]==2
    off=studio.review(key,{"action":"use","id":q.id,"use":False})
    assert next(item for item in off["review"]["questions"] if item["id"]==q.id)["status"]=="removed"
    studio.review(key,{"action":"use","id":q.id,"use":True})
    studio.review(key,{"action":"pin","id":q.id})
    studio.review(key,{"action":"remove","id":other.id})
    estimate=studio.estimate(key,{"question_cap":3,"scoring_mode":"exhaustive"})
    assert estimate["cached"]>0 and estimate["new"]>0
    layout_inputs.clear()
    complete=run("round",{})
    assert {n for n,_ in layout_inputs}=={2,3}
    for _,matrix in layout_inputs:
        assert matrix.shape==(28,58)  # 28 TF-IDF, 28 embedding, two for the one retained question.
        assert all(np.any(matrix[:,a:b]) for a,b in [(0,28),(28,56),(56,58)])
    assert len(complete["frames"])==2
    assert phase_history==[(i,7,i-1) for i in range(1,8)]
    assert complete["job"]["phases_done"]==7
    assert complete["job"]["phase_key"]=="titles"
    assert complete["job"]["phase_plan"]==["prepare","questions","score","cluster","map","save","titles"]
    assert step_times[(2,7,1)]["prepare"] > 0
    durations=complete["job"]["phase_durations"]
    assert set(durations)==set(complete["job"]["phase_plan"])
    assert all(seconds>0 for seconds in durations.values())
    assert complete["job"]["discovery_round"]==1
    assert complete["job"]["phase"]=="Round 1 complete · 28 documents · 2 clusters · 1 question"
    assert "Scoring documents · 1 question × 28 documents" in phase_messages
    assert "Clusters available before map" in phase_messages
    assert not complete.get("cluster_preview") and not complete.get("question_preview")
    assert "Inducing titles for 2 clusters · 2 complete" in phase_messages
    assert [r["id"] for r in complete["frames"][1]["bank"]]==[q.id]
    assert "evaluation" not in complete["frames"][1]["metrics"]
    auto_profiles=studio.view(key,1)["cluster_profiles"]
    assert len(title_calls)==2 and len(auto_profiles)==2
    assert all(len(p["representatives"])==5 for p in auto_profiles)
    initial=len(calls)
    def fake_umap(x,settings,seed,progress):
        assert x.shape==(28,58) and seed==42
        assert settings["umap_neighbors"]==11 and settings["umap_min_dist"]==.25
        return np.arange(56,dtype=float).reshape(28,2)
    with monkeypatch.context() as changes:
        changes.setattr(engine,"umap_display_layout",fake_umap)
        display={"method":"umap","umap_neighbors":11,"umap_min_dist":.25}
        before=studio.state(key)
        scratch=studio.redraw_preview(key,{"round":1,"display":display})
        assert scratch["source_file"]==before["frames"][-1]["file"]
        assert scratch["coordinates"]==np.arange(56,dtype=float).reshape(28,2).tolist()
        assert studio.state(key)==before
        redraw=run("display",{"display":display})
    assert len(calls)==initial and redraw["view"]["number"]==1
    assert redraw["options"]["display"]["method"]=="umap"
    assert redraw["frames"]==complete["frames"]
    np.testing.assert_array_equal(np.load(studio.path(key)/redraw["view"]["file"]),
                                  np.arange(56,dtype=float).reshape(28,2))
    assert phase_history==[(1,2,0),(2,2,1)]
    assert len(embedding_calls)==1
    again=server.Studio(settings)
    reopened,reused=again.open_dataset(str(dataset))
    assert reused and reopened["id"]==key
    assert again.cache_path(reopened).is_file()
    assert not list(settings.glob("*.sqlite"))
    assert again.state(key)["frames"][1]["bank"][0]["id"]==q.id
    assert len(again.view(key)["points"])==28
    assert again.document(key,0)["features"][0]["text"]==q.text
    with zipfile.ZipFile(io.BytesIO(again.export(key))) as result:
        assert {"run.json","round-00.npz","round-01.npz","documents.json"}<=set(result.namelist())
        assert "text" not in json.loads(result.read("documents.json"))[0]
    fork=run("baseline",{"filters":{"mode":"supervised","max_documents":12}})
    assert fork["id"]!=key and len(fork["frames"][0]["selected"])==12
    assert again.cache_path(fork)==again.cache_path(again.state(key))

    # One click without the review gate publishes exactly one new frame;
    # there is no background proposal for a further round.
    for number in (2,3):
        finished=run("features",{"discovery":{"review_questions":False,"question_cap":3}})
        assert [frame["number"] for frame in finished["frames"]]==list(range(number+1))
        assert finished["job"]["phase"].startswith(f"Round {number} complete")
        assert "28 documents" in finished["job"]["phase"]
        assert finished["review"] is None and finished["frames"][-1]["candidate_review"]["round"]==number
        assert again.view(key,number)["number"]==number
    # The obsolete multi-round action is no longer exposed.
    with pytest.raises(ValueError,match="Unknown action"):
        studio.start(key,"auto",{})

    fresh=studio.new("single action",corpus.read_zip(docs_zip())[0],[])
    key=fresh["id"]
    cfg={"filters":{"mode":"supervised"},"discovery":{"question_cap":3,"review_questions":True}}
    paused=run("advance",cfg)
    assert [f["number"] for f in paused["frames"]]==[0]
    assert paused["frames"][0]["clustered"] and paused["review"]["round"]==1
    resumed=run("advance",cfg)
    assert [f["number"] for f in resumed["frames"]]==[0,1] and resumed["review"] is None
    previous=resumed["frames"][-1]["file"]
    legacy=studio.state(key)
    legacy["filters"]["mode"]="supervised"
    legacy["frames"][1]["metrics"]["evaluation"]={"notice":"Saved evaluation"}
    server.write_json(studio.path(key)/"state.json",legacy)
    cfg["filters"].pop("mode")

    cfg["analysis"]={"n_components":4}
    paused=run("advance",cfg)
    assert paused["id"]==key and paused["review"]["round"]==2 and paused["frames"][-1]["file"]==previous
    assert paused["planning"]["options"]["analysis"]["n_components"]==4
    resumed=run("advance",cfg)
    assert [f["number"] for f in resumed["frames"]]==[0,1,2]
    assert resumed["frames"][1]["file"]==previous
    assert resumed["frames"][1]["metrics"]["evaluation"]=={"notice":"Saved evaluation"}
    assert "evaluation" not in resumed["frames"][2]["metrics"]
    assert resumed["planning"] is None

    cfg["filters"]["max_documents"]=26
    cfg["discovery"]["review_questions"]=False
    forked=run("advance",cfg)
    assert [f["number"] for f in forked["frames"]]==[0,1]
    assert forked["id"]!=key and forked["summary"]["included"]==26
    assert studio.frame(key)["number"]==2

    prior=studio.frame(key)
    original=prior["bank"][0]
    stopped=studio.review(key,{"action":"use","id":original["id"],"use":False})
    assert stopped["next_questions"][original["id"]]["status"]=="removed"
    studio.review(key,{"action":"use","id":original["id"],"use":True})
    edited_text="Does rail travel drive the central topic?"
    updated=studio.review(key,{"action":"edit","id":original["id"],"text":edited_text,
                               "decision_rule":"Look for a central focus on rail travel."})
    revised=next(item for item in updated["next_questions"].values() if item["text"]==edited_text)
    assert revised["id"]!=original["id"] and revised["status"]=="ready"
    assert studio.frame(key)==prior
    cfg["filters"].pop("max_documents")
    cfg["discovery"]["review_questions"]=True
    pending=run("advance",cfg)
    bank={item["id"]:item["status"] for item in pending["review"]["questions"]}
    assert bank[original["id"]]=="removed" and bank[revised["id"]]=="ready"
    assert not pending["next_questions"]

    generated=len(title_calls)
    titled_round_two=studio.frame(key,2)["titles"]
    titled=run("titles",{"round":1,"representatives":2})
    assert titled["frames"][1]["titles"]["signature"]["representatives"]==2
    assert titled["frames"][2]["titles"]==titled_round_two
    profiles=studio.view(key,1)["cluster_profiles"]
    assert len(profiles)==2 and len(title_calls)==generated+2
    assert all(len(profile["representatives"])==2 for profile in profiles)
    assert all("text" not in r for p in profiles for r in p["representatives"])
    run("titles",{"round":1,"representatives":2})
    assert len(title_calls)==generated+2
    with zipfile.ZipFile(io.BytesIO(studio.export(key))) as result:
        assert "cluster-titles-01.json" in result.namelist()

    fail_titles=True
    failed_titles=run("advance",cfg)
    assert failed_titles["frames"][-1]["number"]==3
    assert not failed_titles["frames"][-1].get("titles")
    assert failed_titles["frames"][-1]["title_failed"] is True
    assert "could not be saved" in failed_titles["job"]["phase"]
    fail_titles=False
    recovered=run("titles",{"round":3,"representatives":3})
    assert recovered["frames"][-1]["titles"]["signature"]["representatives"]==3
    assert recovered["frames"][-1]["title_failed"] is False


    key=studio.new("batch",corpus.read_zip(docs_zip())[0],[])["id"]
    for bad in (0,21,1.5,True,"2"):
        with pytest.raises(ValueError,match="between 1 and 20"):
            studio.start(key,"advance",{"round_count":bad})
    multi=run("advance",{"round_count":3,"filters":{"mode":"supervised"},"discovery":{"question_cap":3,"review_questions":False}})
    assert [f["number"] for f in multi["frames"]]==[0,1,2,3]
    assert multi["frames"][0]["file"]!=multi["frames"][1]["file"]
    assert [f["candidate_review"]["round"] for f in multi["frames"][1:]]==[1,2,3]
    assert multi["job"]["round_index"]==multi["job"]["round_count"]==3
    assert not multi.get("round_batch") and multi["review"] is None

    key=studio.new("review batch",corpus.read_zip(docs_zip())[0],[])["id"]
    review_cfg={"filters":{"mode":"supervised"},"discovery":{"question_cap":3,"review_questions":True}}
    paused=run("advance",{"round_count":2,**review_cfg})
    assert paused["review"]["round"]==1 and paused["round_batch"]=={"count":2,"completed":0}
    # The stored batch survives the separate review request and default Next count.
    paused_again=run("advance",review_cfg)
    assert [f["number"] for f in paused_again["frames"]]==[0,1]
    assert paused_again["review"]["round"]==2
    assert paused_again["round_batch"]=={"count":2,"completed":1}
    resumed=run("advance",review_cfg)
    assert [f["number"] for f in resumed["frames"]]==[0,1,2]
    assert not resumed.get("round_batch") and resumed["review"] is None

    key=studio.new("cancel batch",corpus.read_zip(docs_zip())[0],[])["id"]
    perform=studio._perform
    def stop_after_first(workspace,action,*args,**kwargs):
        result=perform(workspace,action,*args,**kwargs)
        if action=="advance" and studio.frame(workspace)["number"]==1:
            studio.cancel(workspace)
        return result
    with monkeypatch.context() as patch:
        patch.setattr(studio,"_perform",stop_after_first)
        studio.start(key,"advance",{"round_count":3,"filters":{"mode":"supervised"},
                                     "discovery":{"question_cap":3,"scoring_mode":"exhaustive"}})
        for _ in range(400):
            stopped=studio.inspect(key)
            if stopped["job"]["status"] not in {"running","cancelling"}:
                break
            time.sleep(.02)
        assert stopped["job"]["status"]=="cancelled"
        assert [f["number"] for f in stopped["frames"]]==[0,1]






def test_cancel_preserves_last_completed_frame(tmp_path, monkeypatch, modules):
    corpus,_,server,_=modules
    docs,w=corpus.read_zip(docs_zip())
    studio=server.Studio(tmp_path)
    state=studio.new("demo",docs,w)
    key=state["id"]
    frame={"number":3,"file":"frame-1234567890abcdef1234567890abcdef.npz"}
    state["frames"]=[frame]
    server.write_json(studio.path(key)/"state.json",state)
    entered=False
    def slow(key,action,body,progress,publish):
        nonlocal entered
        entered=True
        for _ in range(100):
            time.sleep(.01)
            progress("Processing")
    monkeypatch.setattr(studio,"_perform",slow)
    studio.start(key,"display",{})
    while not entered:
        time.sleep(.005)
    studio.cancel(key)
    for _ in range(100):
        s=studio.state(key)
        if s["job"]["status"]=="cancelled":
            assert s["frames"]==[frame]
            return
        time.sleep(.01)
    pytest.fail("Cancellation did not reach a safe boundary.")


def test_local_folder_reopens_after_move_and_revisions_preserve_old_results(tmp_path, modules):
    _,_,server,_=modules
    source=tmp_path/"docs"
    source.mkdir()
    (source/"a.txt").write_text("first")
    (source/"metadata.csv").write_text("path,label\na.txt,example\n")
    (source/"outside.txt").symlink_to(tmp_path/"not-a-corpus.txt")
    studio=server.Studio(tmp_path/"settings")
    original,reused=studio.open_dataset(str(source))
    assert not reused and original["count"]==1
    assert studio.docs(original["id"])[0]["label"]=="example"
    cache=studio.cache_path(original)
    cache.touch()
    moved=source.rename(tmp_path/"moved")
    portable=server.Studio(tmp_path/"fresh-settings")
    restored,reused=portable.open_dataset(str(moved))
    assert reused and restored["id"]==original["id"]
    assert restored["dataset_path"]==str(moved)
    assert portable.cache_path(restored)==moved/".sfd"/"scores.sqlite"
    assert portable.cache_path(restored).exists()

    (moved/"a.txt").write_text("changed")
    revised,reused=portable.open_dataset(str(moved))
    assert not reused and revised["id"]!=original["id"]
    assert portable.docs(original["id"])[0]["text"]=="first"
    assert portable.docs(revised["id"])[0]["text"]=="changed"
    assert portable.cache_path(restored)==portable.cache_path(revised)
    portable.delete(revised["id"])
    assert portable.cache_path(restored).exists()
    assert (moved/"a.txt").read_text()=="changed"
    with pytest.raises(ValueError,match="absolute"):
        portable.open_dataset("relative/path")


def test_same_zip_name_in_distinct_folders_has_separate_storage(tmp_path, modules):
    _,_,server,_=modules
    left,right=tmp_path/"left",tmp_path/"right"
    for p in (left,right):
        p.mkdir()
        (p/"docs.zip").write_bytes(docs_zip())
    studio=server.Studio(tmp_path/"settings")
    first,_=studio.open_dataset(str(left/"docs.zip"))
    second,_=studio.open_dataset(str(right/"docs.zip"))
    assert first["id"]!=second["id"]
    assert studio.cache_path(first).parent==left/".docs.zip.sfd"
    assert studio.cache_path(second).parent==right/".docs.zip.sfd"


def test_tgz_datasets_preserve_zip_metadata_and_do_not_extract(tmp_path, modules):
    import tarfile
    corpus, _, server, _ = modules
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(docs_zip())) as src, tarfile.open(fileobj=out,mode="w:gz") as tar:
        for name in src.namelist():
            data = src.read(name)
            info = tarfile.TarInfo("./"+name)
            info.size = len(data)
            tar.addfile(info,io.BytesIO(data))
    raw = out.getvalue()
    assert corpus.read_tgz(raw) == corpus.read_zip(docs_zip())
    data_path = tmp_path/"Example.TGZ"
    data_path.write_bytes(raw)
    (tmp_path/"Example.tar.gz").write_bytes(raw)
    listing = server.Studio.browse_dataset(str(data_path))
    assert [item["kind"] for item in listing["entries"]] == ["tgz","tgz"]
    studio = server.Studio(tmp_path/"settings")
    state, reused = studio.open_dataset(str(data_path))
    assert not reused and state["count"] == 28
    assert set(d["split"] for d in studio.docs(state["id"])) == {"train","test"}
    assert not (tmp_path/"tracks").exists()
    with pytest.raises(ValueError,match="Could not read"):
        corpus.read_tgz(b"not an archive")
    out = io.BytesIO()
    with tarfile.open(fileobj=out,mode="w:gz") as tar:
        entry = tarfile.TarInfo("link.txt")
        entry.type = tarfile.SYMTYPE
        entry.linkname = "example.txt"
        tar.addfile(entry)
    with pytest.raises(ValueError,match="links"):
        corpus.read_tgz(out.getvalue())


def test_dataset_picker_lists_only_folders_and_zip_files(tmp_path, modules):
    _,_,server,_=modules
    folder=tmp_path/"Corpus folder"
    folder.mkdir()
    archive_path=tmp_path/"Example.ZIP"
    archive_path.write_bytes(docs_zip())
    (tmp_path/"not-a-dataset.txt").write_text("not selectable")
    (tmp_path/".hidden.sfd").mkdir()
    (tmp_path/"link.zip").symlink_to(archive_path)
    result=server.Studio.browse_dataset(str(archive_path))
    assert result["path"]==str(tmp_path)
    assert result["parent"]==str(tmp_path.parent)
    assert [(item["name"],item["kind"]) for item in result["entries"]]==[
        ("Corpus folder","folder"),("Example.ZIP","zip"),
    ]
    assert not result["truncated"]
    assert server.Studio.browse_dataset(str(folder))["entries"]==[]
    with pytest.raises(ValueError,match="absolute"):
        server.Studio.browse_dataset("relative/path")


@pytest.mark.parametrize("with_clusters, expected", [(True, 1), (False, 0)])
def test_display_tuning_uses_weighted_objective(modules, monkeypatch, with_clusters, expected):
    _, engine, _, _ = modules
    settings = engine.validated("display", {"num_tries": 3})
    x = np.arange(24).reshape(12, 2)
    fits = []
    scores = []
    updates = []

    def fake_layout(data, candidate, dimensions, seed, progress):
        assert data is x and dimensions == 2 and seed == 42
        progress("epochs", 1, 2)
        fits.append(candidate)
        return x + 100 * (len(fits) - 1)

    def fake_cv(estimator, points, target, *, cv, scoring):
        assert len(points) == len(target) == 10  # noise never used for separation
        assert len(cv) == 5 and scoring == "balanced_accuracy"
        i = len(scores)
        scores.append(i)
        return np.full(5, [.5, .9, 1.][i])

    monkeypatch.setattr(engine, "layout", fake_layout)
    monkeypatch.setattr(engine, "cross_val_score", fake_cv)
    monkeypatch.setattr(engine, "spatial_coverage_score", lambda _: [1., .8, 0.][len(fits)-1])
    labels = np.repeat([1, 2, -1], [5, 5, 2]) if with_clusters else np.zeros(12)
    points = engine.display_layout(x, settings, 42, lambda *args: updates.append(args), labels=labels)
    np.testing.assert_array_equal(points, x + expected * 100)
    assert len(fits) == 3 and fits[0] == settings
    assert all(3 <= fit["n_msts"] <= 30 for fit in fits[1:])
    assert len(scores) == (3 if with_clusters else 0)
    assert updates[-1] == ("Tuning the 2D map for 12 documents · 3 tries", 3, 3)
    assert sorted(update[1] for update in updates) == [update[1] for update in updates]


@pytest.mark.parametrize("scope", ["internal", "all"])
def test_tuning_scope_controls_which_imste_parameters_can_vary(modules,monkeypatch,scope):
    _,engine,_,_=modules
    settings=engine.validated("display",{"tuning_scope":scope,"num_tries":8,
        "n_msts":8,"gravity_strength":.3,"mean_shift_iterations":2,"n_epochs":24})
    fits=[]
    def capture(x,opts,dimensions,seed,progress):
        fits.append(opts)
        return x
    monkeypatch.setattr(engine,"layout",capture)
    monkeypatch.setattr(engine,"spatial_coverage_score",lambda _:0.)
    data=np.arange(24).reshape(12,2)
    engine.display_layout(data,settings,42,lambda *args:None)
    assert len(fits)==8 and fits[0]==settings
    assert all(fit["n_epochs"]==24 for fit in fits)
    for name in ("learning_rate","negative_ratio","lambda_rep","logistic_margin","logistic_temperature","epsilon"):
        assert len({fit[name] for fit in fits[1:]})>1
    for name in ("n_msts","gravity_strength","mean_shift_iterations"):
        if scope=="internal":
            assert all(fit[name]==settings[name] for fit in fits)
        else:
            assert len({fit[name] for fit in fits})>1
    with pytest.raises(ValueError,match="tuning_scope"):
        engine.validated("display",{"tuning_scope":"unknown"})


@pytest.mark.parametrize("section", ["display", "analysis"])
def test_imste_epoch_count_has_no_upper_cap(modules, section):
    _, engine, _, _ = modules
    for count in (1, 401, 5_000, 100_000):
        assert engine.validated(section, {"n_epochs": count})["n_epochs"] == count
    for invalid in (0, -1, 5_000.5, True, "5000"):
        with pytest.raises(ValueError, match="n_epochs must be a positive whole number"):
            engine.validated(section, {"n_epochs": invalid})


def test_one_display_try_uses_manual_settings(modules, monkeypatch):
    _, engine, _, _ = modules
    settings = engine.validated("display", {"num_tries": 1, "n_msts": 7})
    calls = []
    def fake_layout(*args):
        calls.append(args)
        return "manual layout"
    monkeypatch.setattr(engine, "layout", fake_layout)
    assert engine.display_layout(None, settings, 42, None) == "manual layout"
    assert calls == [(None, settings, 2, 42, None)]
    assert engine.validated("display", {"n_epochs": 5})["num_tries"] == 20
    defaults=engine.validated("display")
    assert [defaults[k] for k in ("method","n_msts","gravity_strength","mean_shift_iterations","n_epochs","num_tries")]==["imste",5,0.,0,60,20]
    assert engine.validated("display", {"n_msts": 3, "num_tries": 10})["num_tries"] == 10
    assert engine.DEFAULTS["analysis"]["n_msts"] == 3
    assert "num_tries" not in engine.DEFAULTS["analysis"]
    for invalid in (0, 101, 2.5, True):
        with pytest.raises(ValueError, match="num_tries"):
            engine.validated("display", {"num_tries": invalid})


def test_mst_cut_splits_longest_edges_and_keeps_duplicate_points(modules):
    _, engine, _, _ = modules
    x = np.array([[0., 0.], [0., 0.], [.1, 0.], [4., 0.], [4.2, 0.], [20., 0.]])
    for k, expected in (
        (1, [0, 0, 0, 0, 0, 0]),
        (2, [0, 0, 0, 0, 0, 1]),
        (3, [0, 0, 0, 1, 1, 2]),
        (4, [0, 0, 0, 1, 2, 3]),
        (6, [0, 1, 2, 3, 4, 5]),
    ):
        np.testing.assert_array_equal(engine.cluster(x, {"algorithm": "mst", "n_clusters": k}), expected)
    tied = np.zeros((8, 2))
    assert len(np.unique(engine.cluster(tied, {"algorithm": "mst", "n_clusters": 5}))) == 5
    with pytest.raises(ValueError, match="exceeds included documents"):
        engine.cluster(x, {"algorithm": "mst", "n_clusters": 7})


def test_cluster_parameters_ignore_inactive_settings_and_read_old_runs(modules):
    _, engine, _, _ = modules
    params = engine.cluster_parameters
    assert params({"min_samples": 4}) == params({"algorithm": "hdbscan", "min_samples": 4, "n_clusters": 12})
    assert params({"algorithm": "mst", "n_clusters": 2, "min_cluster_size": 30}) == {
        "algorithm": "mst", "n_clusters": 2, "mst_min_size": 1,
    }
    with pytest.raises(ValueError, match="Invalid algorithm"):
        params({"algorithm": "other"})


def test_hierarchical_density_tree_default_preserves_legacy_and_explicit_methods(tmp_path, modules):
    _, engine, server, _ = modules
    assert engine.DEFAULTS["cluster"]["algorithm"] == "density_tree_hierarchical_local"
    assert engine.validated("cluster")["algorithm"] == "density_tree_hierarchical_local"
    studio = server.Studio(tmp_path/"settings")
    dataset = tmp_path/"corpus.zip"
    dataset.write_bytes(docs_zip())
    state, _ = studio.open_dataset(str(dataset))
    key = state["id"]
    assert "options" not in studio.state(key)
    for legacy, expected in [({"min_samples":4}, "hdbscan"), ({"algorithm":"mst"}, "mst"),
                             ({"algorithm":"density_tree"}, "density_tree"),
                             ({"algorithm":"density_tree_hierarchical"}, "density_tree_hierarchical")]:
        state["frames"] = [{"file":"frame-"+("a"*32)+".npz", "options":{"cluster":legacy}}]
        server.write_json(studio.path(key)/"state.json",state)
        saved = studio.state(key)
        assert saved["options"]["cluster"]["algorithm"] == expected
        assert saved["frames"][0]["options"]["cluster"]["algorithm"] == expected
        assert saved["frames"][0]["options"]["cluster"] == {**legacy,"algorithm":expected}


def test_balanced_mst_cut_preserves_count_and_minimum(modules):
    _, engine, _, _ = modules
    x = np.array([[0.], [.1], [.2], [3.], [3.1], [30.]])
    settings = {"algorithm": "mst", "n_clusters": 2, "mst_min_size": 3}
    assert engine.cluster_required_rows(settings) == 6
    np.testing.assert_array_equal(engine.cluster(x, settings), [0, 0, 0, 1, 1, 1])
    with pytest.raises(ValueError, match="require 6 documents"):
        engine.cluster(x[:-1], settings)
    with pytest.raises(ValueError, match="at most 1 clusters"):
        engine.cut_tree([-1, 0, 0, 0, 0, 0], [0, 1, 2, 3, 4, 5], 2, 2)
    for minimum in (0, 2.5, 25001):
        with pytest.raises(ValueError, match="mst_min_size"):
            engine.validated("cluster", {"mst_min_size": minimum})


def test_density_tree_uses_exact_inverse_distance_and_nearest_denser_parent(modules):
    from scipy.spatial.distance import cdist
    _, engine, _, _ = modules
    x = np.random.default_rng(19).normal(size=(250,3))
    d = cdist(x,x)
    np.fill_diagonal(d,np.inf)
    density = (1/d).sum(axis=1)
    order = np.argsort(-density)
    parent, weight = engine.density_tree(x)
    assert parent[order[0]] == -1
    assert np.count_nonzero(parent < 0) == 1
    for i, row in enumerate(order[1:], 1):
        candidates = order[:i]
        expected = candidates[d[row,candidates].argmin()]
        assert parent[row] == expected
        assert weight[row] == pytest.approx(d[row,expected])


def test_density_tree_ties_and_minimum_size(modules):
    _, engine, _, _ = modules
    duplicates = np.zeros((8,2))
    parent, weight = engine.density_tree(duplicates)
    np.testing.assert_array_equal(parent, [-1,0,0,0,0,0,0,0])
    np.testing.assert_array_equal(weight, np.zeros(8))
    settings = {"algorithm":"density_tree","n_clusters":2,"mst_min_size":2}
    assert engine.cluster_required_rows(settings) == 4
    with pytest.raises(engine.InfeasibleTreeCut,match="at most 1 clusters"):
        engine.cluster(duplicates,settings)
    x = np.array([[.0],[.11],[.25],[5.0],[5.13],[5.34]])
    parent, _ = engine.density_tree(x)
    assert np.flatnonzero(parent < 0)[0] != 0
    settings["mst_min_size"] = 3
    labels = engine.cluster(x,settings)
    np.testing.assert_array_equal(labels,[0,0,0,1,1,1])
    with pytest.raises(engine.InfeasibleTreeCut,match="require 6 documents"):
        engine.cluster(x[:-1],settings)
    assert np.bincount(engine.cluster(x,{**settings,"mst_min_size":1})).size == 2


def test_constrained_tree_cut_matches_exhaustive_small_instances(modules):
    from itertools import combinations
    _, engine, _, _ = modules
    rng = np.random.default_rng(42)
    for n in range(4, 11):
        for _ in range(15):
            parent = [-1, *[int(rng.integers(v)) for v in range(1, n)]]
            weights = [0, *rng.permutation(np.arange(1, n))]
            for minimum in range(2, n//2+1):
                for k in range(2, n//minimum+1):
                    valid = []
                    for removed in combinations(range(1, n), k-1):
                        roots = [0]
                        for v in range(1, n):
                            roots.append(v if v in removed else roots[parent[v]])
                        if min(np.bincount(roots)[np.unique(roots)]) >= minimum:
                            valid.append(sorted((weights[v] for v in removed), reverse=True))
                    if not valid:
                        with pytest.raises(engine.InfeasibleTreeCut):
                            engine.cut_tree(parent, weights, k, minimum)
                    else:
                        labels = engine.cut_tree(parent, weights, k, minimum)
                        assert len(np.unique(labels)) == k and np.bincount(labels).min() >= minimum
                        actual = sorted((weights[v] for v in range(1, n)
                                         if labels[v]!=labels[parent[v]]), reverse=True)
                        assert actual == max(valid)


def test_hybrid_reference_uses_two_equal_blocks_and_no_holdout_fit(modules):
    from scipy import sparse
    _,engine,_,_=modules
    rng=np.random.default_rng(4)
    x=rng.random((70,65))
    e=rng.normal(size=(70,80))
    train=np.arange(60)
    full=engine.make_reference(sparse.csr_matrix(x),50,42,train,e)
    assert full.shape==(70,100)
    np.testing.assert_allclose(np.linalg.norm(full[:,:50],axis=1),2**-.5,rtol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(full[:,50:],axis=1),2**-.5,rtol=1e-6)
    x[60:]=0
    e[60:]=0
    changed=engine.make_reference(sparse.csr_matrix(x),50,42,train,e)
    np.testing.assert_allclose(full[train],changed[train],atol=1e-7)


def test_studio_tiers_choose_embeddings_and_honor_hosted_consent(modules):
    _, engine, _, _=modules
    analysis=engine.validated("analysis")
    fast=engine.validated("discovery")
    accurate=engine.validated("discovery",{"profile":"ollama","tier":"accurate"})
    assert (fast["workers"],accurate["workers"])==(4,1)
    assert engine.validated("discovery",{"tier":"accurate","workers":2})["workers"]==2
    assert engine.model_suite(fast).decision_model=="kev:0.8b-mxfp8"
    strong=engine.model_suite(accurate)
    assert (strong.question_model,strong.decision_model)==("gemma4:12b-mlx","kev:9b-nvfp4")
    assert strong.embedding_model=="embeddinggemma-2:740m"
    assert engine.reference_signature(analysis, fast)["model"]=="qwen3-embedding:0.6b"
    assert engine.reference_signature(analysis, accurate)["model"]==strong.embedding_model
    legacy=engine.validated("analysis",{"reference_kind":"lexical"})
    assert engine.reference_signature(legacy,fast)==engine.reference_signature(analysis,fast)
    for provider in ("openai","openrouter"):
        settings={"profile":provider,"tier":"accurate"}
        with pytest.raises(ValueError,match="hosted"):
            engine.model_suite(engine.validated("discovery",settings))
        online=engine.model_suite(engine.validated("discovery",{**settings,"allow_hosted":True}))
        assert online.question_model.endswith("gpt-6.2-sol")
        assert online.decision.provider=="openrouter"
        assert online.decision_model==engine.PROFILES["openrouter"]["decision"]
        assert engine.model_suite(engine.validated("discovery",{**settings,"tier":"fast","allow_hosted":True})).decision_model==online.decision_model
        assert online.question.provider==online.embedding.provider==provider


def test_alpha_controls_squared_norm_not_block_dimensions(modules):
    _, engine, _, _=modules
    ref=np.array([[7.,2.],[3.,1.],[1.,4.]])
    answers=np.tile([[.2],[.8],[.4]],(1,30))
    for alpha in (.5,.9,1):
        x=engine.blend(ref,answers,alpha)
        assert np.mean(np.sum(x[:,2:]**2,axis=1))==pytest.approx(alpha)
        assert np.mean(np.sum(x[:,:2]**2,axis=1))==pytest.approx(1-alpha)
    assert engine.validated("analysis")["alpha"]==.5
    unweighted=engine.blend(ref,answers,0)
    np.testing.assert_array_equal(unweighted[:,:2],ref)
    assert unweighted.shape==(len(ref),ref.shape[1]+answers.shape[1])
    assert not unweighted[:,2:].any()
    assert np.array_equal(engine.blend(ref,answers[:,:0],1),ref)
    np.testing.assert_array_equal(engine.blend(ref,np.ones_like(answers),1),unweighted)
    with pytest.raises(ValueError,match="alpha"):
        engine.validated("analysis",{"alpha":1.01})
    assert engine.reference_signature(engine.validated("analysis",{"alpha":.9}),engine.validated("discovery"))==engine.reference_signature(engine.validated("analysis"),engine.validated("discovery"))


def test_manual_question_can_be_added_edited_and_carried_before_baseline(tmp_path,modules):
    _,_,server,_=modules
    studio=server.Studio(tmp_path/"state")
    original=studio.new("Empty run",[],[])
    key=original["id"]
    draft={"action":"add","text":"Does the document propose an experiment?"}
    s=studio.review(key,draft)
    q,=s["next_questions"].values()
    assert q["status"]=="ready" and not s["frames"] and "insufficient evidence" in q["decision_rule"]
    with pytest.raises(ValueError,match="already exist"):
        studio.review(key,draft)
    update=studio.review(key,{"action":"edit","id":q["id"],"text":"Does the document propose a controlled experiment?"})
    assert update["next_questions"][q["id"]]["status"]=="removed"
    assert len(update["next_questions"])==2
    copied=studio.new("Fresh baseline",[],[],source=studio.path(key))
    ready,=copied["next_questions"].values()
    assert ready["status"]=="ready" and ready["previous_id"]==q["id"]


def test_ai_question_rewrite_is_a_draft_and_uses_selected_tier(tmp_path,modules,monkeypatch):
    _,_,server,_=modules
    from semantic_feature_discovery.models import Question
    from types import SimpleNamespace
    studio=server.Studio(tmp_path/"state")
    key=studio.new("New dataset",[],[])["id"]
    def suite(options):
        assert options["profile"]=="ollama" and options["tier"]=="accurate"
        def polish(question,**kw):
            assert question.text=="Is this about medicine" and question.decision_rule==""
            return Question("Is medicine the document's main subject?","Yes if medicine is the main topic.")
        return SimpleNamespace(question=SimpleNamespace(provider="ollama"),polish_question=polish)
    monkeypatch.setattr(server,"model_suite",suite)
    result=studio.rewrite_question(key,{"text":"Is this about medicine","discovery":{"tier":"accurate"}})
    assert result["text"].endswith("?")
    assert not studio.state(key).get("next_questions")
    assert not studio.state(key)["audit"]


def test_seed_question_is_used_in_first_round_without_eligible_packets(tmp_path,modules,monkeypatch):
    _, engine, server, _ = modules
    from types import SimpleNamespace
    studio=server.Studio(tmp_path/"artifacts")
    file=tmp_path/"seed.zip"
    file.write_bytes(archive({f"{i}.txt":f"Document {i} discusses gardens and lakes." for i in range(12)}))
    key=studio.open_dataset(str(file))[0]["id"]
    key_state=studio.review(key,{"action":"add","text":"Does the document discuss gardens?"})
    seed=next(iter(key_state["next_questions"]))
    def layout(x,opts,n,seed,progress):
        return np.tile(np.arange(len(x))[:,None],(1,n))
    monkeypatch.setattr(server,"display_layout",lambda x,*a,**k:layout(x,None,2,None,None))
    monkeypatch.setattr(server,"layout",layout)
    monkeypatch.setattr(server,"cluster",lambda x,opts,**kw:np.arange(len(x))%3)
    monkeypatch.setattr(engine,"model_suite",lambda _:pytest.fail("Sparse groups should use the seed bank"))
    provider=SimpleNamespace(provider="ollama")
    monkeypatch.setattr(server,"model_suite",lambda _:SimpleNamespace(decision=provider,embedding=provider,
        embed_documents=lambda texts,**kw:np.eye(len(texts))))
    bank_calls=[]
    def score(suite,texts,bank,*a,**k):
        bank_calls.append([q.id for q in bank])
        return np.tile([.8,.1,.1],(len(texts),len(bank),1))
    monkeypatch.setattr(server,"score",score)
    monkeypatch.setattr(studio,"_title_clusters",lambda *a,**k:None)
    def advance(**body):
        studio.start(key,"advance",body)
        for _ in range(400):
            state=studio.state(key)
            if state["job"]["status"] not in {"running","cancelling"}: break
            time.sleep(.02)
        assert state["job"]["status"]=="complete",state["job"]
        return state["frames"][-1]

    studio.start(key,"dataset-preview",{"display":{"method":"umap"}})
    for _ in range(400):
        state=studio.state(key)
        if state["job"]["status"] not in {"running","cancelling"}: break
        time.sleep(.02)
    assert state["job"]["status"]=="complete",state["job"]
    assert state["frames"][0]["lexical_preview"]
    assert not (studio.path(key)/"reference.npz").exists()
    assert not bank_calls
    assert studio.view(key)["lexical_preview"]
    assert len(studio.view(key)["points"])==12
    assert len(studio.redraw_preview(key,{"round":0})["coordinates"])==12
    frame=advance(analysis={"reference_kind":"lexical","alpha":.9},discovery={"scoring_mode":"exhaustive"})
    assert frame["number"]==1 and frame["bank"][0]["id"]==seed
    assert frame["options"]["analysis"]["alpha"]==.9
    original_baseline=(studio.path(key)/"reference.npz").read_bytes()
    edited=studio.review(key,{"action":"edit","id":seed,"text":"Is garden design the main topic?"})
    replacement=next(q["id"] for q in edited["next_questions"].values() if q["status"]=="ready")
    next_frame=advance()
    assert next_frame["number"]==2 and [q["id"] for q in next_frame["bank"]]==[replacement]
    assert bank_calls==[[seed],[replacement]]
    assert (studio.path(key)/"reference.npz").read_bytes()==original_baseline
    studio.review(key,{"action":"use","id":replacement,"use":False})
    no_questions=advance()
    assert no_questions["number"]==3 and no_questions["bank"]==[]
    assert bank_calls==[[seed],[replacement]]
    assert (studio.path(key)/"reference.npz").read_bytes()==original_baseline


@pytest.mark.parametrize("review_pending",[False,True])
def test_class_questions_use_training_contrasts_and_preserve_maps(tmp_path,modules,monkeypatch,review_pending):
    _,engine,server,_=modules
    from semantic_feature_discovery import ModelChoice
    from semantic_feature_discovery.models import Question
    studio=server.Studio(tmp_path/"studio")
    docs=[dict(id=f"{c}-{n}",title=c,label=c,split=split,words=4,text=f"Central words about {c} {split}.")
          for c in ("trains","rockets") for n,split in enumerate(("train","train","test"))]
    state=studio.new("Labeled corpus",docs,[])
    key=state["id"]
    seen=[]
    class Suite:
        question=ModelChoice("ollama","fake")
        @contextmanager
        def question_session(self,**_):
            def generate(examples,*,limit,mode,allow_empty):
                assert limit==2 and mode=="class_profile" and allow_empty
                assert all(" test." not in e["text"] for e in examples)
                yes=[e["id"] for e in examples if e["role"]=="target"]
                no=[e["id"] for e in examples if e["role"]=="contrast"]
                topic=next(e["label"] for e in examples if e["role"]=="target")
                assert len(yes)==len(no)==2
                seen.append(topic)
                return [Question(f"Is {topic} central?","Only consider the main topic.",tuple(yes),tuple(no)),
                        Question("Is the cited evidence reversed?","Bad citation.",tuple(no),tuple(yes))]
            yield generate
    monkeypatch.setattr(server,"model_suite",lambda _:Suite())
    if review_pending:
        frame=dict(number=0,selected=list(range(6)),train=[0,1,3,4],bank=[],
                   file="frame-"+"a"*32+".npz")
        state.update(frames=[frame],filters=engine.validated("filters"),
                     review={"questions":[],"merges":[],"round":1})
        server.write_json(studio.path(key)/"state.json",state)
    def run():
        studio.start(key,"class-questions",{"questions_per_class":2})
        for _ in range(200):
            result=studio.inspect(key)
            if result["job"]["status"]!="running":
                assert result["job"]["status"]=="complete",result["job"]
                return result
            time.sleep(.02)
        pytest.fail("Class question generation did not finish.")
    result=run()
    assert seen==["rockets","trains"]
    assert result["frames"]==state["frames"]
    bank=result["review"]["questions"] if review_pending else list(result["next_questions"].values())
    assert [q["target_class"] for q in bank]==["rockets","trains"]
    assert all(q["origin"]=="class question" and q["status"]=="ready" for q in bank)
    assert result["job"]["phase"]=="Added 2 class questions · 2 of 2 classes represented"
    result=run()
    assert result["job"]["phase"]=="Added 0 class questions · 0 of 2 classes represented"
    assert len(result["audit"])==2


@pytest.mark.parametrize("method,increment,review,expected",[
    ("density_tree",2,False,[5,7,9,11,13]),
    ("mst",2,True,[5,7,9,11,13]),
    ("density_tree",0,False,[5,5,5,5,5]),
    ("hdbscan",2,False,[5,5,5,5,5]),
])
def test_cluster_increment_in_batch_and_review_resume(tmp_path,modules,monkeypatch,method,increment,review,expected):
    _,engine,server,_=modules
    studio=server.Studio(tmp_path)
    key=studio.new("test corpus",[{"text":"Example"}],[])["id"]
    calls=[]
    completed=[]
    def perform(key,action,body,progress,publish):
        opts=engine.validated("cluster",body.get("cluster"))
        target=opts["n_clusters"]
        calls.append(target)
        if review and studio.state(key)["review"] is None:
            publish(review={"questions":[],"merges":[]})
        else:
            completed.append(target)
            publish(review=None)
        return "Done"
    monkeypatch.setattr(studio,"_perform",perform)
    cfg={"algorithm":method,"n_clusters":5,"n_clusters_increment":increment}
    def run(body):
        studio.start(key,"advance",body)
        for _ in range(100):
            snapshot=studio.state(key)
            if snapshot["job"]["status"]!="running":
                assert snapshot["job"]["status"]=="complete",snapshot["job"]
                return snapshot
            time.sleep(.01)
        pytest.fail("Batch did not settle.")
    snapshot=run({"round_count":5,"cluster":cfg})
    if review:
        for j,target in enumerate(expected):
            assert snapshot["review"] is not None
            assert snapshot["round_batch"]["completed"]==j
            assert snapshot["round_batch"]["cluster_schedule"]["n_clusters"]==5
            assert calls[-1]==target
            snapshot=run({})  # Resume without sending the count or cluster schedule.
        assert calls==[target for target in expected for _ in range(2)]
    else:
        assert calls==expected
    assert completed==expected
    assert studio.state(key)["job"]["status"]=="complete"
    assert not studio.state(key).get("round_batch")


def test_batch_cluster_increment_reports_infeasible_target(tmp_path,modules,monkeypatch):
    _,_,server,_=modules
    studio=server.Studio(tmp_path)
    key=studio.new("test corpus",[{"text":"Example"}],[])["id"]
    targets=[]
    def perform(key,action,body,progress,publish):
        target=body["cluster"]["n_clusters"]
        if target>7:
            raise ValueError("Only 7 documents are included.")
        targets.append(target)
        return "Done"
    monkeypatch.setattr(studio,"_perform",perform)
    studio.start(key,"advance",{"round_count":5,"cluster":{"n_clusters":5,"n_clusters_increment":2}})
    for _ in range(100):
        job=studio.state(key)["job"]
        if job["status"]!="running":
            break
        time.sleep(.01)
    assert targets==[5,7]
    assert job["status"]=="failed"
    assert job["phase"]=="Round 3 of 5 (target: 9 clusters): Only 7 documents are included."


def test_imste_redraw_uses_cpu_without_changing_active_discovery(tmp_path,modules,monkeypatch):
    _,engine,server,_=modules
    studio=server.Studio(tmp_path/"runs")
    state=studio.new("Redraw test",[
        {"id":str(i),"text":f"Word token{i} exemplar","title":str(i),"words":3,"label":None}
        for i in range(8)
    ],[])
    key=state["id"]
    layout_devices=[]
    class Embedder:
        def __init__(self, *, device="auto", n_components, **options):
            layout_devices.append(device)
            assert n_components==2
        def fit_transform(self,data):
            return data[:,:2]
    monkeypatch.setattr(engine,"IteratedMinimumSpanningTreeEmbedder",Embedder)
    options={section:engine.validated(section) for section in ("analysis","cluster","discovery","display")}
    studio._build_dataset_preview(studio.path(key),studio.docs(key),{},options,
                                  server.RoundProgress(["baseline","map"],lambda *a,**kw:None),state.update)
    state["job"]={"status":"running","phase":"Tuning the active round","started":time.time()}
    engine.write_json(studio.path(key)/"state.json",state)
    monkeypatch.setitem(studio.jobs,key,object())
    snapshot=studio.state(key)
    result=studio.redraw_preview(key,{"round":0,"display":{"method":"imste","num_tries":2}})
    assert len(result["coordinates"])==8
    assert layout_devices==["auto","cpu","cpu"]
    assert studio.state(key)==snapshot
    assert studio.inspect(key)["job"]["status"]=="running"
    assert not studio.redrawing


def test_umap_display_projects_without_using_imste_or_clusters(modules, monkeypatch):
    from types import SimpleNamespace
    import sys

    _, engine, _, _ = modules
    data=np.arange(18,dtype=float).reshape(6,3)
    coordinates=data[:,:2].copy()
    def umap(**options):
        assert options==dict(n_components=2,n_neighbors=5,min_dist=.25,metric="cosine",
                             random_state=42,n_jobs=1)
        def fit_transform(x):
            assert x is data
            return coordinates
        return SimpleNamespace(fit_transform=fit_transform)

    monkeypatch.setitem(sys.modules,"umap",SimpleNamespace(UMAP=umap))
    monkeypatch.setattr(engine,"layout",lambda *a:pytest.fail("UMAP must not call IMSTE"))
    monkeypatch.setattr(engine,"cluster",lambda *a,**kw:pytest.fail("UMAP display must not cluster"))
    updates=[]
    settings=engine.validated("display",dict(method="umap",umap_neighbors=15,
                                            umap_min_dist=.25,umap_metric="cosine"))
    np.testing.assert_array_equal(engine.display_layout(data,settings,42,lambda *a:updates.append(a),
                                  cluster_options=engine.validated("cluster")),coordinates)
    assert "UMAP" in updates[0][0] and updates[-1][1:]==(1,1)
    for key,value in [("umap_neighbors",1),("umap_min_dist",1.1),("umap_metric","invalid")]:
        with pytest.raises(ValueError,match=key):
            engine.validated("display",{key:value})
    with pytest.raises(ValueError,match="Invalid analysis"):
        engine.validated("analysis",{"method":"umap"})


@pytest.mark.parametrize("local",[False,True])
def test_hierarchical_density_retains_cross_basin_edges(modules,local):
    _, engine, _, _ = modules
    rng = np.random.default_rng(43)
    x = np.vstack([rng.normal(loc=(i * 40, 0, 0), size=(100, 3)) for i in range(3)])
    parent, distances = engine.hierarchical_density_tree(x, neighbors=8, density_neighbors=64 if local else None)
    rows = np.flatnonzero(parent >= 0)
    assert len(rows) == len(x) - 1
    np.testing.assert_allclose(distances[rows], np.linalg.norm(x[rows] - x[parent[rows]], axis=1))
    for i in range(len(x)):
        for _ in range(len(x)):
            i = parent[i]
            if i < 0:
                break
        else:
            pytest.fail("Cycle in density tree")
    assert np.sort(distances)[-2] > 30  # Impossible with only local 8-NN links.
    algorithm = "density_tree_hierarchical_local" if local else "density_tree_hierarchical"
    labels = engine.cluster(x, {"algorithm": algorithm, "n_clusters": 3, "mst_min_size": 50})
    np.testing.assert_array_equal(labels, np.repeat(np.arange(3), 100))
    assert engine.cluster_parameters({"algorithm": "density_tree_hierarchical"})["algorithm"] == "density_tree_hierarchical"


def test_hierarchical_density_exact_parameter_limit_and_duplicates(modules):
    _, engine, _, _ = modules
    x = np.random.default_rng(9).normal(size=(130, 3))
    p, w = engine.hierarchical_density_tree(x, opening=0, parent_eps=0, neighbors=4)
    exact_p, exact_w = engine.density_tree(x)
    np.testing.assert_array_equal(p, exact_p)
    np.testing.assert_allclose(w, exact_w)
    p, w = engine.hierarchical_density_tree(np.zeros((80, 3)), neighbors=4)
    assert p[0] == -1 and np.all((p[1:] >= 0) & (p[1:] < np.arange(1, 80)))
    np.testing.assert_array_equal(w, np.zeros(80))


def test_coarse_cut_reopens_edges_and_checks_minimum_size(modules):
    _, engine, _, _ = modules
    p = np.arange(12) - 1
    w = np.array([0, 100, 90, 80, 10, 6, 5, 4, 9, 3, 2, 1])
    calls = []
    labels = engine.cut_tree_coarse(p, w, 3, 4, initial_budget=2,
                                     progress=lambda text, *_: calls.append(text))
    assert len(calls) >= 2
    np.testing.assert_array_equal(labels, np.repeat(np.arange(3), 4))


def test_local_hierarchical_density_matches_exact_local_reference(modules, monkeypatch):
    _,engine,_,_=modules
    import hierarchical_density as tree
    from scipy.spatial.distance import cdist
    x=np.random.default_rng(12).normal(size=(150,3))
    d=cdist(x,x)
    np.fill_diagonal(d,np.inf)
    density=np.reciprocal(np.sort(d,axis=1)[:,:12]).sum(axis=1)
    order=np.lexsort((np.arange(len(x)),-density))
    expected=np.full(len(x),-1)
    for j,row in enumerate(order[1:],1):
        prefix=order[:j]
        expected[row]=prefix[np.argmin(d[row,prefix])]
    monkeypatch.setattr(tree,"_density",lambda *_:pytest.fail("Local mode must bypass global density"))
    parent,weights=engine.hierarchical_density_tree(x,density_neighbors=12,parent_eps=0)
    np.testing.assert_array_equal(parent,expected)
    nonroot=parent>=0
    np.testing.assert_allclose(weights[nonroot],d[np.flatnonzero(nonroot),parent[nonroot]])
    assert weights[~nonroot].tolist()==[0]
    tied,_=engine.hierarchical_density_tree(np.zeros((80,3)),density_neighbors=64)
    assert tied[0]==-1 and (tied[1:]>=0).all() and (tied[1:]<np.arange(1,80)).all()
