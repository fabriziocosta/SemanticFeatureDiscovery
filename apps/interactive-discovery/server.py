"""Run the dataset explorer locally: python apps/interactive-discovery/server.py."""
import argparse
import contextlib
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import parse_qs, urlencode, urlsplit
from uuid import uuid4
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))
sys.path.insert(0,str(ROOT))

import numpy as np
from scipy import sparse

from class_questions import class_question_packets, question_identity
from credentials import CredentialStore
from progress_timing import ProgressForecast
from corpus import MAX_UPLOAD, preview, read_directory, read_tgz, read_zip
from exploration import PATIENCE
from shortlist import candidate_mask
from engine import (
    DEFAULTS, MODEL_PRESETS, MODEL_WORKERS, TREE_METHODS, atomic_npz, bank_selection, blend, cluster, cluster_metrics, cluster_parameters, counted, decision_signature,
    display_layout, init_reference, layout, lexical_reference, load_json, model_suite, propose,
    fit_tfidf, load_retrieval, reference_blocks, save_retrieval,
    question_json, read_question, reference_signature, score, scoring_texts, validated, write_json,
)
from semantic_feature_discovery import ClusterSummarizer, __version__
from semantic_feature_discovery.features import feature_matrix
from semantic_feature_discovery.document_embeddings import embed_documents
from semantic_feature_discovery.models import summarize_score_cache

STATIC = Path(__file__).resolve().parent/"static"
ID = re.compile(r"^[a-f0-9]{32}$")


def supplied_class_count(documents):
    return len({label for doc in documents if (label:=doc.get("label"))})


@lru_cache(maxsize=64)
def saved_class_count(document_snapshot):
    # Older workspaces lack the count. Their corpus snapshot is immutable.
    try:
        return supplied_class_count(load_json(document_snapshot))
    except FileNotFoundError:
        # An older run can outlive an exported or moved dataset snapshot.
        return 0


@dataclass
class RoundProgress:
    """Report named phases without each operation knowing its position."""
    stages: list[str]
    report: Callable[..., None]

    def begin(self, stage, message):
        self.report(message, overall=(self.stages.index(stage)+1, len(self.stages)), stage=stage, plan=self.stages)

    def pause_at(self, stage):
        self.stages=self.stages[:self.stages.index(stage)+1]


@dataclass(frozen=True)
class RoundInputs:
    """Previous frame and its arrays, loaded together from the same workspace."""
    path: Path
    frame: dict
    reference: np.ndarray
    display_reference: np.ndarray
    display: np.ndarray
    analysis: np.ndarray
    features: np.ndarray
    cluster_labels: np.ndarray

    @property
    def seed(self):
        return self.frame["seed"]


class Cancelled(Exception):
    pass


def _path_token(value):
    if not isinstance(value,str) or not ID.fullmatch(value):
        raise ValueError("Invalid workspace ID.")
    return value



def dataset_archive_kind(name):
    name = name.lower()
    if name.endswith(".zip"):
        return "zip"
    if name.endswith((".tgz", ".tar.gz")):
        return "tgz"
    return None

class Studio:
    def __init__(self, root):
        self.root=Path(root).resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.jobs={}
        self.redrawing=set()
        self.credentials=CredentialStore(self.root)
        self.lock=threading.RLock()

    @staticmethod
    def sidecar(dataset):
        if dataset.is_dir():
            return dataset/".sfd"
        return dataset.with_name(f".{dataset.name}.sfd")

    def registered_locations(self):
        index=self.root/"dataset_locations.json"
        try:
            locations=load_json(index) if index.is_file() else []
        except ValueError:
            locations=[]
        return [Path(raw) for raw in locations if isinstance(raw,str) and Path(raw).is_absolute()]

    def stores(self):
        # The legacy root remains available for runs saved before dataset-local storage.
        return [self.root,*[p for p in self.registered_locations() if p.is_dir() and p.resolve()==p]]

    @staticmethod
    def _workspaces(store):
        for p in store.iterdir():
            if (ID.fullmatch(p.name) and not p.is_symlink() and p.is_dir() and
                not (p/"state.json").is_symlink() and (p/"state.json").is_file()):
                yield p

    def path(self, key):
        key=_path_token(key)
        for store in self.stores():
            p=store/key
            if (not p.is_symlink() and not (p/"state.json").is_symlink()
                and (p/"state.json").is_file()):
                return p
        raise FileNotFoundError("Workspace not found. Open its dataset if it moved.")

    def state(self,key):
        p=self.path(key)
        s=load_json(p/"state.json")
        if s["id"]!=key:
            raise ValueError("Workspace metadata does not match its folder.")
        extra=[f for f in (s.get("view"),s.get("planning")) if f]
        for artifact in [*s["frames"],*extra]:
            name=artifact["file"]
            if not re.fullmatch(r"(?:frame-[a-f0-9]{32}\.npz|view-[a-f0-9]{32}\.npy)",name):
                raise ValueError("Invalid workspace artifact name.")
            if (p/name).is_symlink():
                raise ValueError("Workspace artifacts cannot be links.")
        for frame in s["frames"]:
            if frame.get("titles"):
                name=frame["titles"]["file"]
                if not re.fullmatch(r"titles-[a-f0-9]{32}\.json",name) or (p/name).is_symlink():
                    raise ValueError("Invalid cluster title artifact.")
        profiles=[f["profiles"] for f in [*s["frames"],s.get("planning") or {}] if f.get("profiles")]
        if s.get("cluster_preview"):
            profiles.append(s["cluster_preview"])
        for profile in profiles:
            name=profile["file"]
            if not re.fullmatch(r"profiles-[a-f0-9]{32}\.json",name) or (p/name).is_symlink():
                raise ValueError("Invalid cluster profile artifact.")
        # Snapshots created before the method selector implicitly used HDBSCAN.
        for frame in [*s["frames"], *([s["planning"]] if s.get("planning") else [])]:
            if "options" in frame:
                frame["options"].setdefault("cluster", {}).setdefault("algorithm", "hdbscan")
        if s["frames"] and "options" in s["frames"][-1]:
            s.setdefault("options", {}).setdefault("cluster", {}).setdefault(
                "algorithm", s["frames"][-1]["options"]["cluster"]["algorithm"])
        if any((p/name).is_symlink() for name in ("documents.json","lexical.npz","reference.npz")):
            raise ValueError("Workspace artifacts cannot be links.")
        return s

    @staticmethod
    def browse_dataset(raw=None):
        """List only visible folders and supported archives for the local dataset picker."""
        if raw is None or raw=="":
            folder=Path.home().resolve()
        else:
            if not isinstance(raw,str) or not (raw.startswith("~") or Path(raw).is_absolute()):
                raise ValueError("Enter an absolute folder path.")
            folder=Path(raw).expanduser().resolve(strict=True)
            if folder.is_file() and dataset_archive_kind(folder.name):
                folder=folder.parent
        if not folder.is_dir():
            raise ValueError("Choose a folder to browse.")
        entries=[]
        with os.scandir(folder) as children:
            for child in children:
                if child.name.startswith("."):
                    continue
                if child.is_dir(follow_symlinks=False):
                    kind="folder"
                elif child.is_file(follow_symlinks=False) and (archive_kind:=dataset_archive_kind(child.name)):
                    kind=archive_kind
                else:
                    continue
                entries.append({"name":child.name,"path":child.path,"kind":kind})
        entries.sort(key=lambda e:(e["kind"]!="folder",e["name"].casefold(),e["name"]))
        return {"path":str(folder),"parent":str(folder.parent) if folder.parent!=folder else None,
                "entries":entries[:1000],"truncated":len(entries)>1000}

    def open_dataset(self, raw):
        if not isinstance(raw,str) or not raw.strip():
            raise ValueError("Enter the path to a local folder, ZIP or TGZ.")
        raw=raw.strip()
        if not (raw.startswith("~") or Path(raw).is_absolute()):
            raise ValueError("Enter an absolute path to a local folder, ZIP or TGZ.")
        dataset=Path(raw).expanduser().resolve(strict=True)
        if dataset.is_dir():
            docs,warnings=read_directory(dataset)
        elif dataset.is_file() and (kind:=dataset_archive_kind(dataset.name)):
            with dataset.open("rb") as f:
                docs,warnings=(read_zip if kind=="zip" else read_tgz)(f.read(MAX_UPLOAD+1))
        else:
            raise ValueError("Choose a folder of text files, a ZIP, or a TGZ archive.")
        digest=hashlib.sha256(b"sfd-dataset-v1\0")
        for doc in docs:
            digest.update(json.dumps(doc,ensure_ascii=False,sort_keys=True).encode("utf-8")+b"\x00")
        fingerprint=digest.hexdigest()
        store=self.sidecar(dataset)
        if store.is_symlink():
            raise ValueError("The dataset cache folder cannot be a link.")
        with self.lock:
            store.mkdir(mode=0o700,exist_ok=True)
            index=self.root/"dataset_locations.json"
            locations=self.registered_locations()
            if store not in locations:
                write_json(index,[str(p) for p in [*locations,store]])
            existing=[]
            for p in self._workspaces(store):
                try:
                    state=self.state(p.name)
                except (ValueError,KeyError,TypeError):
                    continue
                if state.get("dataset_fingerprint")==fingerprint:
                    existing.append(state)
            if existing:
                # Prefer a completed analysis over an unprocessed/cancelled filter snapshot.
                state=max(existing,key=lambda s:(bool(s["frames"]),s["created"]))
                state.update(dataset_path=str(dataset),name=dataset.name,warnings=warnings[:30],
                             class_count=supplied_class_count(docs))
                write_json(store/state["id"]/"state.json",state)
                return self.inspect(state["id"]),True
            return self.new(dataset.name,docs,warnings,store=store,dataset_path=str(dataset),
                            fingerprint=fingerprint),False

    def new_run(self, key):
        """Open a clean run from the same saved corpus, sharing only reusable caches."""
        with self.lock:
            source=self.path(key)
            state=self.state(key)
            return self.new(state["name"],[],state["warnings"],source=source,
                            carry_manual_questions=False)

    def new(self,name,docs,warnings,source=None,*,store=None,dataset_path=None,fingerprint=None,
            carry_manual_questions=True):
        source_state=self.state(source.name) if source is not None else None
        if source_state:
            store=source.parent
            dataset_path=source_state.get("dataset_path")
            fingerprint=source_state.get("dataset_fingerprint")
        path=(store or self.root)/uuid4().hex
        path.mkdir(mode=0o700)
        if source is not None:
            try:
                os.link(source/"documents.json",path/"documents.json")
            except OSError:
                shutil.copyfile(source/"documents.json",path/"documents.json")
        else:
            write_json(path/"documents.json",docs)
        state={"id":path.name,"name":str(name)[:120],"created":time.time(),
               "count":source_state["count"] if source_state else len(docs),
               "warnings":warnings[:30],"frames":[],"review":None,"audit":[],"view":None,
               "job":{"status":"idle","phase":""}}
        if source is not None:
            state["source"]=source.name
            state["class_count"]=(source_state["class_count"] if "class_count" in source_state
                                  else saved_class_count(source/"documents.json"))
        else:
            state["class_count"]=supplied_class_count(docs)
        if source_state and carry_manual_questions:
            last=source_state["frames"][-1] if source_state["frames"] else {}
            entries=[*last.get("bank",[]),*(source_state.get("review") or {}).get("questions",[]),
                     *source_state.get("next_questions",{}).values()]
            state["next_questions"]={q["id"]:q for q in entries
                                      if q.get("origin") in {"manual question","manual edit","class question"}}
            state["next_questions"]={i:q for i,q in state["next_questions"].items() if q["status"]=="ready"}
        if dataset_path:
            state.update(dataset_path=dataset_path,dataset_fingerprint=fingerprint)
        else:
            state["cache_id"]=source_state.get("cache_id",source.name) if source_state else path.name
        write_json(path/"state.json",state)
        return state

    @staticmethod
    def dataset_identity(state):
        if fingerprint:=state.get("dataset_fingerprint"):
            return ("dataset",fingerprint)
        return ("legacy",state.get("cache_id",state["id"]))

    def listing(self, related_to=None):
        with self.lock:
            out=[]
            stores=self.stores() if related_to is None else [self.path(related_to).parent]
            identity=None if related_to is None else self.dataset_identity(self.state(related_to))
            for store in stores:
                for p in self._workspaces(store):
                    try:
                        s=self.state(p.name)
                        if identity is None or self.dataset_identity(s)==identity:
                            out.append({k:s[k] for k in ("id","name","created","count")})
                    except (OSError,TypeError,KeyError,ValueError):
                        continue
            return sorted(out,key=lambda d:-d["created"])

    def docs(self,key):
        docs=load_json(self.path(key)/"documents.json")
        s=self.state(key)
        if s.get("filters",{}).get("folder_labels"):
            from corpus import with_labels
            docs=with_labels(docs,True)
        return docs

    def preview(self,key,opts):
        docs=load_json(self.path(key)/"documents.json")
        _,_,result=preview(docs,validated("filters",opts))
        result.pop("train");result.pop("test")
        return result

    def cache_path(self, state):
        store=self.path(state["id"]).parent
        if store==self.root:
            return self.root/f"cache-{_path_token(state.get('cache_id',state['id']))}.sqlite"
        path=store/"scores.sqlite"
        if any(Path(str(path)+suffix).is_symlink() for suffix in ("","-wal","-shm","-journal")):
            raise ValueError("Dataset score cache files cannot be links.")
        return path

    def estimate(self,key,body):
        s=self.state(key)
        if not s["review"]:
            raise ValueError("Propose a bank before checking the cache.")
        opts=validated("discovery",body)
        current=self._frame(s)
        docs=self.docs(key)
        selected=[docs[i] for i in current["selected"]]
        bank=[read_question(q) for q in bank_selection(s["review"]["questions"],opts["question_cap"])]
        if opts["scoring_mode"]!="exhaustive":
            return {"pair_budget":min(len(selected),opts["scoring_top_k"])*len(bank)}
        backend=model_suite(opts).decision_backend()
        try:
            return summarize_score_cache(backend,scoring_texts(selected),bank,cache_path=self.cache_path(s))
        finally:
            backend.close()

    def frame(self,key,num=None):
        state=self.state(key)
        return self._frame(state,num)

    @staticmethod
    def _frame(state,num=None):
        if not state["frames"]:
            raise ValueError("Build a baseline map first.")
        if num is None:
            return state["frames"][-1]
        for r in state["frames"]:
            if r["number"]==num:
                return r
        raise FileNotFoundError("Round not found.")

    @staticmethod
    def _write_cluster_profiles(path, rows, docs, labels, analysis, features, bank, discovery):
        count=discovery["title_representatives"]
        builder=ClusterSummarizer(representatives=count)
        profiles=builder.summarize(labels,features,bank,[docs[i] for i in rows],
                                   rows=rows,geometry=None if bank else analysis)
        file=f"profiles-{uuid4().hex}.json"
        write_json(path/file,{"profiles":profiles})
        return {"file":file,"representatives":count}

    def redraw_preview(self,key,body):
        """Redraw a saved frame without changing the worker or any artifacts."""
        if type(body.get("round")) is not int:
            raise ValueError("Choose a saved round to redraw.")
        settings=validated("display",body.get("display"))
        with self.lock:
            if key in self.redrawing:
                raise ValueError("A map redraw is already in progress.")
            snapshot=self.state(key)
            frame=self._frame(snapshot,body["round"])
            self.redrawing.add(key)
        try:
            inputs=self._load_round_inputs(self.path(key),{**snapshot,"frames":[frame]},frame["options"])
            # Redraws can overlap discovery. PyTorch MPS cannot safely synchronize
            # concurrent IMSTE fits from different threads in this process.
            if settings["method"]=="imste":
                settings={**settings,"device":"cpu"}
            coordinates=display_layout(
                blend(inputs.display_reference,inputs.features,frame["options"]["analysis"].get("alpha",.5)),
                settings,inputs.seed,lambda *_: None,
                labels=inputs.cluster_labels if frame["clustered"] else None,
                cluster_options=frame["options"]["cluster"])
            return {"number":frame["number"],"source_file":frame["file"],"coordinates":coordinates.tolist()}
        finally:
            with self.lock:
                self.redrawing.discard(key)

    def cluster_preview(self,key):
        state=self.state(key)
        item=state.get("cluster_preview") if state["job"]["status"] in {"running","cancelling"} else None
        if not item:
            return None
        profiles=load_json(self.path(key)/item["file"])["profiles"]
        return {**item,"cluster_profiles":profiles}

    def view(self,key,num=None):
        state=self.state(key)
        frame=self._frame(state,num)
        docs=self.docs(key)
        with np.load(self.path(key)/frame["file"]) as data:
            points=data["display"]
            if state["view"] and state["view"]["number"]==frame["number"]:
                points=np.load(self.path(key)/state["view"]["file"])
            points=points.tolist()
            clusters=data["clusters"].tolist()
        profiles=frame.get("titles") or frame.get("profiles")
        return {"points": [{"row":i,"id":docs[i]["id"],"title":docs[i]["title"],"label":docs[i]["label"],
                            "words":docs[i].get("words"),"cluster":clusters[j],"x":points[j][0],"y":points[j][1]}
                           for j,i in enumerate(frame["selected"])],
                "number":frame["number"],"lexical_preview":bool(frame.get("lexical_preview")),
                "clustered":frame["clustered"],"metrics":frame["metrics"],
                "bank":frame["bank"],
                "cluster_profiles":(load_json(self.path(key)/profiles["file"])["profiles"]
                                    if profiles else [])}

    def document(self,key,i,num=None):
        docs=self.docs(key)
        if not 0<=i<len(docs):
            raise FileNotFoundError("Document not found.")
        result=dict(docs[i])
        state=self.state(key)
        if state["frames"]:
            frame=self._frame(state,num)
            if i in frame["selected"]:
                with np.load(self.path(key)/frame["file"]) as data:
                    position=frame["selected"].index(i)
                    features=data["features"][position]
                    checked=data["checked"][position] if "checked" in data else None
                    result["features"]=[{"text":q["text"],"applicability":float(a) if np.isfinite(a) else None,
                                         "product":float(b) if np.isfinite(b) else None,
                                         **({"checked":bool(checked[j])} if checked is not None else {})}
                                        for j,(q,a,b) in enumerate(zip(frame["bank"],features[::2],features[1::2]))]
        return result

    def inspect(self,key):
        with self.lock:
            s=self.state(key)
            active=key in self.jobs
            if "class_count" not in s:
                s["class_count"]=saved_class_count(self.path(key)/"documents.json")
        if active:
            s["job"]["elapsed"]=max(0.,time.time()-s["job"]["started"])
        if not active and s["job"]["status"] in {"running","cancelling"}:
            s["job"]={"status":"interrupted","phase":"Reopen the last result or resume the same work."}
        if s["review"]:
            bank=bank_selection(s["review"]["questions"],100)
            s["review"]["upper_bound_score_pairs"]=len(self._frame(s)["selected"])*len(bank)
        return s

    def delete(self,key):
        with self.lock:
            if key in self.jobs or key in self.redrawing:
                raise ValueError("Wait for the redraw or cancel the running work before deleting this workspace.")
            state=self.state(key)
            cache=self.cache_path(state)
            path=self.path(key)
            shutil.rmtree(path)
            if path.parent==self.root and not any(
                self.cache_path(self.state(row["id"]))==cache for row in self.listing()
            ):
                for file in (cache,Path(str(cache)+"-wal"),Path(str(cache)+"-shm")):
                    file.unlink(missing_ok=True)

    @staticmethod
    def _draft_question(body, *, rewrite=False):
        text, rule=body.get("text",""),body.get("decision_rule","")
        if not isinstance(text,str) or not isinstance(rule,str):
            raise ValueError("Enter the question and evidence rule as text.")
        text,rule=text.strip(),rule.strip()
        if not text or max(len(text),len(rule))>4000:
            raise ValueError("Enter a question of up to 4,000 characters.")
        if not rewrite:
            if not text.endswith("?"):
                raise ValueError("Enter a yes/no question ending with a question mark.")
            rule=rule or ("Yes if the document gives clear evidence for the question. "
                          "No if it gives clear evidence against it. Use insufficient evidence "
                          "when the document does not settle the question.")
        return read_question({"text":text,"decision_rule":rule})

    def rewrite_question(self,key,body):
        self.path(key)
        with self.lock:
            if self.jobs:
                raise ValueError("Wait for the current run before using the AI rewrite.")
        draft=self._draft_question(body,rewrite=True)
        suite=model_suite(validated("discovery",body.get("discovery")))
        result=suite.polish_question(draft,api_key=self.credentials.key(suite.question.provider))
        if result is None:
            raise ValueError("The model didn't return a usable rewrite. Your draft is unchanged.")
        return question_json(self._draft_question(question_json(result)))

    def review(self,key,body):
        path=self.path(key)
        with self.lock:
            if key in self.jobs:
                raise ValueError("Wait for the current job before editing questions.")
            state=self.state(key)
            proposal=state["review"]
            pending=proposal is not None
            action=body.get("action")
            if pending:
                bank=proposal["questions"]
                by_id={item["id"]:item for item in bank}
            else:
                frame=state["frames"][-1] if state["frames"] else {}
                history=(frame.get("candidate_review") or {}).get("questions",[])
                if action not in {"add","use","edit"}:
                    raise ValueError("Prepare a question bank before reviewing it.")
                choices=state.setdefault("next_questions",{})
                by_id={item["id"]:dict(item) for item in [*history,*frame.get("bank",[])]}
                selected={item["id"] for item in frame.get("bank",[])}
                for item in by_id.values():
                    item["status"]="ready" if item["id"] in selected else "excluded"
                by_id.update(choices)
            if action=="add":
                draft=self._draft_question(body)
                if draft.id in by_id:
                    raise ValueError("That exact question and rule already exist.")
                entry=question_json(draft,status="ready",priority=2,pinned=False,
                                    origin="manual question",utility=0.)
                if pending:
                    bank.append(entry)
                else:
                    choices[entry["id"]]=entry
                state["audit"].append(dict(entry,action="add",at=time.time()))
                write_json(path/"state.json",state)
                return state
            q=by_id.get(body.get("id"))
            if q is None:
                raise ValueError("Question not found in the review bank.")
            if action=="use":
                use=body.get("use")
                if type(use) is not bool:
                    raise ValueError("Use must be on or off.")
                q.update(status="ready" if use else "removed",priority=1 if use else 0,
                         pinned=bool(use and q.get("pinned")))
                if not pending:
                    choices[q["id"]]=q
            elif action=="merge":
                merge=next((m for m in proposal["merges"] if m["replacement"]==q["id"]),None)
                if merge is None:
                    raise ValueError("This question has no validated merge.")
                originals=[item for item in bank if item["id"] in merge["originals"] and item is not q]
                if any(item.get("pinned") for item in originals):
                    raise ValueError("Unpin the original questions before accepting their merge.")
                for item in originals:
                    item.update(status="removed",pinned=False)
                    state["audit"].append(dict(item,action="merged_into",replacement=q["id"]))
                q.update(status="ready",priority=1)
            elif action=="promote":
                q.update(priority=1)
            elif action=="demote":
                q.update(priority=-1,pinned=False)
            elif action=="pin":
                q.update(pinned=not q.get("pinned",False),status="ready")
            elif action=="remove":
                q.update(status="removed",pinned=False)
            elif action=="restore":
                q.update(status="ready",priority=0)
            elif action=="edit":
                new=self._draft_question(body)
                if new.id==q["id"]:
                    return state
                if new.id in by_id:
                    raise ValueError("That exact question and rule already exist.")
                edited=question_json(new,status="ready" if q["status"]=="ready" else "removed",
                                     priority=q.get("priority",0),pinned=q.get("pinned",False),
                                     origin="manual edit",previous_id=q["id"],utility=0.)
                q.update(status="removed",pinned=False)
                if pending:
                    bank.append(edited)
                else:
                    choices[q["id"]]=q
                    choices[edited["id"]]=edited
                state["audit"].append(dict(edited,action="revision",at=time.time()))
            else:
                raise ValueError("Invalid review action.")
            state["audit"].append(dict(q,action=action,at=time.time()))
            write_json(path/"state.json",state)
            return state

    def start(self,key,action,body):
        path=self.path(key)
        if action not in {"dataset-preview","baseline","display","cluster","features","round","advance","titles","class-questions"}:
            raise ValueError("Unknown action.")
        count=body.get("round_count",1) if action=="advance" else 1
        if type(count) is not int or not 1<=count<=20:
            raise ValueError("Choose between 1 and 20 rounds.")
        with self.lock:
            if key in self.jobs:
                raise ValueError("This workspace is already running a job.")
            if self.jobs:
                raise ValueError("Another workspace is using the local worker. Wait or cancel it first.")
            s=self.state(key)
            preview_only=bool(s["frames"] and s["frames"][-1].get("lexical_preview"))
            if action=="dataset-preview" and s["frames"]:
                raise ValueError("This workspace already has a map.")
            changed_filters=(action=="advance" and "filters" in body and s.get("filters")
                             and validated("filters",body["filters"])!=validated("filters",s["filters"]))
            changed_reference=False
            if action=="advance" and s["frames"] and not preview_only:
                defaults=s.get("options",{})
                analysis=validated("analysis",body.get("analysis",defaults.get("analysis")))
                discovery=validated("discovery",body.get("discovery",defaults.get("discovery")))
                changed_reference=(reference_signature(analysis,discovery)!=s.get("reference")
                                   or not (path/"reference.npz").is_file())
            if s["frames"] and not preview_only and (action=="baseline" or changed_filters or changed_reference):
                # Carry current choices into the new snapshot when the request omits them.
                body={**s.get("options",{}),"filters":s.get("filters"),**body}
                s=self.new(s["name"],[],s["warnings"],source=path)
                key=s["id"]
                path=self.path(key)
            if action in {"features","round"} and s["frames"] and (
                    (s.get("reference") or {}).get("kind") not in {"hybrid","lexical_only"} or not (path/"reference.npz").is_file()):
                raise ValueError("Choose Next to build the text baseline first.")
            completed=0
            schedule=None
            if action=="advance":
                pending=s.pop("round_batch",None)
                if pending and s["review"]:
                    count,completed=pending["count"],pending["completed"]
                    schedule=pending.get("cluster_schedule")
                if count>1 and schedule is None:
                    opts=validated("cluster",body.get("cluster",s.get("options",{}).get("cluster")))
                    if opts["algorithm"] in TREE_METHODS and opts["n_clusters_increment"]:
                        schedule=opts
                if schedule:
                    final=schedule["n_clusters"]+(count-1)*schedule["n_clusters_increment"]
                    if final>25_000:
                        raise ValueError(f"The last round targets {final:,} clusters. "
                                         "Choose a smaller starting count, increment, or number of rounds.")
            stop=threading.Event()
            self.jobs[key]=stop
            s.pop("question_preview",None)
            s.pop("cluster_preview",None)
            s["job"]={"status":"running","action":action,"phase":"Starting","started":time.time()}
            if action in {"advance","features","round"}:
                s["job"]["discovery_round"]=s["frames"][-1]["number"]+1 if s["frames"] else 1
            if count>1:
                s["job"].update(round_index=completed+1,round_count=count)
            write_json(path/"state.json",s)
            thread=threading.Thread(target=self._worker,args=(key,action,body,stop,count,completed,schedule),daemon=True)
            thread.start()
        return s

    def cancel(self,key):
        with self.lock:
            if key not in self.jobs:
                raise ValueError("No running job to cancel.")
            self.jobs[key].set()
            path=self.path(key)
            s=self.state(key)
            s["job"]["status"]="cancelling"
            write_json(path/"state.json",s)

    def _worker(self,key,action,body,stop,count=1,completed=0,schedule=None):
        path=self.path(key)
        last=0.
        step=None
        initial=self.state(key)
        model_opts=body.get("discovery",initial.get("options",{}).get("discovery"))
        if not isinstance(model_opts,dict):
            model_opts={}
        identity=[model_opts.get("profile","ollama"),model_opts.get("tier","fast"),model_opts.get("workers")]
        saved_history=initial.get("progress_history") or {}
        discovery_job=action in {"advance","features","round"}
        forecast=ProgressForecast(
            saved_history.get("rounds",[]) if discovery_job and saved_history.get("models")==identity else [],
            manual_review=discovery_job and model_opts.get("review_questions",False))
        def progress(phase,done=None,total=None, *, overall=None, stage=None, plan=None):
            nonlocal last,step
            if stop.is_set():
                raise Cancelled()
            tick=time.monotonic()
            current=(phase,total,overall)
            if current!=step:
                step=current
            elif done not in (None,0,total) and tick-last<.35:
                return
            last=tick
            eta,estimates=forecast.report(tick,phase,done,total,stage=stage,plan=plan)
            now=time.time()
            with self.lock:
                s=self.state(key)
                s["job"].update(phase=phase,done=done,total=total,eta=eta,
                                finish_estimates={scope:now+seconds for scope,seconds in estimates.items() if seconds is not None},
                                manual_review_eta=forecast.manual_review,elapsed=now-s["job"]["started"],
                                phase_durations=dict(forecast.durations))
                if overall is not None:
                    index,count=overall
                    s["job"].update(phase_index=index,phase_count=count,phases_done=index-1,phase_key=stage,phase_plan=plan)
                write_json(path/"state.json",s)
        def publish(**patch):
            with self.lock:
                if stop.is_set():
                    raise Cancelled()
                s=self.state(key)
                s.update(patch)
                write_json(path/"state.json",s)
        try:
            message=None
            for index in range(completed,count):
                forecast.begin_round(index,count)
                target=None if schedule is None else schedule["n_clusters"]+index*schedule["n_clusters_increment"]
                round_body=body if target is None else {**body,"cluster":{**schedule,"n_clusters":target}}
                if count>1:
                    with self.lock:
                        s=self.state(key)
                        number=s["frames"][-1]["number"]+1 if s["frames"] else 1
                        opening="Starting round" if target is None else f"Target: {counted(target,'cluster')}"
                        s["job"].update(round_index=index+1,discovery_round=number,phase=opening,
                                        done=None,total=None,eta=None,finish_estimates={},
                                        phase_index=0,phase_count=0,phases_done=0,phase_key=None,phase_plan=[],phase_durations={})
                        write_json(path/"state.json",s)
                try:
                    message=self._perform(key,action,round_body,progress,publish)
                except ValueError as exc:
                    if target is None:
                        raise
                    raise ValueError(f"Round {index+1} of {count} (target: {counted(target,'cluster')}): {exc}") from exc
                if action=="advance" and self.state(key)["review"]:
                    if count>1:
                        batch={"count":count,"completed":index}
                        if schedule is not None:
                            batch["cluster_schedule"]=schedule
                        publish(round_batch=batch)
                    break
                if discovery_job and self.state(key)["frames"]:
                    forecast.finish_round(time.monotonic())
                    if forecast.history:
                        publish(progress_history={"models":identity,"rounds":forecast.history})
                if self.state(key)["frames"]:
                    completed_frame=self.state(key)["frames"][-1]
                    winding=(completed_frame.get("candidate_review") or {}).get("exploration") or {}
                    if winding.get("quiet_rounds",0)>=PATIENCE and index+1<count:
                        message=self._round_summary(
                            f"Paused after {index+1} of {count} rounds: no new validated distinctions kept "
                            f"for {PATIENCE} rounds",completed_frame)
                        break
            status,msg="complete",message or "Ready"
        except Cancelled:
            status,msg="cancelled","Cancelled; the previous completed map is still available."
        except Exception as exc:
            status,msg="failed",str(exc)[:450] if isinstance(exc,ValueError) else f"Job failed: {type(exc).__name__}"
            if not isinstance(exc,ValueError):
                import traceback
                traceback.print_exc()
        finally:
            with self.lock:
                s=self.state(key)
                s.pop("question_preview",None)
                s.pop("cluster_preview",None)
                s["job"].update(status=status,phase=msg,elapsed=time.time()-s["job"]["started"])
                if status=="complete" and "phase_count" in s["job"]:
                    forecast.finish_stage(time.monotonic())
                    s["job"]["phases_done"]=s["job"]["phase_count"]
                    s["job"]["phase_durations"]=dict(forecast.durations)
                write_json(path/"state.json",s)
                self.jobs.pop(key,None)

    def _title_clusters(self,key,body,progress,publish):
        state=self.state(key)
        number=body.get("round")
        if number is not None and type(number) is not int:
            raise ValueError("Choose a valid round to title.")
        frame=self._frame(state,number)
        if not frame["clustered"] or not frame["bank"]:
            raise ValueError("Choose a completed semantic round with clusters and question features.")
        discovery=validated("discovery",body.get("discovery",state.get("options",{}).get("discovery")))
        summarizer=ClusterSummarizer(representatives=body.get("representatives",discovery["title_representatives"]))
        suite=model_suite(discovery)
        path=self.path(key)
        signature={"representation":frame["file"],"representatives":summarizer.representatives,
                   "provider":suite.question.provider,"model":suite.question_model,"version":2}
        saved=frame.get("titles")
        if saved and saved["signature"]==signature and (path/saved["file"]).is_file():
            return f"Cluster titles already saved for round {frame['number']}."
        docs=self.docs(key)
        rows=frame["selected"]
        selected=[docs[i] for i in rows]
        # Do not send source titles or supplied labels to the title generator.
        scoring=scoring_texts(selected)
        prompt_docs={i:dict(text=t) for i,t in zip(rows,scoring,strict=True)}
        progress(f"Summarizing {counted(len(frame['bank']),'question')} across {counted(len(rows),'document')}")
        draft=frame.get("profiles")
        if draft and draft["representatives"]==summarizer.representatives:
            profiles=load_json(path/draft["file"])["profiles"]
        else:
            with np.load(path/frame["file"]) as matrix:
                profiles=summarizer.summarize(matrix["clusters"],matrix["features"],frame["bank"],selected,rows=rows)
        if not profiles:
            raise ValueError("This round has no assigned clusters to title.")
        with suite.cluster_title_session(api_key=self.credentials.key(suite.question.provider)) as generate:
            summarizer.title_profiles(profiles,prompt_docs,generate,
                                      lambda done,total: progress(f"Inducing titles for {counted(total,'cluster')} · {done:,} complete",done,total))
        file=f"titles-{uuid4().hex}.json"
        write_json(path/file,{"signature":signature,"profiles":profiles})
        frames=[{**f,"title_failed":False,"titles":{"signature":signature,"file":file}} if f["number"]==frame["number"] else f
                for f in state["frames"]]
        publish(frames=frames)
        return f"Saved titles for {len(profiles)} clusters in round {frame['number']}."

    def _add_class_questions(self,key,state,body,options,phases,publish):
        limit=body.get("questions_per_class",3)
        if type(limit) is not int or not 1<=limit<=8:
            raise ValueError("Choose 1 to 8 questions per class.")
        discovery=options["discovery"]
        suite=model_suite(discovery)
        docs=load_json(self.path(key)/"documents.json")
        review=state.get("review")
        frame=state["frames"][-1] if state["frames"] else {}
        saved=state.get("filters")
        filters=validated("filters",saved if review else body.get("filters",saved))
        phases.begin("prepare",f"Finding labeled training examples in {counted(len(docs),'document')}")
        if review:
            docs=self.docs(key)
            rows=frame["train"]
        else:
            docs,_,summary=preview(docs,filters)
            rows=summary["train"]
        packets=list(class_question_packets(docs,scoring_texts(docs),rows))
        history=(frame.get("candidate_review") or {}).get("questions",[])
        queued=dict(state.get("next_questions",{}))
        bank=list(review["questions"]) if review else []
        existing=[*frame.get("bank",[]),*history,*bank,*queued.values(),*state["audit"]]
        seen={question_identity(q["text"]) for q in existing if q.get("text")}
        entries=[]
        represented=set()
        count=len(packets)
        phases.begin("questions",f"Preparing {counted(limit,'question')} per class · {counted(count,'class','classes')}")
        with suite.question_session(api_key=self.credentials.key(suite.question.provider)) as generate:
            for j,(name,examples) in enumerate(packets):
                phases.report(f"Writing questions for class {j+1:,} of {count:,} · {counted(len(entries),'draft')} kept",j,count)
                target={example["id"] for example in examples if example["role"]=="target"}
                contrast={example["id"] for example in examples if example["role"]=="contrast"}
                before=len(entries)
                for q in generate(examples,limit=limit,mode="class_profile",allow_empty=True)[:limit]:
                    identity=question_identity(q.text)
                    if not identity or identity in seen or not q.yes_ids or not q.no_ids:
                        continue
                    if not set(q.yes_ids)<=target or not set(q.no_ids)<=contrast:
                        continue
                    seen.add(identity)
                    represented.add(name)
                    entries.append(question_json(q,status="ready",priority=2,pinned=False,
                                                 origin="class question",target_class=name,utility=0.))
                if len(entries)>before:
                    publish(question_preview={"round":review["round"] if review else frame.get("number",0)+1,
                                              "questions":entries})
        phases.report(f"Generated {counted(len(entries),'distinct draft')} from {counted(count,'class','classes')}",count,count)
        if entries:
            added={"review":{**review,"questions":bank+entries}} if review else {
                "next_questions":{**queued,**{q["id"]:q for q in entries}}}
            publish(**added,audit=[*state["audit"],*(dict(q,action="add",at=time.time()) for q in entries)])
        return (f"Added {counted(len(entries),'class question')} · "
                f"{len(represented):,} of {counted(count,'class','classes')} represented")

    def _perform(self, key, action, body, progress, publish):
        state=self.state(key)
        saved=state.get("options",{})
        options={section:validated(section,body.get(section,saved.get(section)))
                 for section in ("display","analysis","cluster","discovery")}
        if action in {"advance","baseline","features","round"} and (
                options["discovery"]["scoring_mode"]=="hybrid" and options["discovery"]["scoring_semantic_weight"]
                and options["analysis"]["reference_kind"]=="lexical_only"):
            raise ValueError("Hybrid scoring requires the hybrid text baseline.")
        first_round=action=="advance" and (not state["frames"] or state["frames"][-1].get("lexical_preview"))
        pause_for_review=(options["discovery"]["review_questions"]
                          and not state["review"] and action!="round")
        phases=self._round_progress(action, first_round, pause_for_review, progress)

        if action=="class-questions":
            return self._add_class_questions(key,state,body,options,phases,publish)

        if action=="titles":
            frame=self._frame(state,body.get("round"))
            phases.begin("titles",f"Preparing titles for {counted(frame['metrics'].get('clusters',0),'cluster')}")
            return self._title_clusters(key,body,progress,publish)

        docs=self.docs(key)
        if action=="dataset-preview":
            return self._build_dataset_preview(self.path(key),docs,body,options,phases,publish)
        if action=="baseline" or first_round:
            self._build_baseline(self.path(key),state,docs,body,options,phases,publish)
            if action=="baseline":
                return f"Baseline ready · {counted(len(self._frame(self.state(key))['selected']),'document')}"
            state=self.state(key)
            docs=self.docs(key)  # Applying filters can change how labels are read.

        inputs=self._load_round_inputs(self.path(key),state,options)
        if action=="display":
            return self._redraw_map(inputs,state,options,phases,publish)

        phase="cluster" if action=="cluster" else "prepare"
        phases.begin(phase,f"Preparing analysis for {counted(len(inputs.frame['selected']),'document')}")
        inputs=self._prepare_analysis(inputs,state,docs,action,options,phases,publish)
        if action=="cluster":
            return (f"Clustered {counted(len(inputs.frame['selected']),'document')} "
                    f"· {counted(inputs.frame['metrics']['clusters'],'cluster')}")

        state=self.state(key)
        review, paused=self._prepare_review(state,inputs,docs,action,options,phases,publish)
        if paused:
            ready=sum(q["status"]=="ready" for q in review["questions"])
            return f"Review {counted(len(review['questions']),'question')} · {ready:,} ready to use"
        questions=bank_selection(review["questions"],options["discovery"]["question_cap"])
        scorer=decision_signature(options["discovery"])
        unchanged=self._reuse_unchanged_map(state,inputs,options,review,questions,scorer,phases,publish)
        if unchanged:
            complete=f"Round {unchanged['number']} complete. No new validated distinctions kept; map unchanged"
            if unchanged["bank"]:
                return self._finish_round(key,state,unchanged,options["discovery"],phases,publish,complete=complete)
            return self._round_summary(complete,unchanged)
        frame=self._score_and_save_round(state,inputs,docs,options,review,questions,scorer,phases,publish)
        return self._finish_round(key,state,frame,options["discovery"],phases,publish)

    @staticmethod
    def _round_progress(action, first_round, pause_for_review, progress):
        stages={"dataset-preview":["baseline","map"],"baseline":["baseline"],"display":["map","save"],
                "cluster":["cluster"],"titles":["titles"],"class-questions":["prepare","questions"]}.get(action)
        if stages is None:
            stages=(["baseline"] if first_round else [])+["prepare","questions"]
            if not pause_for_review:
                stages+=["score","cluster","map","save","titles"]
        return RoundProgress(stages,progress)

    @staticmethod
    def _build_dataset_preview(path, docs, body, opts, phases, publish):
        filters=validated("filters",body.get("filters"))
        phases.begin("baseline",f"Filtering {counted(len(docs),'document')} for the dataset preview")
        docs,selection,summary=preview(docs,filters)
        publish(filters=filters,summary=summary)
        phases.report(f"Building TF-IDF for {counted(len(selection),'included document')}")
        lexical=init_reference(path,docs,selection)
        reduced=lexical_reference(lexical,DEFAULTS["analysis"]["reference_components"],filters["seed"])
        phases.begin("map",f"Drawing a 2D IMSTE preview for {counted(len(selection),'document')}")
        # One pass keeps opening a corpus quick; the full map still uses the configured tuning.
        display=display_layout(reduced,{**opts["display"],"method":"imste","num_tries":1},
                               filters["seed"],phases.report)
        file=f"frame-{uuid4().hex}.npz"
        empty=np.empty((len(selection),0))
        atomic_npz(path/file,display=display,analysis=empty,features=empty,lexical_reference=reduced,
                   clusters=np.full(len(selection),-1,dtype=int))
        frame={"number":0,"selected":selection,"file":file,"bank":[],"clustered":False,
               "seed":filters["seed"],"train":summary["train"],"test":summary["test"],
               "test_original":summary["test_original"],"metrics":{},"options":opts,"lexical_preview":True}
        publish(frames=[frame],options=opts,view=None)
        return f"TF-IDF preview ready · {counted(len(selection),'document')}"

    def _build_baseline(self, path, state, docs, body, opts, phases, publish):
        progress=phases.report
        filters=validated("filters",body.get("filters"))
        phases.begin("baseline",f"Filtering {counted(len(docs),'document')}")
        docs,selection,summary=preview(docs,filters)
        if len(selection)<4:
            raise ValueError("At least four documents must remain after filtering.")
        progress(f"Building TF-IDF for {counted(len(selection),'included document')}")
        texts=[docs[i]["text"] for i in selection]
        signature=reference_signature(opts["analysis"],opts["discovery"])
        suite=model_suite(opts["discovery"]) if signature["kind"]=="hybrid" else None
        z=self._fit_retrieval(path,state,texts,signature,filters["seed"],opts["discovery"],progress,suite=suite)
        atomic_npz(path/"reference.npz",matrix=z)
        display=display_layout(z,opts["display"],filters["seed"],progress,cluster_options=opts["cluster"])
        file=f"frame-{uuid4().hex}.npz"
        empty=np.empty((len(selection),0))
        atomic_npz(path/file,display=display,analysis=empty,features=empty,
                   clusters=np.full(len(selection),-1,dtype=int))
        frame={"number":0,"selected":selection,"file":file,"bank":[],"clustered":False,
               "seed":filters["seed"],"train":summary["train"],"test":summary["test"],
               "test_original":summary["test_original"],"metrics":{},"options":opts}
        publish(frames=[frame],filters=filters,summary=summary,options=opts,view=None,reference=signature)

    def _embedding_function(self, state, signature, discovery):
        provider,model=signature["provider"],signature["model"]
        if provider!="ollama" and not discovery["allow_hosted"]:
            raise ValueError("Enable hosted model calls for the saved embedding provider first.")
        cache=self.cache_path(state)
        return lambda texts,progress=None: embed_documents(texts,provider,model,
            cache_path=cache.with_name(cache.stem+"-document-embeddings.sqlite"),
            api_key=self.credentials.key(provider),progress=progress)

    def _fit_retrieval(self,path,state,texts,signature,seed,discovery,progress, *, suite=None):
        vectorizer,x=fit_tfidf(texts)
        if suite is not None or signature["kind"]=="lexical_only" or not (path/"lexical.npz").is_file():
            sparse.save_npz(path/"lexical.npz",x)
        embedded=None
        if signature["kind"]=="hybrid":
            phase=f"Embedding {len(texts):,} documents for the baseline"
            progress(phase)
            if suite is not None:
                cache=self.cache_path(state)
                embedded=suite.embed_documents(texts,cache_path=cache.with_name(cache.stem+"-document-embeddings.sqlite"),
                    api_key=self.credentials.key(suite.embedding.provider),
                    progress=lambda done,total: progress(phase,done,total))
            else:
                embedded=self._embedding_function(state,signature,discovery)(
                    texts,lambda done,total: progress(phase,done,total))
        progress(f"Reducing the baseline for {counted(len(texts),'document')} with SVD")
        blocks=reference_blocks(x,signature["components_per_block"],seed,np.arange(len(texts)),embedded)
        save_retrieval(path,vectorizer,blocks)
        return np.asarray(np.column_stack([values for values,_ in blocks])/np.sqrt(len(blocks)),dtype=np.float32)

    @staticmethod
    def _load_round_inputs(path, state, opts):
        if not state["frames"]:
            raise ValueError("Build the baseline map first.")
        prev=state["frames"][-1]
        seed=prev["seed"]
        with np.load(path/prev["file"]) as data:
            visual,analysis,features,old=(data[name] for name in ("display","analysis","features","clusters"))
            if prev.get("lexical_preview"):
                z=data["lexical_reference"]
                return RoundInputs(path,prev,z,z,visual,analysis,features,old)
        saved_reference=path/"reference.npz"
        if saved_reference.is_file():
            with np.load(saved_reference) as data:
                z=display_ref=data["matrix"]
        else:
            x=sparse.load_npz(path/"lexical.npz")
            z=lexical_reference(x,opts["analysis"]["reference_components"],seed)
            display_ref=lexical_reference(x,DEFAULTS["analysis"]["reference_components"],seed)
        return RoundInputs(path,prev,z,display_ref,visual,analysis,features,old)

    @staticmethod
    def _redraw_map(inputs, state, opts, phases, publish):
        prev=inputs.frame
        documents=counted(len(prev["selected"]),"document")
        phases.begin("map",f"Preparing the 2D view for {documents}")
        alpha=prev["options"]["analysis"].get("alpha",.4)
        visual=display_layout(blend(inputs.display_reference,inputs.features,alpha),
            opts["display"],inputs.seed,phases.report,
            labels=inputs.cluster_labels if prev["clustered"] else None,cluster_options=opts["cluster"])
        phases.begin("save",f"Saving the 2D view for {documents}")
        file=f"view-{uuid4().hex}.npy"
        np.save(inputs.path/file,visual)
        publish(view={"number":prev["number"],"file":file},
                options={**state.get("options",{}),"display":opts["display"]})
        return f"2D view updated · {documents}"

    @staticmethod
    def _prepare_analysis(inputs, state, docs, action, opts, phases, publish):
        prev=inputs.frame
        changed=(opts["analysis"]!=prev["options"]["analysis"] or
                 cluster_parameters(opts["cluster"])!=cluster_parameters(prev["options"]["cluster"]))
        needs_cluster=not prev["clustered"] or changed
        if action!="cluster" and not needs_cluster:
            return inputs
        if action not in {"cluster","advance"}:
            raise ValueError("Run clustering with the current analysis settings first.")

        planned=state.get("planning")
        if (action=="advance" and planned and planned.get("source_file")==prev["file"]
                and planned["options"]["analysis"]==opts["analysis"]
                and cluster_parameters(planned["options"]["cluster"])==cluster_parameters(opts["cluster"])):
            if planned.get("profiles"):
                publish(cluster_preview={**planned["profiles"],"number":prev["number"]+1,
                        "document_round":prev["number"],"stage":"proposal"})
            with np.load(inputs.path/planned["file"]) as data:
                return replace(inputs,frame=planned,analysis=data["analysis"],cluster_labels=data["clusters"])

        progress=phases.report
        analysis=inputs.analysis
        if not analysis.shape[1] or opts["analysis"]!=prev["options"]["analysis"]:
            analysis=layout(blend(inputs.reference,inputs.features,opts["analysis"]["alpha"]),
                            opts["analysis"],opts["analysis"]["n_components"],inputs.seed,progress)
        labels=cluster(analysis,opts["cluster"],progress=progress)
        file=f"frame-{uuid4().hex}.npz"
        with np.load(inputs.path/prev["file"]) as archived:
            extra={"checked":archived["checked"]} if "checked" in archived else {}
        atomic_npz(inputs.path/file,display=inputs.display,analysis=analysis,features=inputs.features,clusters=labels,**extra)
        profiles=Studio._write_cluster_profiles(inputs.path,prev["selected"],docs,labels,analysis,
                                                inputs.features,prev["bank"],opts["discovery"])
        frame={**prev,"file":file,"clustered":True,"options":opts,"profiles":profiles,
               "metrics":{**prev["metrics"],**cluster_metrics(labels,inputs.cluster_labels)}}
        frame.pop("titles",None)
        frame.pop("title_failed",None)
        if action=="cluster" or not prev["clustered"]:
            publish(frames=state["frames"][:-1]+[frame],options=opts,planning=None,review=None)
        else:
            # Stage new cluster settings without overwriting a completed map.
            frame["source_file"]=prev["file"]
            publish(planning=frame,options=opts,review=None,
                    cluster_preview={**profiles,"number":prev["number"]+1,
                                     "document_round":prev["number"],"stage":"proposal"})
        return replace(inputs,frame=frame,analysis=analysis,cluster_labels=labels)

    def _prepare_review(self, state, inputs, docs, action, opts, phases, publish):
        prev=inputs.frame
        review=state["review"]
        discovery=opts["discovery"]
        scorer=decision_signature(discovery)
        context={"file":prev["file"],"scorer":scorer,**{k:discovery[k] for k in
                 ("profile","tier","question_cap","packets","questions_per_packet","merge_threshold")}}
        matching_review=(review is not None and review.get("profile")==discovery["profile"]
                         and review.get("tier","fast")==discovery["tier"]
                         and (discovery["profile"]!="openai" or (review.get("context") or {}).get("scorer")==scorer)
                         and {"tier":"fast","scorer":scorer,**review.get("context",context)}==context)
        if action=="round" and not matching_review:
            raise ValueError("Choose Next to prepare questions with the current settings.")
        question_count=len(review["questions"]) if matching_review else len(prev["bank"])
        group_count=prev["metrics"].get("clusters",0)
        message=(f"Reusing {counted(question_count,'reviewed question')}" if matching_review else
                 f"Preparing the bank · {counted(question_count,'existing question')} · {counted(group_count,'cluster')}")
        phases.begin("questions",message)
        if not matching_review:
            args=(inputs.path,prev,docs,opts,state["audit"],
                  phases.report,self.credentials.key,self.cache_path(state))
            choices={q["id"]:q for q in (review or {}).get("questions",[])
                     if q.get("origin") in {"manual question","manual edit","class question"}}
            choices.update(state.get("next_questions",{}))
            def show_drafts(questions):
                publish(question_preview={"round":prev["number"]+1,"questions":questions})
            review=propose(*args,choices=choices,on_drafts=show_drafts)
            review["context"]=context
            publish(review=review,question_preview=None,options=opts,next_questions={})
            if discovery["review_questions"]:
                phases.pause_at("questions")
                phases.begin("questions",f"Reviewing {counted(len(review['questions']),'question')}")
                return review, True
        return review, False

    @staticmethod
    def _reuse_unchanged_map(state, inputs, opts, review, questions, scorer, phases, publish):
        """Save the attempt and its audit without rebuilding identical coordinates."""
        audit=review.get("exploration")
        if audit is None:
            return None
        prev=inputs.frame
        saved=state["frames"][-1]
        older=(saved.get("candidate_review") or {}).get("exploration") or {}
        old_ids=[q["id"] for q in prev["bank"]]
        old_set=set(old_ids)
        by_id={q["id"]:q for q in questions}
        kept=sum(bool(q.get("validation",{}).get("accepted")) and q["id"] not in old_set
                 for q in questions)
        # Manual decisions and settings changes reset the patience window.
        reset=saved["options"]!=opts or review.get("profile")!=saved["options"]["discovery"]["profile"]
        quiet=0 if kept or reset or set(by_id)!=old_set else min(PATIENCE,older.get("quiet_rounds",0)+1)
        audit.update(kept=kept,quiet_rounds=quiet)
        same_scorer=prev.get("scorer")==scorer
        if (set(by_id)!=old_set or saved["options"]!=opts or prev["file"]!=saved["file"]
                or (old_ids and not same_scorer)):
            return None
        phases.begin("save",f"Saving results for {counted(len(prev['selected']),'document')} · {counted(len(old_ids),'question')}")
        metrics={k:v for k,v in prev["metrics"].items() if k!="evaluation"}
        frame={**prev,"number":prev["number"]+1,"options":opts,"bank":[by_id[i] for i in old_ids],
               "candidate_review":review,"metrics":{**metrics,"exploration":audit}}
        frame.pop("source_file",None)
        publish(frames=state["frames"]+[frame],review=None,planning=None,cluster_preview=None,options=opts,view=None)
        return frame

    def _score_and_save_round(self, state, inputs, docs, opts, review, questions, scorer, phases, publish):
        prev, seed=inputs.frame, inputs.seed
        discovery=opts["discovery"]
        progress=phases.report
        documents=counted(len(prev["selected"]),"document")
        question_count=counted(len(questions),"question")
        phases.begin("score",f"Preparing to score {question_count} × {documents}")
        bank=[read_question(q) for q in questions]
        checked=None
        if bank:
            suite=model_suite(discovery)
            key_value=self.credentials.key(suite.decision.provider)
            texts=scoring_texts([docs[i] for i in prev["selected"]])
            if discovery["scoring_mode"]=="exhaustive":
                scores=score(suite,texts,bank,self.cache_path(state),discovery["workers"],progress,key=key_value)
                features=feature_matrix(scores)
            else:
                checked=self._shortlist(state,inputs,docs,discovery,bank,progress)
                features=np.zeros((len(texts),2*len(bank)),dtype=np.float32)
                active=np.flatnonzero(checked.any(axis=1))
                phase=f"Scoring shortlist · {int(checked.sum()):,} selected pairs"
                for start in range(0,len(active),96):
                    rows=active[start:start+96]
                    scores=score(suite,[texts[i] for i in rows],bank,self.cache_path(state),discovery["workers"],
                        lambda _phase,done,total: progress(phase,start+(done or 0),len(active)),
                        key=key_value,candidate_mask=checked[rows])
                    values=feature_matrix(scores)
                    features[rows]=np.where(np.repeat(checked[rows],2,axis=1),values,0)
                progress(phase,len(active),len(active))
        else:
            features=np.empty((len(prev["selected"]),0))
        phases.begin("cluster",f"Updating the analysis embedding for {documents}")
        layout_matrix=blend(inputs.reference,features,opts["analysis"]["alpha"])
        analysis=layout(layout_matrix,opts["analysis"],opts["analysis"]["n_components"],seed,progress)
        labels=cluster(analysis,opts["cluster"],progress=progress)
        metrics=cluster_metrics(labels,inputs.cluster_labels)
        clusters=counted(metrics["clusters"],"cluster")
        profiles=self._write_cluster_profiles(inputs.path,prev["selected"],docs,labels,analysis,
                                              features,questions,discovery)
        publish(cluster_preview={**profiles,"number":prev["number"]+1,
                                 "document_round":prev["number"],"stage":"map"})
        phases.begin("map",f"Building the 2D view · {documents} · {clusters}")
        visual=display_layout(blend(inputs.display_reference,features,opts["analysis"]["alpha"]),opts["display"],seed,progress,labels=labels)
        phases.begin("save",f"Saving the round · {documents} · {clusters} · {question_count}")
        if "exploration" in review:
            metrics["exploration"]=review["exploration"]
        metrics["question_coverage"]=[{"id":q.id,"assessable_fraction":float((np.nan_to_num(features[:,2*j])>=.5).mean())}
                                      for j,q in enumerate(bank)]
        if checked is not None:
            for report,count in zip(metrics["question_coverage"],checked.sum(axis=0)):
                report.update(checked_documents=int(count),total_documents=len(checked))
        return self._persist_scored_round(state,inputs,opts,review,questions,scorer,publish,
                                          visual,analysis,features,labels,metrics,profiles,checked)

    def _shortlist(self,state,inputs,docs,discovery,bank,progress):
        path=inputs.path
        signature=state.get("reference") or {}
        if not (path/"retrieval.npz").is_file():
            if not signature:
                raise ValueError("Choose Next to build the text baseline first.")
            # Upgrade older baselines lazily using the same documents, seed and cached embeddings.
            texts=[docs[i]["text"] for i in inputs.frame["selected"]]
            self._fit_retrieval(path,state,texts,signature,inputs.seed,discovery,progress)
        index=load_retrieval(path)
        if len(index.lexical)!=len(inputs.frame["selected"]):
            raise ValueError("The saved shortlist index does not match this dataset selection.")
        weight=discovery["scoring_semantic_weight"] if discovery["scoring_mode"]=="hybrid" else 0
        embed=self._embedding_function(state,signature,discovery) if weight and signature.get("kind")=="hybrid" else None
        if weight and embed is None:
            raise ValueError("Hybrid scoring requires the hybrid text baseline.")
        progress("Ranking documents for the question shortlist")
        rankings=index.rankings([q.text for q in bank],discovery["scoring_top_k"],embed=embed,semantic_weight=weight)
        def tracked():
            for j, rows in enumerate(rankings):
                progress("Ranking documents for the question shortlist",j+1,len(bank))
                yield rows
        return candidate_mask(len(index.lexical),len(bank),tracked())

    @staticmethod
    def _persist_scored_round(state, inputs, opts, review, questions, scorer, publish,
                              visual, analysis, features, labels, metrics, profiles, checked=None):
        prev=inputs.frame
        file=f"frame-{uuid4().hex}.npz"
        extra={"checked":checked} if checked is not None else {}
        atomic_npz(inputs.path/file,display=visual,analysis=analysis,features=features,clusters=labels,**extra)
        frame={**prev,"file":file,"clustered":True,"number":prev["number"]+1,"options":opts,
              "metrics":metrics,"bank":questions,"candidate_review":review,"scorer":scorer,"profiles":profiles}
        frame.pop("source_file",None)
        frame.pop("titles",None)
        frame.pop("title_failed",None)
        publish(frames=state["frames"]+[frame],review=None,planning=None,cluster_preview=None,options=opts,view=None)
        return frame

    @staticmethod
    def _round_summary(message,frame):
        return (f"{message} · {counted(len(frame['selected']),'document')} "
                f"· {counted(frame['metrics'].get('clusters',0),'cluster')} "
                f"· {counted(len(frame['bank']),'question')}")

    def _finish_round(self, key, state, frame, discovery, phases, publish, *, complete=None):
        complete=self._round_summary(complete or f"Round {frame['number']} complete",frame)
        if not frame["bank"] or not frame["metrics"]["clusters"]:
            return complete
        phases.begin("titles",f"Preparing titles for {counted(frame['metrics']['clusters'],'cluster')}")
        try:
            self._title_clusters(key,{"round":frame["number"],"discovery":discovery},phases.report,publish)
        except Cancelled:
            raise
        except Exception:
            # Inducing titles adds display metadata only. It must not roll back the completed map.
            publish(frames=state["frames"]+[{**frame,"title_failed":True}])
            return f"{complete}. Cluster titles could not be saved."
        return complete

    def export(self,key):
        path=self.path(key)
        s=self.inspect(key)
        s.pop("dataset_path",None)
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("run.json",json.dumps(s,ensure_ascii=False,indent=2))
            archive.writestr("documents.json",json.dumps(
                [{k:d[k] for k in ("id","title","label","words")} for d in self.docs(key)],ensure_ascii=False))
            for f in s["frames"]:
                archive.write(path/f["file"],f"round-{f['number']:02d}.npz")
                if f.get("profiles"):
                    archive.write(path/f["profiles"]["file"],f"cluster-profiles-{f['number']:02d}.json")
                if f.get("titles"):
                    archive.write(path/f["titles"]["file"],f"cluster-titles-{f['number']:02d}.json")
            if s.get("view"):
                archive.write(path/s["view"]["file"], "current-display.npy")
        return stream.getvalue()


class Handler(BaseHTTPRequestHandler):
    server_version="SemanticDiscovery"
    def log_message(self,format,*args):
        # Do not log input filenames, document text, credentials or query strings.
        pass

    @property
    def studio(self):
        return self.server.studio

    def _guard(self):
        host=self.headers.get("Host","").split(":")[0]
        origin=self.headers.get("Origin")
        if host not in {"localhost","127.0.0.1"} or (origin and urlsplit(origin).netloc!=self.headers.get("Host")):
            raise PermissionError("This app only accepts requests from its own local page.")

    def send(self,code,data,mime,download=None):
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; script-src 'self' 'unsafe-eval'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; worker-src 'self' blob:; object-src 'none'")
        if download:
            self.send_header("Content-Disposition",f'attachment; filename="{download}"')
        self.end_headers()
        self.wfile.write(data)

    def json(self,result,code=200):
        self.send(code,json.dumps(result,ensure_ascii=False,allow_nan=False).encode(),"application/json")

    def body(self,limit=1024**2):
        length=int(self.headers.get("Content-Length","0"))
        if not 0<length<=limit or self.headers.get("Transfer-Encoding"):
            raise ValueError("Invalid or oversized request body.")
        content=self.rfile.read(length)
        if self.headers.get_content_type()!="application/json":
            raise ValueError("Expected a JSON request.")
        value=json.loads(content)
        if not isinstance(value,dict):
            raise ValueError("Expected a JSON object.")
        return value

    def serve(self,method):
        try:
            self._guard()
            url=urlsplit(self.path)
            route=url.path
            options=parse_qs(url.query)
            if method=="GET" and route=="/studio-icons.woff":
                self.send(200,(STATIC/"studio-icons.woff").read_bytes(),"font/woff")
                return
            if method=="GET" and route in {"/","/app.js","/style.css","/plotly.js"}:
                if route=="/plotly.js":
                    from plotly.offline import get_plotlyjs
                    self.send(200,get_plotlyjs().encode(),"text/javascript")
                else:
                    file,mime={"/":("index.html","text/html"),"/app.js":("app.js","text/javascript"),
                               "/style.css":("style.css","text/css")}[route]
                    self.send(200,(STATIC/file).read_bytes(),mime+"; charset=utf-8")
                return
            if method=="GET" and route=="/api/config":
                self.json({"version":__version__,"concurrent_redraw":True,"dataset_preview":True,"defaults":DEFAULTS,"profiles":{p:t["fast"] for p,t in MODEL_PRESETS.items()},
                           "presets":MODEL_PRESETS,"workers":MODEL_WORKERS});return
            if route=="/api/credentials":
                if method=="GET":
                    self.json(self.studio.credentials.public());return
                if method=="POST":
                    self.json(self.studio.credentials.configure(self.body()));return
            if method=="GET" and route=="/api/workspaces":
                self.json(self.studio.listing());return
            if method=="POST" and route=="/api/dataset/browse":
                origin=self.headers.get("Origin")
                if origin and origin!=f"http://{self.headers.get('Host')}":
                    raise PermissionError("Open the picker from the local app.")
                self.json(self.studio.browse_dataset(self.body().get("path")));return
            if method=="POST" and route=="/api/dataset":
                state,reused=self.studio.open_dataset(self.body().get("path"))
                self.json({"workspace":state,"reused":reused},200 if reused else 201);return
            match=re.fullmatch(r"/api/workspaces/([a-f0-9]{32})(?:/([a-z-]+))?",route)
            if not match:
                self.json({"error":"Not found."},404);return
            key,action=match.groups()
            if method=="GET":
                if action is None:
                    self.json(self.studio.inspect(key));return
                if action=="related-runs":
                    self.json(self.studio.listing(related_to=key));return
                if action=="view":
                    self.json(self.studio.view(key,int(options["round"][0]) if "round" in options else None));return
                if action=="cluster-preview":
                    self.json(self.studio.cluster_preview(key));return
                if action=="doc":
                    self.json(self.studio.document(key,int(options.get("row",["-1"])[0]),
                                                   int(options["round"][0]) if "round" in options else None));return
                if action=="export":
                    self.send(200,self.studio.export(key),"application/zip","discovery-run.zip");return
            if method=="POST":
                b=self.body()
                if action=="new-run":
                    self.json(self.studio.new_run(key),201);return
                if action=="redraw-preview":
                    self.json(self.studio.redraw_preview(key,b));return
                if action=="preview":
                    self.json(self.studio.preview(key,b));return
                if action=="review":
                    self.json(self.studio.review(key,b));return
                if action=="rewrite-question":
                    self.json(self.studio.rewrite_question(key,b));return
                if action=="estimate":
                    self.json(self.studio.estimate(key,b));return
                if action=="cancel":
                    self.studio.cancel(key);self.json({"ok":True});return
                if action=="delete":
                    self.studio.delete(key);self.json({"ok":True});return
                self.json(self.studio.start(key,action,b),202);return
            self.json({"error":"Not found."},404)
        except PermissionError as exc:
            self.json({"error":str(exc)},403)
        except FileNotFoundError as exc:
            self.json({"error":str(exc)},404)
        except (TypeError,ValueError,KeyError) as exc:
            self.json({"error":str(exc)},400)
        except (BrokenPipeError,ConnectionResetError):
            pass
        except Exception as exc:
            self.json({"error":f"Request failed: {type(exc).__name__}"},500)

    def do_GET(self):
        self.serve("GET")

    def do_POST(self):
        self.serve("POST")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--data-dir",type=Path,default=ROOT/"runs/interactive-discovery")
    parser.add_argument("--dataset",type=Path,help="Open a local dataset folder, ZIP or TGZ at startup")
    args=parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Handler) as server:
        server.studio=Studio(args.data_dir)
        url=f"http://127.0.0.1:{server.server_port}"
        if args.dataset:
            state,_=server.studio.open_dataset(os.path.abspath(args.dataset.expanduser()))
            url+="?"+urlencode({"workspace":state["id"]})
        print(f"Semantic Feature Discovery at {url}",flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()


if __name__=="__main__":
    main()
