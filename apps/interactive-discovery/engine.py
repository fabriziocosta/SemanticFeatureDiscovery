"""Interactive orchestration around the existing discovery/model components."""
from dataclasses import asdict
from pathlib import Path
import json
import tempfile

import numpy as np
from scipy import sparse
from scipy.stats import qmc
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

from imste import IteratedMinimumSpanningTreeEmbedder, spatial_coverage_score
from semantic_feature_discovery import ModelChoice, ModelSuite
from semantic_feature_discovery.discovery import attach_text
from semantic_feature_discovery.models import Question, score_with_backend
from semantic_feature_discovery.features import feature_matrix
from semantic_feature_discovery.question_merging import (
    QuestionMergeSettings, tight_groups, validate_replacement,
)
from semantic_feature_discovery.supervision import class_comparisons, rank_supervised_questions


from experiments.news20.benchmark_models import read_profiles
from exploration import exploratory_reserve, plan_exploration, evaluate_candidates
from tree_clusters import InfeasibleTreeCut, cut_tree, density_tree, euclidean_tree

PROFILES = read_profiles(Path(__file__).resolve().parents[2] / "notebooks/00_configure_experiment.ipynb")
# Tier changes deliberately leave the embedding model fixed. Otherwise a
# switch between Fast and Accurate would discard the current baseline.
ONLINE_DECISION = PROFILES["openrouter"]["decision"]
MODEL_PRESETS = {
    provider: {"fast": dict(models), "accurate": {**models, **{
        "ollama": {"question": "gemma4:12b-mlx", "decision": "kev:9b-nvfp4"},
        "openai": {"question": "gpt-6.2-sol"},
        "openrouter": {"question": "openai/gpt-6.2-sol"},
    }[provider]}}
    for provider, models in PROFILES.items()
}
for profile in ("openai","openrouter"):
    for models in MODEL_PRESETS[profile].values():
        models["decision"]=ONLINE_DECISION


def decision_signature(options):
    profile=options["profile"]
    return {"provider":"ollama" if profile=="ollama" else "openrouter",
            "model":MODEL_PRESETS[profile][options.get("tier","fast")]["decision"]}


MODEL_WORKERS = {"ollama": {"fast": 4, "accurate": 1},
                 "openai": {"fast": 6, "accurate": 6},
                 "openrouter": {"fast": 6, "accurate": 6}}
TREE_METHODS = {"mst", "density_tree"}

VIEW = {"n_msts":3, "gravity_strength":0., "mean_shift_iterations":0, "n_epochs":60}
DEFAULTS = {
    "filters":{"min_words":0,"max_words":0,"outliers_on":False,"outlier_percent":0.,
               "max_documents":0,"per_class":0,"max_classes":0,"folder_labels":False,
               "mode":"unsupervised","seed":42},
    "display":{**VIEW,"n_msts":5,"num_tries":20},
    "analysis":{**VIEW,"n_components":3,"mst_neighbors":15,"reference_components":50,"reference_kind":"hybrid","alpha":.5},
    "cluster":{"algorithm":"density_tree","n_clusters":5,"mst_min_size":1,"min_cluster_size":5,"min_samples":3,"cluster_selection_method":"eom"},
    "discovery":{"profile":"ollama","tier":"fast","workers":4,"review_questions":False,"question_cap":100,"packets":3,
                 "questions_per_packet":3,"merge_threshold":.92,"allow_hosted":False,"title_representatives":5},
}


def validated(section, custom=None):
    custom = custom or {}
    defaults = DEFAULTS[section]
    if section=="discovery" and isinstance(custom,dict):
        custom={k:v for k,v in custom.items() if k!="rounds"}  # Older saved runs.
    if not isinstance(custom,dict) or set(custom)-set(defaults):
        raise ValueError(f"Invalid {section} options.")
    out = {**defaults, **custom}
    ranges = {
        "min_words":(0,1000000), "max_words":(0,1000000), "outlier_percent":(0,50),
        "max_documents":(0,25000),"per_class":(0,25000),"max_classes":(0,25000),"seed":(0,2**32-1),
        "n_msts":(1,30),"gravity_strength":(0,5),"mean_shift_iterations":(0,25),"n_epochs":(1,400),
        "num_tries":(1,100),"n_components":(2,24),"mst_neighbors":(2,300),"reference_components":(2,200),
        "n_clusters":(1,25000),"mst_min_size":(1,25000),"min_cluster_size":(2,25000),"min_samples":(1,25000),"workers":(1,32),
        "question_cap":(1,100),"packets":(1,10),"questions_per_packet":(1,8),
        "merge_threshold":(.5,1),"title_representatives":(1,20),"alpha":(0,1),
    }
    for k,v in out.items():
        d = defaults[k]
        if type(d) is bool and type(v) is not bool:
            raise ValueError(f"{k} must be a checkbox.")
        if k in ranges:
            a,b = ranges[k]
            allowed = (float,int) if type(d) is float else (int,)
            if type(v) not in allowed or not a <= v <= b:
                raise ValueError(f"{k} must be between {a} and {b}.")
    for k, allowed in {"mode":{"supervised","unsupervised"},"cluster_selection_method":{"eom","leaf"},
                       "reference_kind":{"hybrid","lexical"},"algorithm":{"hdbscan",*TREE_METHODS},"profile":set(PROFILES),"tier":{"fast","accurate"}}.items():
        if k in out and (not isinstance(out[k], str) or out[k] not in allowed):
            raise ValueError(f"Invalid {k}.")
    if section=="discovery" and "workers" not in custom:
        out["workers"]=MODEL_WORKERS[out["profile"]][out["tier"]]
    if section=="filters" and out["max_words"] and out["max_words"]<out["min_words"]:
        raise ValueError("Maximum document length must be at least the minimum.")
    return out


def model_suite(options):
    profile = options["profile"]
    if profile!="ollama" and not options["allow_hosted"]:
        raise ValueError("Enable hosted model calls for this run first.")
    models = MODEL_PRESETS[profile][options.get("tier", "fast")]
    return ModelSuite(question=ModelChoice(profile,models["question"]),
                      embedding=ModelChoice(profile,models["embedding"]),
                      decision=ModelChoice(**decision_signature(options)))


def write_json(path, value):
    with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=path.parent,delete=False) as t:
        json.dump(value,t,ensure_ascii=False,allow_nan=False)
    Path(t.name).replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_npz(path, **data):
    with tempfile.NamedTemporaryFile("wb",dir=path.parent,delete=False) as t:
        np.savez_compressed(t,**data)
    Path(t.name).replace(path)


def init_reference(path, docs, selected, train, supervised, seed):
    texts = [docs[i]["text"] for i in selected]
    train_set=set(train)
    rows = [j for j,i in enumerate(selected) if i in train_set] if supervised else list(range(len(selected)))
    if len(rows)<4:
        raise ValueError("Need at least four included training documents to make a map.")
    vectorizer = TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=60_000,
                                sublinear_tf=True,dtype=np.float32)
    vectorizer.fit([texts[j] for j in rows])
    x = vectorizer.transform(texts)
    sparse.save_npz(path/"lexical.npz",x)
    return x


def lexical_reference(x, components, seed, fit_rows=None):
    fit = x if fit_rows is None else x[fit_rows]
    k = min(components,x.shape[1]-1,fit.shape[0]-1)
    if k<2:
        return normalize(x.toarray())
    return normalize(TruncatedSVD(n_components=k,random_state=seed).fit(fit).transform(x))


def make_reference(x, components, seed, fit_rows, embedded=None):
    """Fit independent SVDs on the same rows, then give both blocks equal norm."""
    fit_rows = np.asarray(fit_rows, dtype=int)
    blocks = (x,) if embedded is None else (x, embedded)
    width = min(components, len(fit_rows), *(block.shape[1] for block in blocks))
    def reduce(block):
        if block.shape[1] == 1:
            return normalize(block.toarray() if sparse.issparse(block) else block)
        svd = TruncatedSVD(n_components=width, random_state=seed)
        return normalize(svd.fit(block[fit_rows]).transform(block))
    reduced = [reduce(block) for block in blocks]
    return np.asarray(np.column_stack(reduced)/np.sqrt(len(reduced)), dtype=np.float32)


def reference_signature(analysis, discovery):
    """Changing these settings starts a new baseline, not an in-place rewrite."""
    signature={"kind":analysis["reference_kind"],"components_per_block":analysis["reference_components"]}
    if signature["kind"]=="hybrid":
        profile=discovery["profile"]
        signature.update(provider=profile,model=MODEL_PRESETS[profile][discovery.get("tier", "fast")]["embedding"])
    return signature


def blend(ref, features, alpha=.5):
    """Give questions alpha of total squared L2 norm on average.

    RMS-normalize the two blocks before concatenation so the question
    count or score variance cannot overwrite the intended weighting.
    """
    if alpha == 0 or not features.shape[1]:
        return ref
    clean = np.where(np.isfinite(features),features,0.)
    clean = clean - clean.mean(axis=0)
    answer_norm=np.sqrt(np.mean(np.sum(clean**2,axis=1)))
    if answer_norm <= 1e-8:
        return ref
    reference_norm=np.sqrt(np.mean(np.sum(ref.astype(float)**2,axis=1)))
    if alpha == 1 or reference_norm <= 1e-8:
        return clean/answer_norm
    return np.column_stack((np.sqrt(1-alpha)*ref/reference_norm,
                            np.sqrt(alpha)*clean/answer_norm))


def layout(x, settings, dimensions, seed, progress):
    progress(f"Running {dimensions}D IMSTE")
    # Never set graph size at or above the number of rows.
    opts = {k:v for k,v in settings.items() if k not in {"reference_components","reference_kind","n_components","num_tries","alpha"}}
    opts["n_msts"] = min(opts["n_msts"], len(x)-1)
    opts["mst_neighbors"] = min(opts.get("mst_neighbors",15),len(x)-1)
    opts["gravity_neighbors"] = min(15,len(x)-1)
    opts["mean_shift_neighbors"] = min(100,len(x)-1)
    if len(x)<4 or np.unique(x,axis=0).shape[0]<2:
        raise ValueError("Need at least four included texts and some variation for IMSTE.")
    coordinates = IteratedMinimumSpanningTreeEmbedder(
        **opts,n_components=dimensions,random_state=seed,
        progress_callback=lambda i,n: progress(f"Optimising {dimensions}D layout",i,n),
    ).fit_transform(x)
    points = np.asarray(coordinates,dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("IMSTE did not return finite coordinates.")
    return points


def cluster_parameters(opts):
    """Return active options so hidden controls do not invalidate a saved fit."""
    if opts and "algorithm" not in opts:
        opts = {"algorithm": "hdbscan", **opts}  # Legacy options from before the method selector.
    options = validated("cluster", opts)
    keys = ("n_clusters", "mst_min_size") if options["algorithm"] in TREE_METHODS else (
        "min_cluster_size", "min_samples", "cluster_selection_method",
    )
    return {"algorithm": options["algorithm"], **{k: options[k] for k in keys}}


def cluster_required_rows(opts):
    if opts.get("algorithm") in TREE_METHODS:
        return opts["n_clusters"] * opts.get("mst_min_size", 1)
    return max(opts["min_cluster_size"], opts["min_samples"])


def cluster(x, opts, *, progress=None):
    params = cluster_parameters(opts)
    algorithm = params.pop("algorithm")
    if algorithm in TREE_METHODS:
        count, minimum = params["n_clusters"], params["mst_min_size"]
        if count > len(x):
            raise ValueError(f"Number of clusters ({count}) exceeds included documents ({len(x)}).")
        if count*minimum > len(x):
            raise InfeasibleTreeCut(
                f"{count} clusters of at least {minimum} documents require {count*minimum} documents; "
                f"only {len(x)} are included. Lower either clustering setting or include more documents."
            )
        if count == 1:
            return np.zeros(len(x), dtype=int)
        if count == len(x):
            return np.arange(len(x), dtype=int)
        if algorithm == "density_tree":
            tree = density_tree(x, progress=progress)
            if progress:
                progress("Cutting the clustering tree", 0, count-1)
            return cut_tree(*tree, count, minimum, progress=progress)
        if minimum > 1:
            return cut_tree(*euclidean_tree(x), count, minimum)
        # Euclidean single linkage uses an exact MST in scikit-learn. Cutting
        # its hierarchy at k groups removes the k-1 longest edges without
        # materializing a dense distance matrix (including zero-length edges).
        labels = AgglomerativeClustering(n_clusters=count, linkage="single", metric="euclidean").fit_predict(x)
        _, first = np.unique(labels, return_index=True)
        return np.argsort(np.argsort(first))[labels]  # Number groups by their first document.
    if len(x) < cluster_required_rows(params):
        raise ValueError("Cluster size and samples must not exceed included documents.")
    return np.maximum(HDBSCAN(**params, n_jobs=1, copy=True).fit_predict(x), -1)


def display_layout(x, settings, seed, progress, *, labels=None, cluster_options=None):
    """Tune only the view, using frozen cluster labels and IMSTE's occupancy score."""
    tries = settings.get("num_tries", DEFAULTS["display"]["num_tries"])
    if tries == 1:
        return layout(x, settings, 2, seed, progress)

    phase = "Tuning 2D IMSTE"
    progress(phase, 0, tries)
    # Before the analysis embedding exists, get one partition in reference space.
    # Do not re-cluster candidates: the same groups must be compared in every try.
    if labels is None and cluster_options is not None and len(x) >= cluster_required_rows(cluster_options):
        try:
            labels = cluster(x, cluster_options, progress=progress)
        except InfeasibleTreeCut:
            # The provisional partition is only a guide for the baseline display.
            pass
    rows = np.flatnonzero(np.asarray(labels) >= 0) if labels is not None else np.array([], dtype=int)
    if len(rows) > 2500:
        rows = np.sort(np.random.default_rng(seed).choice(rows, 2500, replace=False))
    folds = None
    if len(rows):
        classes, counts = np.unique(np.asarray(labels)[rows], return_counts=True)
        rows = rows[np.isin(np.asarray(labels)[rows], classes[counts >= 2])]
        counts = counts[counts >= 2]
        if len(counts) >= 2:
            cv = StratifiedKFold(n_splits=min(5, int(counts.min())), shuffle=True, random_state=seed)
            target = np.asarray(labels)[rows]
            folds = list(cv.split(rows, target))
            neighbors = min(5, min(len(train) for train, _ in folds))

    # Start with the settings in the sidebar, then cover IMSTE's standard
    # search ranges. Use one seed so changes in settings drive the comparison.
    candidates = [settings]
    for trees, rate, negatives, gravity, shift in qmc.LatinHypercube(d=5, seed=seed).random(tries-1):
        candidates.append({
            **settings, "n_msts":int(3+trees*28), "learning_rate":.01+.09*rate,
            "negative_ratio":int(1+negatives*10), "gravity_strength":float(gravity),
            "mean_shift_iterations":int(shift*6),
        })

    best, best_score = None, -np.inf
    for i, candidate in enumerate(candidates):
        progress(phase, i, tries)
        def trial_progress(_phase, done=None, total=None):
            if total:
                progress(phase, i+min(.99, max(.01, done/total)), tries)
        points = layout(x, candidate, 2, seed, trial_progress)
        occupancy = spatial_coverage_score(points)
        if folds is not None:
            separation = cross_val_score(
                KNeighborsClassifier(n_neighbors=neighbors),
                points[rows], target, cv=folds, scoring="balanced_accuracy",
            ).mean()
            objective = .6*separation+.4*occupancy
        else:
            objective = occupancy
        if objective > best_score:
            best, best_score = points, objective
    progress(phase, tries, tries)
    return best


def question_json(q, **extra):
    return {"id":q.id,**asdict(q),**extra}


def read_question(row):
    return Question(row["text"],row["decision_rule"],tuple(row.get("yes_ids",[])),tuple(row.get("no_ids",[])))


def score(suite, texts, bank, cache_path, workers, progress, phase="Scoring documents", *, key=None):
    parts = []
    for start in range(0,len(texts),24):
        progress(phase,start,len(texts))
        backend = suite.decision_backend(api_key=key)
        try:
            result=score_with_backend(
                backend,texts[start:start+24],bank, cache_path=cache_path, workers=workers,
                max_chars=12_000,adaptive_workers=True,allow_requests=True,
                progress_callback=lambda n,total: progress(phase,start+n,len(texts)),
            )
        finally:
            backend.close()
        parts.append(result)
    progress(phase,len(texts),len(texts))
    return np.concatenate(parts,axis=0) if parts else np.empty((0,len(bank),3))


def reserve(labels, seed):
    """Disjoint prompt, screen and merge rows; leave sparse groups out of review."""
    rng = np.random.default_rng(seed)
    result=[[],[],[]]
    for label in np.unique(labels[labels>=0]):
        ids= list(rng.permutation(np.flatnonzero(labels==label)))
        if len(ids)<4:
            continue
        n= min(8,max(2,len(ids)//4))
        m= min(4,len(ids)-n-2) if len(ids)>=7 else 0
        result[0].extend(ids[n+m:])
        result[1].extend(ids[:n])
        result[2].extend(ids[n:n+m])
    return [np.asarray(v,dtype=int) for v in result]


def scoring_texts(docs):
    packet=[{"id":i} for i in range(len(docs))]
    return [row["text"] for row in attach_text(packet,docs)]


def determine_groups(x, semantic, labels, opts, mode, seed, progress, *, reference=None):
    if mode=="supervised":
        ix=np.flatnonzero(labels>=0)
        ref=reference if reference is not None else lexical_reference(x,opts["analysis"]["reference_components"],seed,ix)
        # A separate training-only geometry guides supervised sampling.
        embedding=layout(blend(ref[ix],semantic[ix],opts["analysis"]["alpha"]),opts["analysis"],
                         opts["analysis"]["n_components"],seed,progress)
        labels_geometry=np.full(len(ref),-1,dtype=int)
        cluster_options = opts["cluster"]
        if cluster_options.get("algorithm") in TREE_METHODS:
            # This auxiliary geometry only sees labeled training rows.
            capacity = len(ix)//cluster_options.get("mst_min_size",1)
            if capacity == 0:
                return ref,labels_geometry
            cluster_options = {**cluster_options, "n_clusters": min(capacity, cluster_options["n_clusters"])}
        try:
            labels_geometry[ix]=cluster(embedding,cluster_options,progress=progress)
        except InfeasibleTreeCut:
            # The separate training-only tree can be infeasible even when the
            # displayed partition is valid. Use no auxiliary geometric groups.
            pass
        return ref,labels_geometry
    ref=reference if reference is not None else lexical_reference(x,opts["analysis"]["reference_components"],seed)
    embedding=layout(blend(ref,semantic,opts["analysis"]["alpha"]),opts["analysis"],opts["analysis"]["n_components"],seed,progress)
    return ref,cluster(embedding,opts["cluster"],progress=progress)


def propose(path, current, docs, opts, mode, audit, progress, credentials, cache_path, *, choices=None):
    selection=current["selected"]
    selected=[docs[i] for i in selection]
    texts=scoring_texts(selected)
    x=sparse.load_npz(path/"lexical.npz")
    with np.load(path/current["file"]) as data:
        semantic=data["features"]
        coordinates=data["analysis"]
        frozen=data["clusters"]
    if not coordinates.shape[1]:
        raise ValueError("Run clustering before proposing questions.")
    seed=current["seed"]
    train=set(current["train"])
    class_names=np.array(sorted({docs[i]["label"] for i in current["train"] if docs[i]["label"] is not None}))
    codes={v:i for i,v in enumerate(class_names)}
    labels=np.asarray([codes.get(d["label"],-1) if i in train else -1 for i,d in zip(selection,selected)])
    decisions={q["id"]:q for q in audit}
    choices=choices or {}
    dropped={i for i,q in {**decisions,**choices}.items() if q.get("status")=="removed"}
    bank={q["id"]:dict(q) for q in current["bank"] if q["id"] not in dropped}
    bank.update({i:dict(q) for i,q in choices.items() if q["status"]=="ready"})
    existing=set(bank)

    def manual_fallback(message):
        if not any(q["status"]=="ready" for q in bank.values()):
            raise ValueError(message)
        return {"questions":[*bank.values(),*(q for q in choices.values() if q["status"]=="removed")],
                "merges":[],"mode":mode,"round":current["number"]+1,"screen_count":0,
                "validation_count":0,"profile":opts["discovery"]["profile"],"tier":opts["discovery"]["tier"],
                "notice":"Not enough comparison examples for automatic discovery. Using your question bank.",
                **({"exploration":{"packets":[],"proposed":0,"validated":0}} if mode=="unsupervised" else {})}

    use_labels=mode=="supervised"
    if use_labels and len(class_names)<2:
        return manual_fallback("Supervised mode needs at least two labeled training classes.")
    if use_labels:
        saved=path/"reference.npz"
        if saved.is_file():
            with np.load(saved) as data:
                reference=data["matrix"]
        else:
            reference=None
        ref,frozen=determine_groups(x,semantic,labels,opts,mode,seed,progress,reference=reference)
    else:
        ref=coordinates
    groups=labels if use_labels else frozen
    split=reserve if use_labels else exploratory_reserve
    prompt,screen,hold=split(groups,seed+current["number"])
    if len(np.unique(groups[prompt]))<2 and use_labels:
        return manual_fallback("Need four usable training documents per class in at least two classes.")
    if not len(prompt) or not len(screen):
        return manual_fallback("No groups have enough documents to propose and screen questions.")
    if use_labels:
        plans=class_comparisons(x,semantic if semantic.shape[1] else None,ref,frozen,labels,class_names,prompt,
            limit=opts["discovery"]["packets"],per_role=1,folds=3,seed=seed)
    else:
        saved=path/"reference.npz"
        if saved.is_file():
            with np.load(saved) as data:
                anchor=data["matrix"]
        else:
            anchor=lexical_reference(x,opts["analysis"]["reference_components"],seed,prompt)
        planned=plan_exploration(groups,coordinates,anchor,semantic,(prompt,screen,hold),
            budget=opts["discovery"]["packets"],round_number=current["number"],seed=seed)
        plans=[p for p,_,_ in planned]
    if not plans:
        return manual_fallback("No eligible comparison packets with enough documents to validate both sides. Try fewer clusters or a larger sample.")
    suite=model_suite(opts["discovery"])
    key=credentials(suite.question.provider)
    decision_key=credentials(suite.decision.provider) if suite.decision.provider!=suite.question.provider else key
    embedding_key=credentials(suite.embedding.provider) if suite.embedding.provider!=suite.question.provider else key
    origins={}
    with suite.question_session(api_key=key) as generate:
        for j,packet in enumerate(plans):
            progress("Proposing questions",j,len(plans))
            examples=[dict(e,text=texts[int(e["id"].split("-")[-1])][:1600]) for e in packet["examples"]]
            for q in generate(examples,limit=opts["discovery"]["questions_per_packet"],
                              mode=packet["mode"],allow_empty=True):
                if q.id not in dropped and q.id not in existing:
                    bank.setdefault(q.id,question_json(q,status="candidate",priority=0,pinned=False,
                                                       origin=packet["mode"]))
                    if j not in origins.setdefault(q.id,[]):
                        origins[q.id].append(j)
    pool=list(bank.values())
    workers=opts["discovery"]["workers"]
    rank_opts=dict(cap=opts["discovery"]["question_cap"],min_evidence=.4,redundancy=.15)
    if use_labels and not pool:
        raise ValueError("No proposed questions passed the evidence-format checks.")
    questions=[read_question(q) for q in pool]
    if not use_labels:
        # Only contrasting rows need API scores; keep frozen targets aligned.
        screen_mask=np.logical_or.reduce([a>=0 for _,a,_ in planned])
        hold_mask=np.logical_or.reduce([h>=0 for _,_,h in planned])
        screen,hold=screen[screen_mask],hold[hold_mask]
        planned=[(p,a[screen_mask],h[hold_mask]) for p,a,h in planned]
    scores=score(suite,[texts[i] for i in screen],questions,cache_path,workers,progress,
                 "Screening candidates",key=decision_key) if pool and (use_labels or origins) else None
    exploration=None
    if use_labels:
        ranks=dict(rank_supervised_questions(scores,groups[screen],**rank_opts))
        for i,q in enumerate(pool):
            q["utility"]=ranks.get(i,0.)
            if q["status"] in {"candidate","excluded"}:
                q["status"]="ready" if i in ranks else "excluded"
    else:
        reports={}
        if origins:
            held=score(suite,[texts[i] for i in hold],questions,cache_path,workers,
                       progress,"Validating new distinctions",key=decision_key)
            reports=evaluate_candidates(scores,held,planned,
                {i:origins[q["id"]] for i,q in enumerate(pool) if q["id"] in origins},
                [i for i,q in enumerate(pool) if q["id"] in existing])
        for i,q in enumerate(pool):
            if i in reports:
                report=reports[i]
                q.update(validation=report,utility=report.get("gain",0.),
                         status="ready" if report["accepted"] else "excluded")
        exploration={
            "packets":[{"lane":p["mode"],"cluster_ids":p["cluster_ids"],
                        "calibration":int((s>=0).sum()),"validation":int((h>=0).sum())}
                       for p,s,h in planned],
            "proposed":len(origins),
            "validated":sum(r["accepted"] for r in reports.values()),
        }
    merges=[]
    if scores is not None and len(pool)>1 and len(hold)>=4:
        question_bank=[read_question(q) for q in pool]
        proof=QuestionMergeSettings(suite.embedding.provider,suite.embedding.model,
                                    cosine_threshold=opts["discovery"]["merge_threshold"])
        vectors=suite.embed_questions(question_bank,cache_dir=path/"model_cache",api_key=embedding_key)
        comparisons=[(p["mode"],s,h) for p,s,h in planned] if not use_labels else [("classes",groups[screen],groups[hold])]
        eligible=[i for i,q in enumerate(pool) if use_labels or (q["status"]=="ready" and not q.get("pinned"))]
        groups_to_merge=tight_groups(vectors[eligible],proof.cosine_threshold) if len(eligible)>1 else []
        for group in groups_to_merge[:3]:
            ids=[eligible[i] for i in group]
            if any(pool[i].get("pinned") for i in ids):
                continue
            old=[question_bank[i] for i in ids]
            held=score(suite,[texts[i] for i in hold],old,cache_path,workers,progress,"Checking overlap",key=decision_key)
            alternatives=[]
            for k,i in enumerate(ids):
                report=validate_replacement(scores[:,ids,:],held,scores[:,i:i+1,:],
                                            held[:,k:k+1,:],comparisons,proof)
                if report["accepted"]:
                    alternatives.append((report["feature_error"],pool[i],report))
            if alternatives:
                _,chosen,report=min(alternatives,key=lambda a:a[0])
                merges.append({"originals":[q.id for q in old],"replacement":chosen["id"],"report":report})
            else:
                candidate=suite.rewrite_questions(old,cache_dir=path/"model_cache",api_key=key)
                if candidate is not None and candidate.id not in bank and candidate.id not in dropped:
                    cs=score(suite,[texts[i] for i in screen],[candidate],cache_path,workers,progress,"Scoring rewrite",key=decision_key)
                    ch=score(suite,[texts[i] for i in hold],[candidate],cache_path,workers,progress,"Validating rewrite",key=decision_key)
                    report=validate_replacement(scores[:,ids,:],held,cs,ch,comparisons,proof)
                    if report["accepted"]:
                        q=question_json(candidate,status="excluded",priority=0,pinned=False,
                                        origin="validated merge candidate",utility=max(pool[i]["utility"] for i in ids))
                        pool.append(q)
                        merges.append({"originals":[z.id for z in old],"replacement":candidate.id,"report":report})
    pool.extend(dict(q) for q in choices.values() if q["status"]=="removed")
    return {"questions":pool,"merges":merges,"mode":mode,"round":current["number"]+1,
            "screen_count":len(screen),"validation_count":len(hold),"profile":opts["discovery"]["profile"],"tier":opts["discovery"]["tier"],
            **({"exploration":exploration} if exploration is not None else {})}


def bank_selection(questions, cap):
    pins=[q for q in questions if q.get("pinned") and q["status"]!="removed"]
    if len(pins)>cap:
        raise ValueError("Pinned questions exceed the cap. Unpin some or raise the cap.")
    options=[q for q in questions if q["status"]=="ready" and not q.get("pinned")]
    options.sort(key=lambda q:(-q.get("priority",0),-q.get("utility",0),q["id"]))
    return (pins+options)[:cap]


def evaluate(x, features, docs, frame, *, hybrid=None):
    included=frame["selected"]
    local={i:j for j,i in enumerate(included)}
    train=[local[i] for i in frame["train"] if i in local]
    test=[local[i] for i in frame["test"] if i in local]
    if len(train)<4 or not test:
        return {"notice":"No eligible held-out labels remain."}
    target=[docs[i]["label"] for i in included]
    y_train=np.asarray([target[i] for i in train])
    y_test=np.asarray([target[i] for i in test])
    seen=set(y_train)
    keep=[i for i,t in enumerate(y_test) if t in seen]
    test=[test[i] for i in keep]
    y_test=y_test[keep]
    if len(set(y_test))<2:
        return {"notice":"Need usable held-out examples from at least two training classes."}
    options={"TF-IDF":x}
    if hybrid is not None:
        options["TF-IDF + text embeddings (SVD)"]=hybrid
    if features.shape[1]:
        clean=np.nan_to_num(features,nan=0.0)
        options.update({"Questions only":clean,"TF-IDF + questions":sparse.hstack([x,clean],format="csr")})
        if hybrid is not None:
            options["Hybrid baseline + questions"]=np.column_stack([hybrid,clean])
    metrics={}
    for name,mat in options.items():
        pred=RandomForestClassifier(n_estimators=100,random_state=frame["seed"],min_samples_leaf=2,
                                    n_jobs=2,class_weight="balanced_subsample").fit(mat[train],y_train).predict(mat[test])
        metrics[name]={"balanced_accuracy":float(balanced_accuracy_score(y_test,pred)),
                       "macro_f1":float(f1_score(y_test,pred,average="macro",zero_division=0))}
    return {"representations":metrics,"train":len(train),"holdout":len(test),
            "holdout_coverage":len(test)/max(frame["test_original"],1)}


def cluster_metrics(labels, previous=None):
    present=labels>=0
    out={"clusters":int(len(np.unique(labels[present]))),"coverage":float(present.mean())}
    if previous is not None and len(previous)==len(labels) and np.any(previous>=0):
        out["transition_ari"]=float(adjusted_rand_score(previous,labels))
    return out
