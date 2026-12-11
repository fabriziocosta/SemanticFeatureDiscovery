"""Interactive orchestration around the existing discovery/model components."""
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import tempfile

import numpy as np
from scipy import sparse
from scipy.stats import qmc
from sklearn.cluster import AgglomerativeClustering, HDBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score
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


from experiments.news20.benchmark_models import read_profiles
from exploration import exploratory_reserve, plan_exploration, evaluate_candidates
from hierarchical_density import hierarchical_density_tree
from shortlist import RetrievalIndex, project
from tree_clusters import InfeasibleTreeCut, cut_tree, cut_tree_coarse, density_tree, euclidean_tree

PROFILES = read_profiles(Path(__file__).resolve().parents[2] / "notebooks/00_configure_experiment.ipynb")
ONLINE_DECISION = PROFILES["openrouter"]["decision"]
MODEL_PRESETS = {
    provider: {"fast": dict(models), "accurate": {**models, **{
        "ollama": {"question": "gemma4:12b-mlx", "decision": "kev:9b-nvfp4", "embedding": "embeddinggemma-2:740m"},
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
HIERARCHICAL_TREE_METHODS = {"density_tree_hierarchical", "density_tree_hierarchical_local"}
TREE_METHODS = {"mst", "density_tree", *HIERARCHICAL_TREE_METHODS}
LOCAL_DENSITY_NEIGHBORS = 64

VIEW = {"n_msts":3, "gravity_strength":0., "mean_shift_iterations":0, "n_epochs":60}
DEFAULTS = {
    "filters":{"min_words":0,"max_words":0,"outliers_on":False,"outlier_percent":0.,
               "max_documents":0,"per_class":0,"max_classes":0,"folder_labels":False,
               "seed":42},
    "display":{"method":"imste",**VIEW,"n_msts":5,"num_tries":20,"tuning_scope":"all",
               "umap_neighbors":15,"umap_min_dist":.1,"umap_metric":"euclidean"},
    "analysis":{**VIEW,"n_components":3,"mst_neighbors":15,"reference_components":50,"reference_kind":"hybrid","alpha":.5},
    "cluster":{"algorithm":"density_tree_hierarchical_local","n_clusters":5,"n_clusters_increment":0,"mst_min_size":1,"min_cluster_size":5,"min_samples":3,"cluster_selection_method":"eom"},
    "discovery":{"profile":"ollama","tier":"fast","workers":4,"review_questions":False,"question_cap":100,"packets":3,
                 "questions_per_packet":3,"scoring_mode":"hybrid","scoring_top_k":500,
                 "scoring_semantic_weight":.5,"merge_threshold":.92,"allow_hosted":False,"title_representatives":5},
}


def validated(section, custom=None):
    custom = custom or {}
    defaults = DEFAULTS[section]
    if section=="filters" and isinstance(custom,dict):
        custom={k:v for k,v in custom.items() if k!="mode"}  # Older Studio workspaces.
    if section=="discovery" and isinstance(custom,dict):
        custom={k:v for k,v in custom.items() if k!="rounds"}  # Older saved runs.
    if not isinstance(custom,dict) or set(custom)-set(defaults):
        raise ValueError(f"Invalid {section} options.")
    out = {**defaults, **custom}
    ranges = {
        "min_words":(0,1000000), "max_words":(0,1000000), "outlier_percent":(0,50),
        "max_documents":(0,25000),"per_class":(0,25000),"max_classes":(0,25000),"seed":(0,2**32-1),
        "n_msts":(1,30),"gravity_strength":(0,5),"mean_shift_iterations":(0,25),
        "umap_neighbors":(2,300),"umap_min_dist":(0,1),
        "num_tries":(1,100),"n_components":(2,24),"mst_neighbors":(2,300),"reference_components":(2,200),
        "n_clusters":(1,25000),"n_clusters_increment":(0,25000),"mst_min_size":(1,25000),"min_cluster_size":(2,25000),"min_samples":(1,25000),"workers":(1,32),
        "question_cap":(1,100),"packets":(1,10),"questions_per_packet":(1,8),
        "merge_threshold":(.5,1),"title_representatives":(1,20),"alpha":(0,1),"scoring_semantic_weight":(0,1),
    }
    for k,v in out.items():
        d = defaults[k]
        if type(d) is bool and type(v) is not bool:
            raise ValueError(f"{k} must be a checkbox.")
        if k=="scoring_top_k" and (type(v) is not int or v<1):
            raise ValueError("Shortlist size must be a positive whole number.")
        if k=="n_epochs" and (type(v) is not int or v<1):
            raise ValueError("n_epochs must be a positive whole number.")
        if k in ranges:
            a,b = ranges[k]
            allowed = (float,int) if type(d) is float else (int,)
            if type(v) not in allowed or not a <= v <= b:
                raise ValueError(f"{k} must be between {a} and {b}.")
    for k, allowed in {"method":{"imste","umap"},"tuning_scope":{"all","internal"},"umap_metric":{"euclidean","cosine","manhattan"},"cluster_selection_method":{"eom","leaf"},
                       "scoring_mode":{"exhaustive","lexical","hybrid"},"reference_kind":{"hybrid","lexical","lexical_only"},"algorithm":{"hdbscan",*TREE_METHODS},"profile":set(PROFILES),"tier":{"fast","accurate"}}.items():
        if k in out and (not isinstance(out[k], str) or out[k] not in allowed):
            raise ValueError(f"Invalid {k}.")
    if section=="analysis" and out["reference_kind"]=="lexical":
        out["reference_kind"]="hybrid"  # Accept the old lexical setting without using it for new work.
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


def fit_tfidf(texts):
    vectorizer = TfidfVectorizer(ngram_range=(1,2),min_df=1,max_features=60_000,
                                sublinear_tf=True,dtype=np.float32)
    return vectorizer, vectorizer.fit_transform(texts)


def init_reference(path, docs, selected):
    texts = [docs[i]["text"] for i in selected]
    if len(texts)<4:
        raise ValueError("Need at least four included documents to make a map.")
    _, x = fit_tfidf(texts)
    sparse.save_npz(path/"lexical.npz",x)
    return x


def lexical_reference(x, components, seed, fit_rows=None):
    fit = x if fit_rows is None else x[fit_rows]
    k = min(components,x.shape[1]-1,fit.shape[0]-1)
    if k<2:
        return normalize(x.toarray())
    return normalize(TruncatedSVD(n_components=k,random_state=seed).fit(fit).transform(x))


def reference_blocks(x, components, seed, fit_rows, embedded=None):
    """Fit the baseline blocks and retain the projections for future questions."""
    fit_rows = np.asarray(fit_rows, dtype=int)
    blocks = (x,) if embedded is None else (x, embedded)
    width = min(components, len(fit_rows), *(block.shape[1] for block in blocks))
    def reduce(block):
        if block.shape[1] == 1:
            basis = np.empty((0,1),dtype=np.float32)
        else:
            basis = TruncatedSVD(n_components=width, random_state=seed).fit(block[fit_rows]).components_
        return project(block,basis), basis
    return [reduce(block) for block in blocks]


def make_reference(x, components, seed, fit_rows, embedded):
    blocks = reference_blocks(x,components,seed,fit_rows,embedded)
    return np.asarray(np.column_stack([z for z,_ in blocks])/np.sqrt(len(blocks)),dtype=np.float32)


def save_retrieval(path, vectorizer, blocks):
    lexical, lexical_components = blocks[0]
    arrays = dict(vocabulary=np.asarray(list(vectorizer.vocabulary_)),
                  indices=np.asarray(list(vectorizer.vocabulary_.values())),
                  idf=vectorizer.idf_, lexical=lexical, lexical_components=lexical_components)
    if len(blocks)==2:
        arrays["semantic"],arrays["semantic_components"]=blocks[1]
    atomic_npz(path/"retrieval.npz",**arrays)


def load_retrieval(path):
    with np.load(path/"retrieval.npz",allow_pickle=False) as arrays:
        vocabulary = dict(zip(arrays["vocabulary"].tolist(), arrays["indices"].tolist(), strict=True))
        vectorizer = TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,dtype=np.float32,vocabulary=vocabulary)
        # fit one synthetic document to initialise sklearn's fixed vocabulary, then restore the fitted IDF.
        vectorizer.fit(["placeholder"])
        vectorizer.idf_ = arrays["idf"]
        return RetrievalIndex(vectorizer,arrays["lexical_components"],arrays["lexical"],
                              arrays.get("semantic_components"),arrays.get("semantic"))


def reference_signature(analysis, discovery):
    """Changing these settings starts a new baseline, not an in-place rewrite."""
    if analysis.get("reference_kind")=="lexical_only":
        return {"kind":"lexical_only","components_per_block":analysis["reference_components"]}
    profile=discovery["profile"]
    return {"kind":"hybrid","components_per_block":analysis["reference_components"],
            "provider":profile,"model":MODEL_PRESETS[profile][discovery.get("tier", "fast")]["embedding"]}


def blend(ref, features, alpha=.5):
    """Keep both blocks, giving questions alpha of average squared L2 norm.

    A zero-weight block contributes no distance, but retains its columns.
    If there is no variation in the answers yet, use the text baseline.
    """
    if not features.shape[1]:
        return ref
    clean = np.where(np.isfinite(features),features,0.)
    clean = clean - clean.mean(axis=0)
    answer_norm=np.sqrt(np.mean(np.sum(clean**2,axis=1)))
    if alpha == 0 or answer_norm <= 1e-8:
        return np.column_stack((ref,np.zeros_like(clean)))
    reference_norm=np.sqrt(np.mean(np.sum(ref.astype(float)**2,axis=1)))
    if reference_norm <= 1e-8:
        return np.column_stack((np.zeros_like(ref),clean/answer_norm))
    return np.column_stack((np.sqrt(1-alpha)*ref/reference_norm,
                            np.sqrt(alpha)*clean/answer_norm))


def counted(count, singular, plural=None):
    return f"{count:,} {singular if count == 1 else (plural or singular+'s')}"


def layout(x, settings, dimensions, seed, progress):
    documents=counted(len(x),"document")
    progress(f"Preparing {dimensions}D layout for {documents}")
    # Never set graph size at or above the number of rows.
    opts = {k:v for k,v in settings.items() if not k.startswith("umap_") and k not in
            {"method","reference_components","reference_kind","n_components","num_tries","tuning_scope","alpha"}}
    opts["n_msts"] = min(opts["n_msts"], len(x)-1)
    opts["mst_neighbors"] = min(opts.get("mst_neighbors",15),len(x)-1)
    opts["gravity_neighbors"] = min(15,len(x)-1)
    opts["mean_shift_neighbors"] = min(100,len(x)-1)
    if len(x)<4 or np.unique(x,axis=0).shape[0]<2:
        raise ValueError("Need at least four included texts and some variation for IMSTE.")
    coordinates = IteratedMinimumSpanningTreeEmbedder(
        **opts,n_components=dimensions,random_state=seed,
        progress_callback=lambda i,n: progress(f"Optimising {dimensions}D layout for {documents} · {counted(n,'epoch')}",i,n),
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
    documents=counted(len(x),"document")
    if algorithm in TREE_METHODS:
        count, minimum = params["n_clusters"], params["mst_min_size"]
        if count > len(x):
            raise ValueError(f"Number of clusters ({count}) exceeds included documents ({len(x)}).")
        if count*minimum > len(x):
            raise InfeasibleTreeCut(
                f"{count} clusters of at least {minimum} documents require {count*minimum} documents; "
                f"only {len(x)} are included. Lower either clustering setting or include more documents."
            )
        if progress:
            progress(f"Clustering {documents} into {counted(count,'cluster')}")
        if count == 1:
            return np.zeros(len(x), dtype=int)
        if count == len(x):
            return np.arange(len(x), dtype=int)
        if algorithm in HIERARCHICAL_TREE_METHODS:
            local_k = LOCAL_DENSITY_NEIGHBORS if algorithm == "density_tree_hierarchical_local" else None
            tree = hierarchical_density_tree(x, density_neighbors=local_k, progress=progress)
            return cut_tree_coarse(*tree, count, minimum, progress=progress)
        if algorithm == "density_tree":
            tree = density_tree(x, progress=progress)
            return cut_tree(*tree, count, minimum, progress=progress)
        if minimum > 1:
            return cut_tree(*euclidean_tree(x), count, minimum, progress=progress)
        # Euclidean single linkage uses an exact MST in scikit-learn. Cutting
        # its hierarchy at k groups removes the k-1 longest edges without
        # materializing a dense distance matrix (including zero-length edges).
        labels = AgglomerativeClustering(n_clusters=count, linkage="single", metric="euclidean").fit_predict(x)
        _, first = np.unique(labels, return_index=True)
        return np.argsort(np.argsort(first))[labels]  # Number groups by their first document.
    if len(x) < cluster_required_rows(params):
        raise ValueError("Cluster size and samples must not exceed included documents.")
    if progress:
        progress(f"Clustering {documents} with HDBSCAN")
    return np.maximum(HDBSCAN(**params, n_jobs=1, copy=True).fit_predict(x), -1)


def umap_display_layout(x, settings, seed, progress):
    """Project the existing round representation for display, not clustering."""
    if len(x)<4 or np.unique(x,axis=0).shape[0]<2:
        raise ValueError("Need at least four included texts and some variation for UMAP.")
    neighbors=min(settings["umap_neighbors"],len(x)-1)
    documents=counted(len(x),"document")
    progress(f"Drawing the UMAP map for {documents} · {neighbors} neighbors")
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ValueError("UMAP needs umap-learn. Install the Studio requirements and try again.") from exc
    points=np.asarray(UMAP(n_components=2,n_neighbors=neighbors,min_dist=settings["umap_min_dist"],
                           metric=settings["umap_metric"],random_state=seed,n_jobs=1).fit_transform(x),dtype=float)
    if points.shape!=(len(x),2) or not np.isfinite(points).all():
        raise ValueError("UMAP did not return finite 2D coordinates.")
    progress(f"Drew the UMAP map for {documents}",1,1)
    return points


def _display_tuning_candidates(settings, count, seed):
    """Sample force and optimiser settings, with optional changes to manual controls."""
    search = {
        "learning_rate": lambda u: .01+.09*u,
        "negative_ratio": lambda u: int(1+10*u),
        "lambda_rep": lambda u: .15+.7*u,  # Attraction gets the complementary share.
        "logistic_margin": lambda u: .5+1.5*u,
        "logistic_temperature": lambda u: .15+.85*u,
        "epsilon": lambda u: 10.**(-5+2*u),  # Attraction smoothing around the default 1e-4.
    }
    if settings.get("tuning_scope", "all") == "all":
        search.update({
            "n_msts": lambda u: int(3+28*u),
            "gravity_strength": lambda u: float(u),
            "mean_shift_iterations": lambda u: int(6*u),
        })
    # Every try shares the same epoch budget and random seed.
    for sample in qmc.LatinHypercube(d=len(search), seed=seed).random(count):
        yield {**settings, **{key: convert(u) for (key,convert),u in zip(search.items(),sample)}}


def display_layout(x, settings, seed, progress, *, labels=None, cluster_options=None):
    """Generate the display coordinates independently of the analysis embedding."""
    if settings.get("method")=="umap":
        return umap_display_layout(x,settings,seed,progress)
    tries = settings.get("num_tries", DEFAULTS["display"]["num_tries"])
    if tries == 1:
        return layout(x, settings, 2, seed, progress)

    phase = f"Tuning the 2D map for {counted(len(x),'document')} · {counted(tries,'try','tries')}"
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

    candidates = [settings, *_display_tuning_candidates(settings, tries-1, seed)]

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


def score(suite, texts, bank, cache_path, workers, progress, phase="Scoring documents", *, key=None, candidate_mask=None):
    phase=f"{phase} · {counted(len(bank),'question')} × {counted(len(texts),'document')}"
    parts = []
    for start in range(0,len(texts),24):
        progress(phase,start,len(texts))
        backend = suite.decision_backend(api_key=key)
        try:
            result=score_with_backend(
                backend,texts[start:start+24],bank, cache_path=cache_path, workers=workers,
                max_chars=12_000,adaptive_workers=True,allow_requests=True,
                **({"candidate_mask":candidate_mask[start:start+24]} if candidate_mask is not None else {}),
                progress_callback=lambda n,total: progress(phase,start+n,len(texts)),
            )
        finally:
            backend.close()
        parts.append(result)
    progress(phase,len(texts),len(texts))
    return np.concatenate(parts,axis=0) if parts else np.empty((0,len(bank),3))


def scoring_texts(docs):
    packet=[{"id":i} for i in range(len(docs))]
    return [row["text"] for row in attach_text(packet,docs)]


class InsufficientComparisonExamples(ValueError):
    """There is no valid automatic contrast; a user bank can still be scored."""


@dataclass(frozen=True)
class QuestionPlan:
    packets: list[dict]
    screen_rows: np.ndarray
    held_rows: np.ndarray
    # Contrasts use -1 for documents outside the groups being compared.
    contrasts: list

    def scoped(self):
        screen=np.logical_or.reduce([a>=0 for _,a,_ in self.contrasts])
        held=np.logical_or.reduce([b>=0 for _,_,b in self.contrasts])
        return QuestionPlan(self.packets,self.screen_rows[screen],self.held_rows[held],
                            [(p,a[screen],b[held]) for p,a,b in self.contrasts])

    def merge_contrasts(self):
        return [(p["mode"],a,b) for p,a,b in self.contrasts]


@dataclass(frozen=True)
class QuestionServices:
    suite: ModelSuite
    generation_key: str | None
    decision_key: str | None
    embedding_key: str | None
    cache_path: Path
    workers: int

    @classmethod
    def from_options(cls, options, credentials, cache_path):
        suite=model_suite(options)
        # Resolve each provider once. Hosted writing and decisions can differ.
        keys={provider:credentials(provider) for provider in dict.fromkeys(
            (suite.question.provider,suite.decision.provider,suite.embedding.provider))}
        return cls(suite,keys[suite.question.provider],keys[suite.decision.provider],
                   keys[suite.embedding.provider],cache_path,options["workers"])

    def score_rows(self, texts, rows, questions, progress, phase):
        return score(self.suite,[texts[i] for i in rows],questions,self.cache_path,
                     self.workers,progress,phase,key=self.decision_key)


def _read_reference(path):
    saved=path/"reference.npz"
    if saved.is_file():
        with np.load(saved) as data:
            return data["matrix"]
    return None


def _plan_question_comparisons(path, current, opts):
    seed=current["seed"]
    with np.load(path/current["file"]) as data:
        semantic,coordinates,frozen=(data[name] for name in ("features","analysis","clusters"))
    if not coordinates.shape[1]:
        raise ValueError("Run clustering before proposing questions.")
    anchor=_read_reference(path)
    prompt,screen,held=exploratory_reserve(frozen,seed+current["number"])
    if not len(prompt) or not len(screen):
        raise InsufficientComparisonExamples("No groups have enough documents to propose and screen questions.")
    if anchor is None:
        x=sparse.load_npz(path/"lexical.npz")
        anchor=lexical_reference(x,opts["analysis"]["reference_components"],seed,prompt)
    contrasts=plan_exploration(frozen,coordinates,anchor,semantic,(prompt,screen,held),
                               budget=opts["discovery"]["packets"],round_number=current["number"],seed=seed)
    plan=QuestionPlan([p for p,_,_ in contrasts],screen,held,contrasts)
    if not plan.packets:
        raise InsufficientComparisonExamples(
            "No eligible comparison packets with enough documents to validate both sides. "
            "Try fewer clusters or a larger sample.")
    return plan.scoped()


def _initial_question_bank(retained, audit, choices):
    decisions={q["id"]:q for q in audit}
    dropped={i for i,q in {**decisions,**choices}.items() if q.get("status")=="removed"}
    bank={q["id"]:dict(q) for q in retained if q["id"] not in dropped}
    bank.update({i:dict(q) for i,q in choices.items() if q["status"]=="ready"})
    return bank,dropped


def _generate_question_candidates(plan, texts, limit, bank, dropped, services, progress, on_drafts):
    """Return draft questions and the packet(s) that produced each new ID."""
    working=dict(bank)
    origins={}
    comparisons=counted(len(plan.packets),"comparison")
    with services.suite.question_session(api_key=services.generation_key) as generate:
        for j,packet in enumerate(plan.packets):
            progress(f"Proposing questions · comparison {j+1:,} of {len(plan.packets):,} "
                     f"· {counted(len(packet['examples']),'example')} · {counted(len(origins),'new question')} so far",
                     j,len(plan.packets))
            examples=[dict(e,text=texts[int(e["id"].split("-")[-1])][:1600]) for e in packet["examples"]]
            seen_before=len(origins)
            for question in generate(examples,limit=limit,mode=packet["mode"],allow_empty=True):
                if question.id in dropped or question.id in bank:
                    continue
                working.setdefault(question.id,question_json(question,status="candidate",priority=0,pinned=False,
                                                              origin=packet["mode"]))
                if j not in origins.setdefault(question.id,[]):
                    origins[question.id].append(j)
            if on_drafts is not None and len(origins)>seen_before:
                on_drafts(list(working.values()))
    progress(f"Proposed {counted(len(origins),'new question')} from {comparisons}",
             len(plan.packets),len(plan.packets))
    return list(working.values()),origins


def _screen_question_candidates(pool, origins, retained, plan, texts, services, progress):
    """Mark decisions in the working bank; return scores for merge validation."""
    questions=[read_question(q) for q in pool]
    screened=None
    reports={}
    if origins:
        screened=services.score_rows(texts,plan.screen_rows,questions,progress,"Screening candidates")
        held=services.score_rows(texts,plan.held_rows,questions,progress,"Validating new distinctions")
        reports=evaluate_candidates(screened,held,plan.contrasts,
            {i:origins[q["id"]] for i,q in enumerate(pool) if q["id"] in origins},
            [i for i,q in enumerate(pool) if q["id"] in retained])
    for i,report in reports.items():
        pool[i].update(validation=report,utility=report.get("gain",0.),
                       status="ready" if report["accepted"] else "excluded")
    audit={
        "packets":[{"lane":p["mode"],"cluster_ids":p["cluster_ids"],
                    "calibration":int((screen>=0).sum()),"validation":int((hold>=0).sum())}
                   for p,screen,hold in plan.contrasts],
        "proposed":len(origins),
        "validated":sum(report["accepted"] for report in reports.values()),
    }
    return screened,audit


def _propose_validated_merges(pool, screened, dropped, plan, texts, threshold, services, cache_dir, progress):
    """Return merge suggestions and any new, excluded replacement drafts."""
    if screened is None or len(pool)<=1 or len(plan.held_rows)<4:
        return [],[]
    suite=services.suite
    question_bank=[read_question(q) for q in pool]
    seen={q["id"] for q in pool}|dropped
    settings=QuestionMergeSettings(suite.embedding.provider,suite.embedding.model,cosine_threshold=threshold)
    progress(f"Checking {counted(len(question_bank),'question')} for overlap")
    vectors=suite.embed_questions(question_bank,cache_dir=cache_dir,api_key=services.embedding_key)
    comparisons=plan.merge_contrasts()
    eligible=[i for i,q in enumerate(pool) if q["status"]=="ready" and not q.get("pinned")]
    groups=tight_groups(vectors[eligible],settings.cosine_threshold) if len(eligible)>1 else []
    merges,replacements=[],[]
    for group in groups[:3]:
        ids=[eligible[i] for i in group]
        if any(pool[i].get("pinned") for i in ids):
            continue
        originals=[question_bank[i] for i in ids]
        held=services.score_rows(texts,plan.held_rows,originals,progress,"Checking overlap")
        original_scores=screened[:,ids,:]
        alternatives=[]
        for k,i in enumerate(ids):
            report=validate_replacement(original_scores,held,screened[:,i:i+1,:],
                                        held[:,k:k+1,:],comparisons,settings)
            if report["accepted"]:
                alternatives.append((report["feature_error"],pool[i]["id"],report))
        if alternatives:
            _,replacement,report=min(alternatives,key=lambda item:item[0])
        else:
            candidate=suite.rewrite_questions(originals,cache_dir=cache_dir,api_key=services.generation_key)
            if candidate is None or candidate.id in seen:
                continue
            screen=services.score_rows(texts,plan.screen_rows,[candidate],progress,"Scoring rewrite")
            check=services.score_rows(texts,plan.held_rows,[candidate],progress,"Validating rewrite")
            report=validate_replacement(original_scores,held,screen,check,comparisons,settings)
            if not report["accepted"]:
                continue
            replacement=candidate.id
            seen.add(replacement)
            replacements.append(question_json(candidate,status="excluded",priority=0,pinned=False,
                                origin="validated merge candidate",utility=max(pool[i]["utility"] for i in ids)))
        merges.append({"originals":[q.id for q in originals],"replacement":replacement,"report":report})
    return merges,replacements


def propose(path, current, docs, opts, audit, progress, credentials, cache_path, *, choices=None, on_drafts=None):
    """Build the next reviewable bank without publishing or changing a saved map."""
    settings=opts["discovery"]
    choices=choices or {}
    bank,dropped=_initial_question_bank(current["bank"],audit,choices)
    removed=[dict(q) for q in choices.values() if q["status"]=="removed"]
    details={"round":current["number"]+1,"profile":settings["profile"],"tier":settings["tier"]}
    try:
        plan=_plan_question_comparisons(path,current,opts)
    except InsufficientComparisonExamples:
        has_ready=any(q["status"]=="ready" for q in bank.values())
        if not has_ready and not current["bank"]:
            raise
        source="Using your question bank." if has_ready else "Using the text baseline alone."
        return {**details,"questions":[*bank.values(),*removed],"merges":[],"screen_count":0,
                "validation_count":0,
                "notice":f"Not enough comparison examples for automatic discovery. {source}",
                "exploration":{"packets":[],"proposed":0,"validated":0}}

    texts=scoring_texts([docs[i] for i in current["selected"]])
    services=QuestionServices.from_options(settings,credentials,cache_path)
    pool,origins=_generate_question_candidates(plan,texts,settings["questions_per_packet"],bank,dropped,services,progress,on_drafts)
    screened,exploration=_screen_question_candidates(pool,origins,bank,plan,texts,services,progress)
    merges,replacements=[],[]
    if opts["analysis"].get("reference_kind")!="lexical_only":
        merges,replacements=_propose_validated_merges(pool,screened,dropped,plan,texts,
            settings["merge_threshold"],services,path/"model_cache",progress)
    return {**details,"questions":[*pool,*replacements,*removed],"merges":merges,
            "screen_count":len(plan.screen_rows),"validation_count":len(plan.held_rows),
            "exploration":exploration}


def bank_selection(questions, cap):
    pins=[q for q in questions if q.get("pinned") and q["status"]!="removed"]
    if len(pins)>cap:
        raise ValueError("Pinned questions exceed the cap. Unpin some or raise the cap.")
    options=[q for q in questions if q["status"]=="ready" and not q.get("pinned")]
    options.sort(key=lambda q:(-q.get("priority",0),-q.get("utility",0),q["id"]))
    return (pins+options)[:cap]


def cluster_metrics(labels, previous=None):
    present=labels>=0
    out={"clusters":int(len(np.unique(labels[present]))),"coverage":float(present.mean())}
    if previous is not None and len(previous)==len(labels) and np.any(previous>=0):
        out["transition_ari"]=float(adjusted_rand_score(previous,labels))
    return out
