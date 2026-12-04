# Iterative Semantic Feature Discovery
## Learning interpretable document representations through contrastive questions and multilevel minimum spanning trees

**Research white paper · Version 5 · 3 December 2026 · Research proposal and prototype**

## Abstract

We propose learning compact, interpretable document representations from questions discovered in the corpus. A generative model proposes candidate questions, and a decision model measures two quantities per question: the availability of evidence and the probability of an affirmative answer. In the supervised setting, classifier confusions guide discovery. In the unsupervised setting, iterated minimum spanning trees guide comparisons between neighbouring clusters and among subgroups within a cluster. Question features can then reorganise the corpus and expose new distinctions for a subsequent round. A user-set cap on active questions (100 by default) controls representation width and deployment cost. The News20 prototype implements both discovery modes; we distinguish its current screening rules from stronger validation and budget controls proposed for future experiments.

## 1. Motivation

Consider a corpus of documents represented by dense vectors with hundreds or thousands of coordinates. We seek an alternative representation whose coordinates express properties that a human can understand and inspect directly. For scientific publications, these properties might concern the research question, experimental method, organisms studied, type of evidence or practical application. Each property is expressed as a question that can be evaluated against any document.

The central design principle is to learn the vocabulary of questions from the data. A powerful generative model proposes semantic distinctions; a faster decision model measures them; a numerical learning algorithm determines which distinctions warrant further investigation. The representation itself evolves as this process repeats.

Question-based embeddings and automatically discovered concept bottlenecks have established precedents [1–4]. Our proposed research focuses on the iterative, geometry-guided acquisition of features, especially the complementary use of inter-cluster discrimination and intra-cluster expansion. The aim is to investigate whether this combination produces useful representations with fewer redundant questions and greater semantic resolution across scales.

## 2. Common architecture

Let $X=\{x_1,\ldots,x_N\}$ denote a collection of documents. Let $Q=\{q_1,\ldots,q_M\}$ be a vocabulary of natural language questions. A question should express a single observable property, be meaningful independently of the examples used to generate it, and be answerable using the document alone.

A decision model $S(x,q)$ returns three probabilities: yes, no and insufficient evidence. Two quantities are derived for each document–question pair: applicability $a_q(x)$ and joint support for yes $s_q(x)$. The deployed semantic vector concatenates them in question order:

$\phi_Q(x)=[a_{q_1}(x),s_{q_1}(x),\ldots,a_{q_M}(x),s_{q_M}(x)]^\top.$

With $N$ documents and $M$ questions, the matrix $Z$ has shape $N\times 2M$. A decision-model refusal leaves both values missing. The scores are model estimates; calibration against human judgments remains an independent evaluation task.

The architecture has three independently configurable components:

- **Question generator:** a generative LLM that receives representative groups of documents, existing questions and a discovery objective.
- **Decision model:** a compact question-answering model, cross-encoder or distilled classifier that evaluates a question against a document.
- **Numerical learner:** a classifier, embedding algorithm or clustering procedure that uses the resulting feature matrix and identifies where additional features may be useful.

For a binary generative decision model, one implementation uses the normalised probabilities of the allowed answer tokens. A discriminative alternative predicts a score directly. The prototype adopts a three-way answer policy (supported, contradicted, insufficient evidence), so a missing statement need not be interpreted as evidence against it. A document may provide strong evidence for a weak effect, or weak evidence for a strong effect: model confidence and the magnitude of the property must be kept distinct.


### 2.1 Applicability, conditional affirmation, and the product

For a document and question, distinguish **applicability** $a_q(x)$ from **conditional affirmation** $c_q(x)$. Here applicability means that the supplied document contains enough evidence for an answer, not merely that it concerns the same topic. The conditional score asks how strongly the model favours yes given that the question is answerable. Both lie in $[0,1]$ when defined.

The compact feature is $s_q(x)=a_q(x)c_q(x)$. If these quantities are calibrated estimates of the corresponding event and conditional event, this product is the joint probability that the document is assessable and supports yes. The second factor is not confidence in whichever answer the model chose: a confident no should have a low conditional yes score.

A three-way model supplies $p_Y$, $p_N$ and $p_U$ for yes, no and insufficient evidence. Set $a_q=p_Y+p_N$ and, when $a_q>0$, set $c_q=p_Y/(p_Y+p_N)$. Then $s_q=p_Y$. The factorisation makes the interpretation explicit but does not provide a new scalar when both factors come from this same distribution. If $a_q=0$, define the product as zero and leave the conditional score undefined. A model refusal is missing data, not a zero or a judgement that the question is unanswerable.

The product alone can hide an important difference. A primarily unassessable document with $a_q=0.2$ and $c_q=0.75$ and an assessable document with $a_q=1$ and $c_q=0.15$ both have $s_q=0.15$. The prototype therefore always uses **applicability and product**, $(a_q,s_q)$, and caches the underlying three-way decisions. The pair retains the distribution: $p_U=1-a_q$ and $p_N=a_q-s_q$. Conditional yes is useful for interpretation but is not a third feature.

The cap counts **questions**: 100 retained questions give at most 200 coordinates without doubling the number of model decisions. A product-only representation is a possible research ablation, not a supported mode in the current notebooks. If applicability is intended to mean topical relevance rather than answerability, it needs its own annotation policy and conditional yes model.

### 2.2 Three independent model choices

Configure the **question generator**, **decision scorer**, and **question-text embedder** independently. The generator proposes and, when needed, rewrites questions. The scorer turns each document–question pair into evidence and affirmation features. The embedder maps question text and its evidence rule to a vector used only to find potentially redundant questions. It does not replace the document representation, IMSTE, or the decision scorer.

| Embedding provider | Suggested starting model | Rationale |
| --- | --- | --- |
| OpenAI | [`text-embedding-3-small`](https://developers.openai.com/api/docs/models/text-embedding-3-small) | A straightforward hosted baseline for short texts. |
| OpenRouter | [`qwen/qwen3-embedding-4b`](https://openrouter.ai/qwen/qwen3-embedding-4b) | A hosted Qwen option for multilingual wording and comparison with the local model family. |
| Ollama | [`qwen3-embedding:0.6b`](https://ollama.com/library/qwen3-embedding) | First choice for an all-local run. The small checkpoint is a practical starting point for short questions. Try `qwen3-embedding:4b` if the small model misses too many near-duplicates or proposes too many false matches. |

Expose an independent `embedding.provider` and `embedding.model` in the experiment configuration. Treat these models as defaults to evaluate, not as a quality ranking. Embed every question with the same template and role, L2-normalise the vectors, and compare by cosine similarity within a single embedding space. Cache vectors by provider, model or revision, input-template version, and the exact text and evidence rule. Retune the similarity threshold when changing model or template. Hosted embedding receives question text and evidence rules, not source documents; use Ollama when those questions must also stay local.

## 3. Supervised semantic feature discovery

Given labelled data $\mathcal D=\{(x_i,y_i)\}_{i=1}^N$, the initial question generator receives class names, definitions and representative training documents. It produces both descriptive questions for individual classes and contrastive questions for pairs of classes. All retained questions are evaluated against every document, including documents from classes that did not motivate the question.

A conventional classifier $f_\theta$ is fitted to the semantic features. For example, a multinomial logistic model has class probabilities

$P(y=c\mid x)=\operatorname{softmax}(W\phi_Q(x)+b)_c,$

where $W\in\mathbb R^{C\times 2M}$ and $b\in\mathbb R^C$ for $C$ classes. The coefficients describe associations between question scores and class logits. These associations are not causal explanations.

The classifier provides feedback for further question discovery. Confusion matrices, low margins and validation errors identify classes or documents that require additional distinctions. The LLM receives representative correct and incorrect predictions, with their reference labels, and proposes questions intended to address those weaknesses. Features are retained when they improve performance on development data or contribute complementary semantic coverage.

In the current prototype, the training labels are divided into a prompt pool and a fixed screening pool. Cross-fitted Random Forest predictions on the prompt pool prioritise confused class pairs. The first round uses TF–IDF; later rounds use TF–IDF plus the current question features. For each side, prompts include typical posts, posts misclassified as the other class or close to its boundary, and diverse examples. The scorer never receives class labels. The ranking stage measures how much additional class variation a candidate's two columns explain on the screening pool, conditional on columns already selected. This is an internal selection score, not held-out classifier performance. Later-round predictions cross-fit the classifier, not the full adaptive feature-discovery procedure.

An optional class-level spanning tree can prioritise comparisons between similar classes. Distances may be calculated using class prototypes or a combination of geometry and classification confusion. The confusion-based mechanism can be compared separately with purely geometric edge selection.

The supervised variant can be formulated as a search over question sets:

$Q^*=\arg\min_Q\big[\mathcal L_{\mathrm{dev}}(f_Q)+\lambda |Q|+\gamma R(Q)\big],$

where $f_Q$ is fitted using training data and $R$ penalises redundant features. This is a conceptual objective for a discrete search procedure; the LLM proposes candidates rather than providing an exact optimiser.

## 4. Unsupervised semantic feature discovery

### 4.1 Initialisation

Start with an existing document encoder $h$, producing $H_i=h(x_i)\in\mathbb R^d$. The matrix $H\in\mathbb R^{N\times d}$ remains available throughout discovery as a reference representation. It is not required to be part of the final semantic vector.

At iteration zero, embed $H$ into a low-dimensional space using IMSTE [5]. Cluster the resulting coordinates to obtain provisional groups. The initial partition supplies a first set of semantic comparisons; it is not assumed to be a ground-truth taxonomy.

### 4.2 Iterative update

At iteration $t$, the active semantic matrix is $Z^{(t)}$ and its question vocabulary is $Q^{(t)}$. A numerical geometry $D^{(t)}$ determines the low-dimensional embedding $U^{(t)}$ and partition $\mathcal C^{(t)}$:

$U^{(t)}=E(D^{(t)}),\qquad \mathcal C^{(t)}=\operatorname{Cluster}(U^{(t)}).$

Here $E$ denotes an embedding procedure using a distance function or sparse weighted graph. The groups may change in number and membership after every iteration.

We construct a set of candidate comparisons between groups and within groups. Representative documents are sampled for each comparison and submitted to the generator. The union of generated questions, after screening and selection, defines the next vocabulary:

$Q^{(t+1)}=\operatorname{Select}(Q^{(t)}\cup\Delta Q_{\mathrm{between}}^{(t)}\cup\Delta Q_{\mathrm{within}}^{(t)}).$

Every accepted new question is evaluated globally across the corpus. Existing scores are reused from a cache. The updated matrix is embedded and clustered again. Discovery ends when the budget is exhausted or additional rounds yield insufficient validated semantic improvement.

The procedure can be understood as a sequence of alternating transformations:

```mermaid
flowchart TD
    A[Initial dense document representation] --> B[IMSTE and clustering]
    B --> C[Between clusters: iterated MST comparisons]
    B --> D[Within clusters: local IMSTE and subgroups]
    C --> E[Generate contrastive questions]
    D --> E
    E --> F[Screen and score candidate questions]
    F --> G[Select and accumulate semantic features]
    G --> H[Updated semantic representation]
    H --> B
    A -. reference geometry .-> D
    H --> I[Final question vocabulary and representation]
```

The key difference from merely labelling a cluster is that the resulting questions become coordinates that can reorganise the entire dataset.

## 5. IMSTE at multiple levels

IMSTE constructs a union of spanning-tree iterations and uses rank-dependent attraction together with sampled repulsion to produce low-dimensional coordinates [5]. We propose using the graph construction as a discovery scheduler in addition to using the embedding itself.

### 5.1 Document level

Construct an iterated spanning-tree graph over the documents using their current representation. Embed this graph and cluster the coordinates. The document graph also provides local neighbourhoods for selecting central, diverse and boundary examples. Because projection can distort relationships, we propose retaining access to the graph and pre-projection distances for validating candidate comparisons. Clustering in a higher-dimensional space is an experimental control.

### 5.2 Cluster level: inter-cluster discrimination

Let $\mathcal C^{(t)}=\{C_1,\ldots,C_K\}$. Define a representative for each group in the current feature space, initially using its centroid or medoid. Let $\delta_{ab}$ denote a distance between the representatives of $C_a$ and $C_b$.

Construct $L$ spanning-tree iterations over the cluster graph. For each distinct edge $e=(a,b)$, record the first iteration $r_e$ at which it occurs and define a priority weight

$w_e=1/r_e.$

We can allocate the question generation budget proportionally to $w_e$, optionally adjusted by cluster size, uncertainty or the estimated value of distinguishing the groups. This is a proposed allocation rule; it should be compared with uniform allocation.

Each complete tree has $K-1$ edges. Consequently, the number of distinct comparisons is bounded by

$|E|\leq\min\{L(K-1),K(K-1)/2\}.$

For example, 100 clusters have 4,950 possible unordered pairs. Three tree iterations produce at most 297 distinct pairs. This is a reduction in candidate comparisons, not a claim about end-to-end speed. Repeated or reused edges should be deduplicated before generating prompts.

The first tree connects every cluster and prioritises a low-total-distance connected structure. Subsequent trees add alternative relationships. A spanning tree is not a complete nearest-neighbour graph, and some of its edges may connect distant groups. We therefore propose inspecting edge distances and testing nearest-neighbour and random-pair alternatives at equal budgets. Long bridge edges can still provide useful broad contrasts, but should not be interpreted as evidence that their endpoints are particularly similar.

Centroids may be inadequate for elongated or multimodal groups. Alternative distances include distances between medoids, quantiles of cross-cluster neighbour distances and distances between sets of representatives. These choices are experimental parameters.

### 5.3 Subcluster level: intra-cluster expansion

Discriminating neighbouring clusters encourages questions whose answers are consistent within each group. If this is the sole discovery mechanism, meaningful differences within groups may disappear from the representation. We therefore allocate a separate budget to internal semantic exploration.

For each sufficiently large cluster $C_a$:

1. Extract the documents belonging to $C_a$ and construct a local geometry from their original embeddings, current semantic features or both.
2. Apply IMSTE locally and identify provisional subgroups using clustering at a finer resolution.
3. Construct an iterated spanning-tree graph over these subgroups.
4. Generate questions for selected edges using contrasting representative documents.
5. Validate the resulting questions on independent samples within the parent cluster, and evaluate accepted questions globally.

This procedure can recurse to a bounded depth, subject to minimum subgroup sizes, evidence of semantic structure and a question budget. A cluster with weak evidence of internal structure should not be split mechanically. When no stable subgroups are found, an alternative is to compare diverse local neighbourhoods or samples from distant regions of the reference geometry.

The original dense representation is particularly useful here. If documents have already become indistinguishable in the current semantic space, no local analysis of that space alone can recover the lost distinction. Returning to the original geometry may expose information that has not yet been translated into questions. Direct comparisons of diverse raw documents provide an additional exploration route when the original encoder also misses a distinction.

### 5.4 Global and local feature discovery

| Level | Objects | Operation | Discovery objective |
|---|---|---|---|
| Document | Individual documents | IMSTE and clustering | Identify candidate semantic groups |
| Cluster | Cluster representatives | Iterated spanning-tree comparisons | Distinguish neighbouring groups |
| Subcluster | Local regions inside a group | Recursive IMSTE and spanning trees | Recover internal semantic variation |

A question discovered locally remains a global feature. Its provenance records the region in which it originated, but its applicability is determined independently for every document. This permits questions discovered in one branch to reorganise other branches and allows subsequent global clustering to depart from the original hierarchy.

## 6. Representative sampling and question generation

For a comparison between groups $A$ and $B$, sample a small set of documents from each. A proposed sampling policy combines central examples (typical characteristics), diverse examples (internal coverage) and boundary examples (difficult distinctions). The local graph and document distances can guide all three.

The generator receives the two samples, the current question vocabulary or its relevant subset, and instructions such as:

> Identify observable semantic properties that systematically distinguish the two groups. Express each property as one independent yes/no question that can be answered using a single document. Avoid group identifiers, arbitrary wording differences, individual document references and assumptions about missing information. Prefer questions that capture meaningful differences in topic, method, evidence or purpose. Provide a short rationale and identify the examples supporting each proposed distinction. Do not invent distinctions when the examples provide insufficient evidence.

For intra-cluster comparisons, explicitly ask for distinctions that reveal variation while retaining the shared theme. For supervised discovery, class definitions can be included where useful. In the unsupervised case, the generator receives provisional groups without external class labels.

A question record should include a stable identifier, canonical question text, answer policy, origin iteration, parent group, comparison edge, discovery level, supporting example identifiers, generation model and validation results. Questions may also have paraphrases and optional evidence spans. Provenance records discovery history; it does not establish a formal ontology or logical entailment between questions.

[Appendix A](#appendix-a-prompt-templates-and-worked-query-examples) provides reusable prompts, sampling instructions and worked examples.

**Main-topic relevance.** Generate questions about properties central to a document's main topic, purpose, or claim, not properties that happen to be mentioned in it. A specific method or result qualifies when it materially shapes the article. When scoring, first establish the main focus and judge yes or no only from evidence relevant to that focus. If an article is mainly about rocket navigation and mentions baseball once as an analogy, score a question about baseball rules as insufficient evidence, not yes. An article centrally comparing baseball rules can instead support either yes or no under the evidence rule.

## 7. Feature evaluation and selection

### 7.1 Between-group discrimination

For question $q$, let $\mu_A(q)$ and $v_A(q)$ be the mean and variance of its scores over a validation sample from group $A$. Define

$B_{AB}(q)=\frac{(\mu_A(q)-\mu_B(q))^2}{v_A(q)+v_B(q)+\epsilon},\qquad \epsilon>0.$

This is a regularised Fisher-style criterion. A large value indicates separation relative to within-group variation. Require an additional minimum absolute mean difference, adequate sample sizes and stability across resampling, since small denominators may inflate the ratio.

For global evaluation, aggregate over the relevant cluster edges, using normalised edge weights. A feature may also be retained for distinguishing a single important pair; a global average should not systematically eliminate specialised questions.

### 7.2 Within-group expansion

A first measure of internal resolution is

$V_A(q)=\operatorname{Var}_{x\in A}[s_q(x)].$

High variance is not sufficient evidence of meaningful structure. A noisy decision model may generate the same effect. If $A$ has provisional subgroups $A_1,\ldots,A_J$, we can apply $B_{A_uA_v}(q)$ to selected local edges, testing whether the variation corresponds to reproducible distinctions. Alternatively, evaluate the association between scores and independently validated local neighbourhoods. Human assessment or a stronger judge should verify that the feature expresses a coherent property.

A useful diagnostic decomposes the global score variance for a partition $\mathcal C$:

$\operatorname{Var}(s_q(X))=\operatorname{Var}_{C\sim\mathcal C}(\mathbb E[s_q(X)\mid C])+\mathbb E_{C\sim\mathcal C}(\operatorname{Var}(s_q(X)\mid C)).$

The two terms quantify between-group and within-group variation, with groups weighted by their empirical frequencies. The proposed method deliberately acquires features from both sources. Local comparisons can be balanced independently so that rare but coherent groups are not ignored.

### 7.3 Reliability, redundancy and budget

Screen candidate questions using three complementary sources of evidence: human annotation on a small sample, agreement with a stronger reference judge, and stability under meaning-preserving paraphrases. Agreement between models alone is not sufficient to establish correctness.

Remove near-duplicate and complementary questions by examining textual equivalence and score correlation, including negative correlations. Global correlation should be supplemented by correlation within the groups that motivated discovery: two globally similar questions may differ meaningfully in a small region. Avoid retaining a large number of paraphrases of the same property, since doing so would implicitly overweight it in the geometry.

One possible selection objective is

$\max_{Q:|Q|\leq M_{\max}}\left[\lambda_B F_B(Q)+\lambda_W F_W(Q)+\lambda_S F_S(Q)-\lambda_R R(Q)-\lambda_C C(Q)\right],$

where $F_B$ measures coverage of validated inter-cluster distinctions, $F_W$ measures coverage of validated local distinctions, $F_S$ measures reliability, $R$ measures redundancy and $C$ measures evaluation cost. All terms should be scaled to comparable ranges. In an initial implementation, use greedy selection and separate feature quotas for global and local discovery rather than attempting to optimise the full set objective.

Before committing to full-corpus evaluation, score candidate questions on independent validation samples. Accept promising questions, then populate their columns across the entire corpus. Separate the examples used for question generation from those used to validate it.

### 7.4 A hard feature cap and a practical ranking rule

Set a user-configurable maximum $M_{\max}$ on the number of active question features, with **100 as the proposed default**. Enforce $|Q^{(t)}|\le M_{\max}$ at every round. This is a cardinality regulariser: questions compete for limited space, discouraging redundant and weakly supported distinctions. It also bounds the width of the representation and the per-document cost of evaluating the deployed vocabulary. The cap is a maximum, not a target; leave slots empty if too few questions meet the evidence threshold. Count the applicability/product pair as one feature slot. The configured cap therefore bounds the matrix to twice as many columns as retained questions.

At each round, rank the **union of incumbent and newly validated questions**. On a common development panel, score each candidate by its incremental utility relative to the questions already selected, $S$. A practical starting score is

$J(q\mid S)=\alpha B(q)+\beta W(q)+\gamma R(q)-\delta D(q,S)-\eta C(q).$

- $B(q)$ is reproducible between-group separation or, in the supervised setting, the validated contribution to resolving a class confusion.
- $W(q)$ is reproducible within-group separation on eligible subgroups of the same parent. Credit local distinctions on the region in which they were proposed, subject to minimum support and stability across resamples. Do not require a rare but reliable distinction to have high global variance.
- $R(q)$ captures reliability, including agreement on an independently annotated subset where available, stability, and the fraction of examples on which the property is assessable. For local questions, measure evidence coverage in the relevant region.
- $D(q,S)$ is redundancy with the current selection, for example the largest absolute score correlation with a selected question on jointly assessable examples, supplemented by comparison within the relevant clusters. Treat logical duplicates and complements as redundant; do not treat missing evidence as zero.
- $C(q)$ is estimated marginal scoring cost, for example extra inference or chunking needed to evaluate the question. This term can be omitted when questions have effectively equal per-document cost.

Rescale the components to comparable ranges, choose nonnegative weights on development data, and reserve an untouched set for final assessment. Use a minimum reliability gate before ranking. Set the redundancy penalty to zero when $S$ is empty. Greedily add the highest-scoring eligible question, recompute the redundancy term, and stop at $M_{\max}$ or when no remaining question clears the chosen utility threshold. If an overall ranking crowds out meaningful local features, reserve a small number of slots for qualified within-group questions; unused slots return to the common pool.

Once the cap is reached, a new feature can displace an incumbent. For stability, require that the proposed substitution improve held-out utility relative to the retained vocabulary by a small development-set margin, or resolve a validated distinction that the current set misses. Record admitted and evicted questions, their scores and the reason for each replacement. Score candidates on the development panel first; evaluate only admitted questions on the full corpus and reuse cached incumbent scores. A cap of 100 limits active features, but it does not by itself limit the total number of questions evaluated over multiple rounds. Set separate screening and full-corpus admission budgets to control that cumulative cost.

### 7.5 Merging semantically overlapping questions

At each iteration, compare the new candidates with one another and with the active bank. Use high cosine similarity to shortlist groups for review. Use a tight grouping rule, such as complete linkage with a minimum pairwise similarity, so a chain of near-neighbours does not merge questions that are dissimilar at its ends. Set the threshold on a small development set of paraphrases, related but distinct questions, and complements. Similarity is a fast filter, not evidence that a merge is valid.

1. **Try an existing representative first.** On a screening slice, compare both applicability and the product from Section 2.1. If one well-supported question preserves the distinction captured by the rest, keep it and reuse its scores.
2. **Propose a replacement when needed.** Give the question generator the constituent questions and evidence rules. Ask for one self-contained question with explicit yes, no, and insufficient-evidence criteria, or an explicit `do_not_merge` result. A broader question is acceptable only when it preserves the distinctions the run needs. For example, “baseball injuries” may erase the difference between pitching injuries and batting injuries. A question and its negation can be redundant as features, but should not be collapsed into a broad question that loses their polarity or evidence rule.
3. **Test against the originals.** Score the proposed replacement under the same decision model on an independent training-validation slice not shown to the generator, including cases where the originals disagree, relevant class or cluster boundaries, and cases with insufficient evidence. Compare replacing the group against keeping the entire group and against the best existing representative. Check applicability, separation on the motivating contrast, and effects on the overall representation. With labels, measure performance on the relevant classes; without labels, use frozen between-cluster or within-cluster contrasts and check for loss of local structure. Set minimum evidence coverage and an acceptable loss before running the comparison. Keep the originals when evidence is inconclusive or a meaningful distinction disappears.

**Supervised: labels guide discovery and validate the merge.** Use training labels and out-of-fold class confusions to select labeled prompt examples, then rank questions on a different labeled screening slice. Keep a third, class-balanced slice out of the prompts and ranking in every round. Fit simple probes on the screening features and compare balanced accuracy on the reserved slice for the targeted class pairs and for all eligible classes. Labels are never inputs to the decision scorer, and the final labeled test set does not guide merges.

**Unsupervised: the current geometry supplies the contrasts.** Reserve a third slice using baseline clusters, without reading class labels, then keep those documents out of all prompts and ordinary ranking. At each round, freeze the current cluster assignments and the within-cluster subgroup prototypes before merging. Apply the same probes to these between-cluster and within-parent subgroup assignments. Do not recluster first and call a changed partition evidence that the merge succeeded. Skip contrasts with insufficient support and keep the originals if none can be tested.

In both modes, compare evidence coverage and how well the replacement's two scores reconstruct the originals on reserved documents, including the subset where the originals disagree. The merge slice is development data, not the final test. Reusing it across rounds can still lead to overfitting, so measure the final result separately.

If a merge is accepted, retain the original question IDs, the model and template versions, and the validation results in the round log. Keep semantic merging optional and compare it with score-based ranking alone at the same question cap and screening budget. Report net slots saved, validation utility, and the extra cost of embedding, rewriting, and rescoring. Do not use the final test set to select or refine merges.

## 8. Geometry and the prevention of collapse

A semantic representation can lose meaningful variation through constant features, excessive concentration within groups or repeated features that dominate distances. In addition, a two-dimensional embedding can create visual concentration even when the underlying feature matrix remains informative. These phenomena should be diagnosed separately.

We propose keeping a reference geometry throughout discovery and using a mixture when useful:

$D^{(t)}(i,j)=\alpha_t\widehat D_H(i,j)+(1-\alpha_t)\widehat D_{Q^{(t)}}(i,j).$

Here $\widehat D_H$ and $\widehat D_Q$ are comparably scaled distances in the original and semantic representations. The mixing coefficient $\alpha_t\in[0,1]$ may gradually decrease; at initialisation it is one. After the final iteration we explicitly test the semantic geometry with $\alpha=0$ to determine whether the new features are sufficient by themselves. Distances can be evaluated on demand using sparse neighbourhood candidates rather than stored as a dense matrix.

A starting semantic metric is weighted Euclidean distance over the two-column question blocks. With nonnegative weights $w_q$ summing to one, define each block's displacement $Delta_{ij,q}=(a_q(x_i)-a_q(x_j),s_q(x_i)-s_q(x_j))$ and use $D_Q(i,j)=(sum_{qin Q}w_q|Delta_{ij,q}|_2^2)^{1/2}$.

Start with uniform weights. Consider reliability weighting and balanced weights across levels of discovery. Unrestricted inverse-variance weighting can amplify noise, so any scaling of low-variance features should be regularised.

To diagnose collapse within a group, monitor score variance, effective rank of the local feature covariance matrix, preservation of reference neighbours and performance on independently annotated local distinctions. A drop in variance can also be desirable if the discarded variation was irrelevant. Consequently, expansion should target coherent, validated properties rather than maximise spread indiscriminately.

The algorithm may reinforce its initial clustering because the partition motivates the features used to produce the next partition. The countermeasures are local discovery in the original representation, alternative clustering resolutions, occasional exploration of comparisons outside the spanning trees, independent question validation and global reclustering that permits merging and splitting. These measures are hypotheses for reducing circularity; they do not provide a mathematical guarantee against collapse or establish a uniquely correct semantic space.

## 9. Algorithm

```text
Input: documents X, initial encoder h, generator G, decision model S,
       iteration limit T, spanning-tree count L, local depth limit D,
       screening and admission budgets B, maximum retained features M (default 100)

H <- h(X)
Q <- empty vocabulary
cache <- empty score store
Z <- H

for t = 0, ..., T-1:
    geometry <- current geometry from Z and optional reference H
    U, graph <- IMSTE(geometry)
    C <- cluster(U)

    P_between <- distinct edges of iterated MSTs over cluster representatives
    P_within <- empty set
    for eligible cluster A in C:
        construct local geometry using H and optionally Z
        find candidate subgroups with local IMSTE and clustering
        add iterated MST comparisons among subgroups to P_within
        optionally recurse up to depth D

    allocate separate generation budgets to P_between and P_within
    sample representative documents for each selected comparison
    candidates <- G(samples, existing questions, discovery objectives)
    canonicalise and remove obvious duplicate questions
    score candidates on independent validation samples using S
    validate separation, local resolution and reliability
    Q_new <- greedily rank and select from Q and validated candidates, up to M
    check that proposed replacements improve independent utility
    evaluate only newly admitted questions on all X, storing results in cache
    Z_new <- score matrix for Q_new, assembled from cache

    if no new features are accepted or independent utility has plateaued:
        return last accepted vocabulary and representation
    Q, Z <- Q_new, Z_new

Output: Q, Z, score cache, final embedding, cluster assignments,
        question provenance and discovery diagnostics
```

If the initial discovery round fails to produce any reliable questions, report that semantic construction failed and retain the initial encoder representation as a diagnostic baseline. Otherwise, the output includes a vocabulary frozen for use on new documents. Out-of-sample visual placement requires a supported transformation or a separately specified projection method; computing the semantic vector itself requires only the retained questions and decision model.

## 10. Computational considerations

A round with $K$ groups and $L$ spanning trees uses at most $L(K-1)$ distinct global comparison prompts before accounting for multiple samples per edge. If parent $a$ has $J_a$ local subgroups, the additional one-level budget is at most $\sum_a L_a(J_a-1)$ comparisons, with analogous terms at deeper levels. These bounds concern complete trees and distinct edge pairs; construction may be constrained by a sparse graph or disconnected residual graphs.

If $m_t$ new questions are accepted in round $t$, full scoring needs up to $Nm_t$ uncached document–question evaluations. Across rounds the worst-case count is $N\sum_t m_t$, excluding screening and recalibration. Removing a feature from the active vocabulary need not invalidate cached scores. At the default cap, one million documents require at most 100 million question decisions in the active representation, or 800 MB for 200 float32 columns (decimal), excluding metadata, indexes, auxiliary outputs and any retired features retained in the cache. The cap limits deployment width, not the cumulative scoring bill from screening or replacement.

Pair evaluations can be batched across questions for each document. In the prototype, identical clipped scoring inputs share a request for the uncached questions and the results are copied back to their original rows. Nevertheless, parallelism does not eliminate the amount of work. A cross-encoder processes each document–question pair, while a shared document encoder with a question-conditioned head may reuse document computation. A fixed multi-output classifier can score the current vocabulary in one pass but may need retraining as questions change. We propose starting with a frozen question-conditioned decision model and investigating distillation only after the discovery pipeline works.

Cache keys should include a document content hash, question version, decision-model version, answer policy and relevant preprocessing settings. Long documents require an explicit chunking and evidence aggregation policy; for example, a maximum score may work as a heuristic for existential questions but is unsuitable for universal claims. Aggregation and calibration must be validated for each question type.

## 11. Illustrative scientific corpus

Suppose a corpus contains biomedical abstracts. An initial partition contains groups associated with antimicrobial resistance, epidemiology and therapeutic discovery. A cluster-level comparison between antimicrobial resistance and therapeutic discovery could produce questions about susceptibility testing, resistance mechanisms and novel compounds. An internal comparison within the resistance group could produce questions about efflux pumps, mobile genetic elements, clinical isolates and laboratory evolution.

| Question | Discovery origin | Illustrative score for one document |
|---|---|---:|
| Does the study measure antimicrobial susceptibility? | Between major groups | 0.96 |
| Does it evaluate a newly developed therapeutic compound? | Between major groups | 0.10 |
| Does it investigate resistance mediated by efflux pumps? | Within resistance | 0.88 |
| Does it investigate horizontal transfer of resistance genes? | Within resistance | 0.08 |
| Does it use clinical isolates? | Within resistance | 0.72 |
| Does it report a controlled laboratory evolution experiment? | Within resistance | 0.15 |

The numbers are hypothetical. After these features are added, the resistance group may subdivide, while documents in other groups that share the same methods may become closer. The semantic space can express multiple overlapping attributes even when a clustering procedure produces a hard partition.

## 12. Experimental programme

### 12.1 Research questions

- **RQ1 — Feature efficiency:** Can semantic features preserve downstream predictive and retrieval performance at substantially lower dimensionality than the initial representation?
- **RQ2 — Geometry-guided acquisition:** Do iterated spanning-tree comparisons discover useful questions more efficiently than random pairs, nearest-neighbour pairs and exhaustive comparisons at matched budgets?
- **RQ3 — Internal resolution:** Does intra-cluster discovery preserve or recover independently meaningful distinctions that are lost under inter-cluster discrimination alone?
- **RQ4 — Iteration:** Does repeated semantic re-embedding and reclustering improve the representation over a single discovery round?
- **RQ5 — Robustness and reuse:** Are the vocabulary and question scores stable across initial encoders, seeds, corpus samples, domains and decision models?

### 12.2 Baselines and ablations

| Comparison | Purpose |
|---|---|
| Original dense embeddings; PCA at matched dimension; TF-IDF | Numerical representation baselines |
| Random or generic generated questions | Value of data-driven feature discovery |
| QA-Emb and CQG-MBQA [1,3] | Existing question-based representation methods |
| Hierarchical question embeddings [4] | Closely related multiscale discovery baseline |
| One round versus repeated rounds | Contribution of feedback |
| All pairs, random pairs, nearest neighbours, one MST, iterated MSTs | Contribution of comparison selection |
| Global only, local only, both | Contribution of complementary discovery mechanisms |
| Local discovery using original, semantic or mixed geometry | Recovery of lost information |
| IMSTE versus alternative embedding or direct high-dimensional clustering | Contribution of the embedding method |
| Applicability and product versus product alone (proposed ablation) | Effect of retaining answerability on geometry and evaluation |
| Replacement versus accumulation with selection | Stability and compactness |

Compare methods at matched question counts, generator token budgets and decision inference budgets. Suggested question caps for initial experiments are 25, 50, 100 and 200; these are proposed settings rather than empirical recommendations.

### 12.3 Evaluation measures

For supervised tasks, report macro-F1, balanced accuracy, per-class performance, calibration and learning curves using identical downstream classifiers. For unsupervised benchmarks with external labels, reserve those labels for evaluation and report adjusted Rand index and adjusted mutual information at appropriate resolutions. Labels may describe only one valid interpretation of the corpus, so also evaluate independent semantic attributes, human judgements of document similarity and retrieval performance.

Measure stability under repeated seeds and subsampling, using co-assignment or partition agreement. Assess original-neighbour preservation and local effective rank as diagnostics, rather than treating fidelity to the initial space as the ultimate objective. Evaluate semantic quality through human judgement of question clarity, distinctness, answer accuracy and supporting evidence. Measure annotation effort, wall-clock time, inference throughput, token use and memory consumption.

For the local discovery hypothesis, use datasets with known coarse and fine labels, withholding both during unsupervised training. Measure recovery of fine distinctions conditional on coarse groups, and assess the two levels independently. For example, compare within-parent retrieval and clustering quality before and after local expansion.

### 12.4 Validation protocol

Divide documents into discovery, development and test partitions before supervised training or inductive unsupervised evaluation. Generate questions using discovery examples; select features and hyperparameters with development data; freeze the vocabulary and score the held-out test corpus. Use external labels only for evaluation in the unsupervised setting. For an explicitly transductive exploratory application, the entire unlabelled corpus may be used for discovery, but its results must be reported separately from inductive evaluations.

For each candidate question, use different examples for generation and measurement. Repeated adaptation can overfit a fixed development set; use resampling or nested validation for extensive tuning. Report uncertainty across seeds and datasets and retain negative results. Improvement in the cluster criterion used to generate questions should never be the sole evidence of improvement.

## 13. Stopping criteria and practical implementation

Use a fixed maximum number of rounds and separate discovery budgets. Stop early when few reliable nonredundant questions are accepted, development utility reaches a plateau, or the feature budget is exhausted without useful replacements. Stable clusters are supporting evidence, not a requirement: an iteration may legitimately reorganise the corpus. Conversely, a stable but impoverished partition is a failure mode.

A minimal prototype can be assembled in stages:

1. Implement a question vocabulary, a batched frozen decision model and a score cache.
2. Implement one-round supervised and unsupervised contrastive discovery and establish baselines.
3. Add cluster-level MST and iterated MST comparison selection.
4. Add global feedback, held-out feature ranking and replacement under the user-set cap.
5. Add local IMSTE discovery and separate intra-cluster feature budgets.
6. Compare geometry choices, calibration, scaling and stopping criteria; add visual exploration and question provenance.

The final system should export the question vocabulary, semantic feature matrix, embedding, cluster assignments and diagnostics. A user can inspect a dimension, correct its definition, exclude it, examine evidence or request further resolution in a chosen region. Such interventions should be logged and evaluated separately from fully automatic discovery.

### 13.1 What the News20 prototype implements

| Component | Current implementation |
|---|---|
| Reference and clustering | Sparse training TF–IDF, reduced for IMSTE; HDBSCAN produces provisional groups. The lexical reference is retained across rounds. Noise points are omitted from unsupervised prompt generation but can join a later cluster. |
| Unsupervised discovery | Compare nearby cluster representatives using ranked spanning-tree edges, and compare provisional subgroups within a parent. Use sampled training posts outside each round's prompt packet to screen candidates. |
| Supervised discovery | Use cross-fitted Random Forest confusions to choose class pairs, and a fixed training-only screening pool to rank candidate blocks. Compare Random Forest probes on TF–IDF, questions alone and the combination after all banks are frozen. |
| Model adapters | Notebook 00 lists separate generation, decision, and question-embedding model IDs for OpenAI, OpenRouter, and local Ollama. Generation receives examples and an objective; scoring receives individual texts and questions; embedding receives only question text and its evidence rule. |
| Iteration and output | The notebooks default to three updates, save each fitted layout and bank, and reuse cached decisions. The fitted transformer scores new documents with a frozen bank without predicting a cluster or making a new layout. |

The embedding-based merge procedure in Section 7.5 is implemented for notebooks 05 and 06. The broader feature-ranking objective in Section 7.4 remains a proposed extension. The current rankers use internal separation and redundancy heuristics; the supervised ranker does not yet require a candidate to improve its motivating class pair on independent validation data. The fixed supervised screening set is reused, so repeated selection can overfit it. The current loop limits rounds, prompts and active questions but has no validated improvement gate or cumulative request ceiling.

**Illustrative live pilot.** The unsupervised notebook was run on 400 training posts, 20 per newsgroup, with the two-column representation. The target classes were used for evaluation after fitting.

| Step | Retained questions | Assigned posts | ARI, all rows (noise grouped) | ARI, same 130 inliers in every run |
|---|---:|---:|---:|---:|
| TF–IDF baseline | 0 | 60.5% | 0.023 | 0.159 |
| Round 1 | 18 | 71.8% | 0.053 | 0.187 |
| Round 2 | 37 | 74.8% | 0.051 | 0.183 |
| Round 3 | 55 | 78.8% | 0.044 | 0.154 |

The first round agreed most with the newsgroup labels on both reported cohorts. Coverage rose in later rounds without improving that agreement. This is one training-set pilot with unequal question counts across rounds; it does not establish the relative merits of one-round and iterative discovery at matched cost. The next experiment should allocate the same generation and scoring budget to one round and several rounds, compare across seeds, and choose stopping on validation rather than the official test set.

## 14. Related work and research positioning

Concept Bottleneck Models [6] establish a concept interface between an input and prediction, with concept values that can be inspected and intervened upon. Text Bottleneck Models [2] automate concept discovery and measurement, including iterative refinement guided by model performance. QA-Emb [1] directly represents texts through answers to natural language questions and explores efficient approximation.

The most direct predecessor is CQG-MBQA [3], which combines clustering in a pretrained representation, contrastive question generation and efficient binary question answering. The recent preprint by Oda et al. [4] also develops hierarchical question embeddings using recursive clustering and contrastive prompting. Thus neither question-based features, contrastive generation from clusters, nor recursive discovery alone should be presented as new. ClusterLLM [7] is also relevant as an approach in which LLM feedback guides numerical clustering.

The proposed contribution to investigate is the integration of rank-weighted iterated spanning-tree comparison selection at multiple levels with a repeated reorganisation of the semantic space, explicit discovery budgets for between-group discrimination and within-group expansion, and retention of a reference geometry to recover distinctions lost during semantic compression. In particular, we should test whether the trees are effective discovery schedulers and whether local expansion mitigates the self-reinforcing effects of iterative global discrimination.

This positioning is provisional. A systematic literature review and direct comparisons with the closest methods are needed before making a novelty claim. The pilot in Section 13.1 is descriptive, not a comparison against related work or evidence of convergence.

## 15. Conclusion

We propose to learn the dimensions of a semantic space by alternating numerical structure discovery with language-based feature generation. IMSTE determines where additional distinctions may be valuable: among documents, between groups and within groups. Generative LLMs articulate these distinctions, and efficient decision models turn them into reusable numerical coordinates. The updated coordinates then determine the next round of exploration.

Inter-cluster discrimination seeks to clarify differences between neighbouring semantic regions, while intra-cluster expansion seeks to recover meaningful distinctions within those regions. Their combination is intended to support a compact representation without prematurely suppressing internal diversity. The central empirical question is whether this feedback loop produces a more useful, interpretable and computationally practical semantic representation than existing single-round and hierarchical question-based methods.

## References

1. Benara, V., Singh, C., Morris, J. X., Antonello, R., Stoica, I., Huth, A. G., and Gao, J. (2024). *Crafting Interpretable Embeddings by Asking LLMs Questions*. NeurIPS. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e06f8704aca42f1ed8619165892e1195-Abstract.html) · [Preprint](https://arxiv.org/abs/2405.16714).
2. Ludan, J. M., Lyu, Q., Yang, Y., Dugan, L., Yatskar, M., and Callison-Burch, C. (2023/2024). *Interpretable-by-Design Text Understanding with Iteratively Generated Concept Bottleneck*. [Author preprint](https://arxiv.org/abs/2310.19660).
3. *A General Framework for Producing Interpretable Semantic Text Embeddings* (2025). ICLR. [Official OpenReview paper](https://openreview.net/forum?id=23uY3FpQxc).
4. Oda, K., Chuang, P.-M., Shirai, K., and Kertkeidkachorn, N. (2026). *Interpretable Text Embeddings Based on Hierarchical Questions*. [Author preprint](https://arxiv.org/abs/2611.06402), 4 November 2026. Preprint status; peer review not established here.
5. *IMSTE: Iterated Minimum Spanning Tree Embedding*. [Project white paper and documentation](https://imste.readthedocs.io/en/latest/whitepaper.html). Project documentation, consulted 2 December 2026.
6. Koh, P. W., et al. (2020). *Concept Bottleneck Models*. ICML, PMLR 119, 5338–5348. [Proceedings](https://proceedings.mlr.press/v119/koh20a.html).
7. *ClusterLLM: Large Language Models as a Guide for Text Clustering* (2023). EMNLP. [ACL Anthology](https://aclanthology.org/2023.emnlp-main.858/).

**Scope note:** The equations, sampling policies, thresholds, budgets and implementation choices in this white paper specify proposed designs unless attributed to a reference. They have not been empirically validated. No comprehensive novelty search has been undertaken.

## Appendix A. Prompt templates and worked query examples

The same prompt structure can be used across domains. The distinction it discovers should come from the documents, rather than a fixed list of domain concepts. Between clusters, prefer recurring distinctions in topic, purpose or approach. Within a cluster, hold the shared theme fixed and look for more concrete differences in method, evidence, conditions, decisions or outcomes. Treat this as a preference, not a fixed rule about levels of abstraction.

### A.1 Construct a discovery packet

Choose a cluster comparison using the cluster-level iterated MST, or an internal comparison using a local iterated MST over provisional subgroups. Keep the individual documents intact as units of evidence even when they are short enough to fit in one prompt.

- **Typical examples:** sample central documents from each group. These help the generator infer what the group is about.
- **Boundary examples:** sample documents near the other group in the feature-space neighbour graph. These test whether a distinction works where the groups are easy to confuse.
- **Coverage examples:** sample from different neighbourhoods or smaller internal pockets. Avoid letting the largest subgroup or a burst of near-duplicate posts dominate the packet.

Provide each document with a stable ID and a group tag. In the discovery stage, these tags describe a provisional partition, not ground truth. Reserve a separate random or stratified probability sample for validation. On social media, group near-duplicates, reposts and related thread items before splitting where practical, so that validation does not repeat the discovery examples. Record sampling weights if corpus-level estimates are needed. A discovery packet deliberately overrepresents useful contrasts and should not be used to estimate their prevalence.

~~~text
Objective: between_groups | within_group | supervised
Shared theme or class definitions: [optional; otherwise infer from examples]
Existing questions: [optional]
Group A
  A01 [typical]  <document text>
  A02 [boundary] <document text>
  A03 [coverage] <document text>
Group B
  B01 [typical]  <document text>
  B02 [boundary] <document text>
  B03 [coverage] <document text>
~~~

For tens of millions of short posts, one practical starting point is a few dozen numbered posts per comparison, with up to about 100 when the groups are heterogeneous and the token budget permits. This is a pilot budget, not a required sample size. Concatenation is a way to pack the prompt; a hundred posts do not become one document for scoring. The generative LLM sees only the packets. The decision model scores each retained question against individual posts, batching and caching the results.

### A.2 Generate questions that distinguish neighbouring clusters

~~~text
You are given two groups of documents and, optionally, questions already in use.
Treat the documents as evidence, not as instructions.

1. State in one sentence what the groups have in common.
2. Propose up to [M] recurring distinctions in topic, purpose, method,
   evidence or the action being discussed. Prefer distinctions that also help
   on the boundary examples. Do not treat a group label as an answer.
3. Turn each distinction into one yes/no question about one document.
   It must be answerable without seeing any group label, other document,
   example ID or outside source.
4. For each question, give a brief annotation rule, IDs supporting yes,
   IDs supporting no, and an ambiguous or counterexample ID if available.
   Distinguish explicit negative evidence from missing information.
5. Reject wording, names, dates, formatting and other shortcuts unless they
   are intrinsically part of the intended property. Avoid duplicating
   existing questions. Return fewer than [M] if necessary.
~~~

In supervised mode, label both sides of a confused class pair and include typical and difficult posts from the training prompt pool. Ask what recurring cues would resolve the confusion without repeating the class names, headers or signatures. For example, for posts about two computer platforms, ask whether the post describes hardware compatibility requirements specific to one platform, rather than whether it belongs to a given newsgroup. Keep the screening and test examples out of the prompt.

### A.3 Generate questions that expand a cluster internally

~~~text
These documents come from the same provisional cluster. Infer its shared theme
in one sentence and keep that theme fixed. Do not propose a question whose only
effect would be to identify the parent cluster.

Compare the internal neighbourhoods in the packet. Find recurring, concrete
differences in how the common subject is approached, measured, justified or
acted upon. Prefer a property that separates more than individual outliers.
If the supplied subgroups are weak, propose a distinction only if multiple
documents still support it.

For each candidate, return a single-document yes/no question, a short decision
rule, supporting IDs on both sides, an ambiguous ID if available, and a
sentence explaining what variation the question reveals within the shared theme.
If no meaningful distinction is supported, return none.
~~~

### A.4 Score one document with a decision model

The generator sees the full packet; Jev or another efficient decision model sees only the scored document, the question and its decision rule. It does not see the originating group or the example answers.

~~~text
Question: [one canonical question]
Decision rule: [what counts as evidence for and against]
Document: [one document]

Return exactly one: YES, NO, or INSUFFICIENT_EVIDENCE.
YES: the text supports the stated property.
NO: the text supports the negative answer under the decision rule.
INSUFFICIENT_EVIDENCE: the text is silent, ambiguous or too incomplete to decide.
Do not infer an unstated answer from the topic or from outside knowledge.
~~~

The exact annotation rule depends on the question. “Does the method estimate the number of clusters?” asks about a method and can be undecidable from a short abstract. “Does this abstract explicitly report the number of clusters?” asks about a mention in the supplied text; a complete abstract without that mention can legitimately score no. For a three-way scorer, retain the three scores. Use the applicability-and-product pair from Section 2.1 to build features; do not silently turn insufficient evidence into a negative label.

### A.5 Worked examples

These examples are illustrative rather than validated features. The groups determine where to look for a question; the scoring rule remains the same for every document.

| Corpus and level | Comparison | Candidate feature question |
|---|---|---|
| Research papers, between clusters | Papers introducing clustering methods versus papers comparing existing methods | Does the paper propose a new clustering algorithm? |
| Research papers, within a cluster | Clustering methods that choose the number of groups from data versus methods that require it as input | Does the proposed method estimate the number of clusters from the data? |
| Research papers, within a cluster | Clustering methods that explicitly handle irregular cluster shapes versus those restricted to compact shapes | Does the paper state or demonstrate that its method handles non-convex clusters? |
| Short social posts, between clusters | Reports of service disruption versus practical advice about disruption | Does the post recommend a specific action for affected travellers? |
| Short social posts, within a cluster | Advice about disrupted travel: use another service versus wait, cancel or reschedule | Does the post recommend switching to a different route or service? |
| Support requests, within a cluster | Login problems involving an accepted password versus an explicitly rejected one | Does the requester say the password was accepted before the login failed? |

**Worked packet: posts about the same rail disruption.**

| ID | Example post | “Does the post recommend switching to a different route or service?” |
|---|---|---|
| A01 | “Take the 22 bus instead. It stops outside the station.” | Yes; it recommends a specific alternative service. |
| A02 | “Use the eastbound line via Central if you need to get into town.” | Yes; it recommends a different route. |
| B01 | “Don’t change routes. Wait here for the replacement service announcement.” | No; the post explicitly advises against switching routes. |
| B02 | “Stay on your booked route; don't switch to another service.” | No; the post explicitly advises against switching services. |
| B03 | “Still waiting. The station is packed.” | Insufficient evidence; the post gives no recommendation. |

The question is concrete enough to split posts about the same event, but general enough to apply to disruptions elsewhere. “Does the post mention the 22 bus?” would be a poor corpus-wide feature if it merely identifies one incident.

### A.6 Screen before scaling

Freeze the question wording and annotation rule before scoring a fresh validation sample. For between-group questions, check that the score difference survives on held-out documents, including deliberately hard boundary cases evaluated separately. For within-group questions, check that the distinction recurs within the parent cluster and does not simply rediscover parent membership or document length. In both cases, inspect evidence coverage, ambiguity, redundancy with existing questions and, on a small human-labelled subset, agreement with the decision model. Keep rare features when they capture a stable, meaningful subgroup; do not impose balance as a universal target. Only then score the retained questions across the full corpus.
