import numpy as np
import pytest

from semantic_feature_discovery import ClusterSummarizer
from semantic_feature_discovery.features import feature_matrix
from semantic_feature_discovery.models import Question


def test_cluster_profile_preserves_uncertainty_and_uses_semantic_centroid():
    labels = np.array([2, 2, 2, 2, -1])
    questions = [Question(f"{x}?", "Read the text.") for x in ("Yes theme", "No theme", "Can't tell")]
    scores = np.array([
        [[.98, .01, .01], [.10, .75, .15], [.12, .10, .78]],
        [[.88, .07, .05], [.05, .84, .11], [.04, .09, .87]],
        [[.79, .12, .09], [.02, .89, .09], [.01, .11, .88]],
        [[np.nan]*3, [np.nan]*3, [np.nan]*3],
        [[1., 0., 0.], [1., 0., 0.], [1., 0., 0.]],
    ])
    docs = [dict(id=str(i),title="Do not send this source label",text=f"Example text {i}") for i in range(5)]
    rows = [13, 41, 57, 89, 95]
    builder = ClusterSummarizer(representatives=1)
    profile, = builder.summarize(labels,feature_matrix(scores),questions,docs,rows=rows)
    assert profile["cluster"]==2 and profile["size"]==4
    assert [q["direction"] for q in profile["questions"]]==["yes","no","insufficient"]
    assert all(q["missing"]==1 for q in profile["questions"])
    yes = profile["questions"][0]
    assert yes["yes"]==pytest.approx((.98+.88+.79)/3)
    assert yes["assessability"]==pytest.approx((.99+.95+.91)/4)
    assert [x["row"] for x in profile["representatives"]]==[41]
    evidence=builder.title_evidence(profile,dict(zip(rows,docs)))
    assert evidence["examples"]==["Example text 1"]
    assert evidence["generally_yes"][0]["question"]=="Yes theme?"
    assert evidence["generally_no"][0]["question"]=="No theme?"
    assert "source label" not in str(evidence)


def test_duplicate_documents_and_all_missing_answers():
    docs=[{"text":"Same text"},{"text":"Same  text"},{"text":"Distinct text"}]
    profile,=ClusterSummarizer().summarize([0,0,0],np.full((3,2),np.nan),
                                         [{"text":"A question?"}],docs)
    assert [q["row"] for q in profile["representatives"]]==[0,2]
    assert profile["questions"][0]["yes"] is None
    assert profile["questions"][0]["missing"]==3
    assert profile["questions"][0]["direction"]=="insufficient"


def test_round_titling_uses_contrast_retries_and_abstains_on_duplicate():
    docs=[{"id":str(i),"text":f"Example text {i}"} for i in range(6)]
    questions=[Question("Are animals the main characters?","Look for animal protagonists."),
               Question("Is a trial depicted?","Find a trial.")]
    features=np.array([[1,.9,.1,.08],[1,.9,.1,.08],[1,.1,.1,.02],[1,.1,.1,.02],[1,.2,.1,.04],[1,.2,.1,.04]])
    builder=ClusterSummarizer(representatives=1)
    profiles=builder.summarize([0,0,1,1,2,2],features,questions,docs)
    suggestions=iter(["Animals as Heroes","Animals as Heroes!","Human Choices",
                      "HUMAN CHOICES.","Animals as Heroes"])
    seen=[]
    updates=[]
    def generate(evidence):
        seen.append(evidence)
        return next(suggestions)
    builder.title_profiles(profiles,dict(enumerate(docs)),generate,lambda done,total:updates.append((done,total)))
    assert [p["title"] for p in profiles]==["Animals as Heroes","Human Choices",""]
    assert [p["title_status"] for p in profiles]==["named","named","not_distinct"]
    assert seen[0]["differences_vs_other_clusters"]==[{
        "question":"Are animals the main characters?",
        "cluster_yes_when_assessable":.9,
        "comparison_yes_when_assessable":.15,
    }]
    assert seen[1]["titles_already_used"]==["Animals as Heroes"]
    assert seen[2]["rejected_title"]=="Animals as Heroes"
    assert seen[2]["conflicting_cluster_examples"]==["Example text 0"]
    assert seen[2]["differences_vs_conflicting_cluster"][0]["comparison_yes_when_assessable"]==.9
    assert updates==[(0,3),(1,3),(2,3),(3,3)]


def test_title_round_allows_explicit_abstention_for_single_cluster():
    builder=ClusterSummarizer()
    docs=[{"text":"A short story"}]
    profiles=builder.summarize([0],[[1,.9]],[Question("Is it a story?","Look for a narrative.")],docs)
    def abstain(evidence):
        assert evidence["differences_vs_other_clusters"]==[]
        return ""
    builder.title_profiles(profiles,{0:docs[0]},abstain,lambda *_:None)
    assert profiles[0]["title"]==""
    assert profiles[0]["title_status"]=="not_distinct"


def test_questionless_profile_uses_analysis_geometry():
    docs=[{"text":str(i),"title":str(i)} for i in range(3)]
    profile,=ClusterSummarizer(representatives=1).summarize(
        [0,0,0],np.empty((3,0)),[],docs,rows=[3,5,9],
        geometry=[[0,0],[10,0],[6,0]])
    assert profile["size"]==3 and profile["questions"]==[]
    assert profile["representatives"][0]["row"]==9
