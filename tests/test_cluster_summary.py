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
