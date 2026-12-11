"""Compare shortlists against the same exhaustive Semantic Studio round."""
import argparse
import json
from pathlib import Path

import numpy as np

from server import Studio, load_retrieval
from shortlist import audit_rankings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Studio workspace root")
    parser.add_argument("--workspace", required=True, help="Workspace ID")
    parser.add_argument("--round", required=True, type=int, help="Completed exhaustive round number")
    parser.add_argument("--top-k", required=True, type=int, nargs="+")
    parser.add_argument("--semantic-weight", default=.5, type=float)
    parser.add_argument("--allow-hosted", action="store_true",
                        help="Allow the given questions to be sent to the saved embedding provider")
    args = parser.parse_args()
    if min(args.top_k)<1 or not 0<=args.semantic_weight<=1:
        parser.error("Use a positive K and a semantic weight between zero and one.")
    studio = Studio(args.root)
    state = studio.state(args.workspace)
    frame = studio.frame(args.workspace,args.round)
    signature = state.get("reference") or {}
    path = studio.path(args.workspace)
    if not frame["bank"]:
        parser.error("Select an exhaustive round with scored questions.")
    if signature.get("kind")!="hybrid" or not (path/"retrieval.npz").is_file():
        parser.error("The workspace needs a hybrid baseline fitted by a shortlist-capable version.")
    if args.semantic_weight and signature["provider"]!="ollama" and not args.allow_hosted:
        parser.error("Use --allow-hosted to send benchmark questions to the saved embedding provider.")
    index = load_retrieval(path)
    queries = [q["text"] for q in frame["bank"]]
    with np.load(path/frame["file"]) as arrays:
        if "checked" in arrays:
            parser.error("Select an exhaustive round, not one scored using a shortlist.")
        support = arrays["features"][:,1::2]
    if support.shape!=(len(index.lexical),len(queries)):
        parser.error("The frame does not match the saved shortlist index.")
    positive = support>=.5
    embed = None
    if args.semantic_weight:
        embed_fn = studio._embedding_function(state,signature,{"allow_hosted":args.allow_hosted})
        vectors = embed_fn(queries)
        embed = lambda _:vectors
    report = {"round":args.round,"documents":len(index.lexical),"questions":queries,
              "missing_decisions":int((~np.isfinite(support)).sum()),"positive_threshold":.5,
              "semantic_weight":args.semantic_weight,"budgets":{}}
    # Compute rankings once at the largest budget and truncate for smaller budgets.
    lexical = list(index.rankings(queries,max(args.top_k)))
    hybrid = list(index.rankings(queries,max(args.top_k),embed=embed,semantic_weight=args.semantic_weight))
    for k in args.top_k:
        report["budgets"][k] = {name:audit_rankings(positive,(r[:k] for r in ranks))
                                for name,ranks in (("lexical",lexical),("hybrid",hybrid))}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__=="__main__":
    main()
