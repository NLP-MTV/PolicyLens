"""Inter-annotator agreement on the double-annotated subset.
Both files are questions.jsonl-style; only shared question_ids are compared."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens.schemas import load_questions
from policylens.stats import cohen_kappa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("annotator_a")
    ap.add_argument("annotator_b")
    a = ap.parse_args()
    A = {q.question_id: q for q in load_questions(a.annotator_a)}
    B = {q.question_id: q for q in load_questions(a.annotator_b)}
    shared = sorted(set(A) & set(B))
    print(f"{len(shared)} shared questions")

    ans_a = [int(A[i].answerable) for i in shared]
    ans_b = [int(B[i].answerable) for i in shared]
    print(f"answerability: agreement {sum(x == y for x, y in zip(ans_a, ans_b)) / len(shared):.2%}, "
          f"kappa {cohen_kappa(ans_a, ans_b):.3f}")

    # Grade per (question, provision) over the union of provisions either annotator marked (0 = unmarked)
    ga, gb = [], []
    for qid in shared:
        ra = {r.provision_id: r.grade for r in A[qid].relevant}
        rb = {r.provision_id: r.grade for r in B[qid].relevant}
        for pid in set(ra) | set(rb):
            ga.append(ra.get(pid, 0)); gb.append(rb.get(pid, 0))
    print(f"relevance grades ({len(ga)} items): agreement "
          f"{sum(x == y for x, y in zip(ga, gb)) / len(ga):.2%}, "
          f"weighted kappa {cohen_kappa(ga, gb, weights='quadratic'):.3f}")
    print("binary relevance (grade 2 vs not): kappa "
          f"{cohen_kappa([int(x == 2) for x in ga], [int(x == 2) for x in gb]):.3f}")
    print("Note: only provisions marked by at least one annotator are compared, which lowers kappa "
          "compared with scoring every provision in the corpus; state this when reporting.")


if __name__ == "__main__":
    main()