"""Stage 3: assign dev/val/test splits by group_id (paraphrases/pairs never cross splits)
and validate the annotation file."""
import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policylens import config
from policylens.schemas import load_provisions, load_questions, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(config.ANNOT / "questions.jsonl"))
    ap.add_argument("--provisions", default=str(config.PROCESSED / "provisions.jsonl"))
    ap.add_argument("--seed", type=int, default=config.SEED)
    a = ap.parse_args()

    qs = load_questions(a.questions)
    pids = {p.provision_id for p in load_provisions(a.provisions)} if Path(a.provisions).exists() else None

    # ---- validation
    problems = []
    for q in qs:
        if not q.group_id:
            q.group_id = q.question_id           # unpaired question = its own group
        if q.answerable and not q.relevant:
            problems.append(f"{q.question_id}: answerable but no relevant provisions")
        if not q.answerable and q.relevant:
            problems.append(f"{q.question_id}: unanswerable but has relevant provisions")
        for r in q.relevant:
            if r.grade not in (1, 2):
                problems.append(f"{q.question_id}: grade must be 1 or 2 ({r.provision_id})")
            if pids is not None and r.provision_id not in pids:
                problems.append(f"{q.question_id}: unknown provision_id {r.provision_id}")
            if r.grade == 2 and not r.span:
                problems.append(f"{q.question_id}: grade-2 item without supporting span ({r.provision_id})")
    for p in problems:
        print("[annotation]", p)

    # ---- grouped split (stratified by the group's first category)
    groups = defaultdict(list)
    for q in qs:
        groups[q.group_id].append(q)
    by_cat = defaultdict(list)
    for gid, members in groups.items():
        by_cat[members[0].category].append(gid)

    rng = random.Random(a.seed)
    assignment = {}
    r = config.SPLIT_RATIOS
    for cat, gids in by_cat.items():
        gids.sort()
        rng.shuffle(gids)
        n = len(gids)
        n_test, n_val = round(n * r["test"]), round(n * r["val"])
        for i, gid in enumerate(gids):
            assignment[gid] = "test" if i < n_test else "val" if i < n_test + n_val else "dev"
    for q in qs:
        q.split = assignment[q.group_id]

    write_jsonl(a.questions, qs)
    print("questions per split:", dict(Counter(q.split for q in qs)))
    print("by category:", {s: dict(Counter(q.category for q in qs if q.split == s)) for s in ("dev", "val", "test")})
    print(f"{len(problems)} annotation problem(s) found")


if __name__ == "__main__":
    main()