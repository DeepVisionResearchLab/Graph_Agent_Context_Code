"""Loaders returning dicts {id, question, docs:{doc_id:text}, answers:[str], support:[str]|None}.
Field names follow the HuggingFace versions of the datasets as of writing; CHECK them against the
version you download (they have changed between releases)."""
from typing import List


def load_examples(name: str, split: str = "validation", n: int = 200) -> List[dict]:
    from datasets import load_dataset
    out = []
    if name == "hotpotqa":
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
        for ex in ds.select(range(min(n, len(ds)))):
            docs = {t: " ".join(s) for t, s in zip(ex["context"]["title"], ex["context"]["sentences"])}
            sup = []
            for t, i in zip(ex["supporting_facts"]["title"], ex["supporting_facts"]["sent_id"]):
                j = ex["context"]["title"].index(t)
                if i < len(ex["context"]["sentences"][j]):
                    sup.append(ex["context"]["sentences"][j][i])
            out.append(dict(id=ex["id"], question=ex["question"], docs=docs, answers=[ex["answer"]], support=sup))
    elif name == "narrativeqa":
        ds = load_dataset("deepmind/narrativeqa", split=split)
        for ex in ds.select(range(min(n, len(ds)))):
            out.append(dict(id=ex["document"]["id"] + str(len(out)), question=ex["question"]["text"],
                            docs={ex["document"]["id"]: ex["document"]["text"]},
                            answers=[a["text"] for a in ex["answers"]], support=None))
    elif name == "qasper":
        ds = load_dataset("allenai/qasper", split=split)
        for ex in ds:
            docs = {ex["id"]: " ".join(" ".join(p) for p in ex["full_text"]["paragraphs"])}
            for q, ans in zip(ex["qas"]["question"], ex["qas"]["answers"]):
                golds = []
                for a in ans["answer"]:
                    if a["free_form_answer"]: golds.append(a["free_form_answer"])
                    elif a["extractive_spans"]: golds.append(" ".join(a["extractive_spans"]))
                    elif a["yes_no"] is not None: golds.append("yes" if a["yes_no"] else "no")
                if golds:
                    out.append(dict(id=f"{ex['id']}-{len(out)}", question=q, docs=docs, answers=golds, support=None))
            if len(out) >= n: break
    elif name == "quality":
        ds = load_dataset("emozilla/quality", split=split)
        for ex in ds.select(range(min(n, len(ds)))):
            opts = ex["options"]; gold = opts[ex["answer"]]
            q = ex["question"] + " Options: " + " | ".join(opts)
            out.append(dict(id=str(len(out)), question=q, docs={"article": ex["article"]}, answers=[gold], support=None))
    else:
        raise ValueError(name)
    return out[:n]
