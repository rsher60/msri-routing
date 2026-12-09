"""Spot-check sample of the reference conversion, and its acceptance rule."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from extraction_loss.analysis import _family
from extraction_loss.extract import load_cached

SAMPLE_PATH = Path(__file__).with_name("spotcheck_sample.json")


def _heavy(d: dict, prefixes: list[str]) -> bool:
    return d["file"].lower().startswith(tuple(prefixes))


def draw_sample(eval_set: list[dict], cfg: dict) -> list[dict]:
    sc = cfg["spotcheck"]
    rng = random.Random(sc["seed"])
    pages = {d["norm"]: load_cached("cheap", d["norm"])["pages"] for d in eval_set}
    eligible = sorted((d for d in eval_set if len(pages[d["norm"]]) >= sc["pages_per_doc"]),
                      key=lambda d: d["norm"])
    forced = {d["norm"] for d in eligible if d["scanned_page_fraction"] >= sc["force_scanned_fraction_ge"]}

    picks, pools = {}, {}
    for tier in range(1, 6):
        cands = [d for d in eligible if d["gold_tier"] == tier]
        rng.shuffle(cands)
        f = [d for d in cands if d["norm"] in forced]
        rest = [d for d in cands if d["norm"] not in forced]
        picks[tier] = f + rest[: sc["n_docs_per_tier"] - len(f)]
        pools[tier] = rest[sc["n_docs_per_tier"] - len(f):]

    def n_heavy():
        return sum(_heavy(d, sc["table_heavy_prefixes"]) for t in picks for d in picks[t])

    for tier in range(5, 0, -1):
        while n_heavy() < sc["min_table_heavy"]:
            out = next((d for d in picks[tier] if d["norm"] not in forced
                        and not _heavy(d, sc["table_heavy_prefixes"])), None)
            inn = next((d for d in pools[tier] if _heavy(d, sc["table_heavy_prefixes"])), None)
            if out is None or inn is None:
                break
            picks[tier][picks[tier].index(out)] = inn
            pools[tier].remove(inn)

    sample = []
    for tier in range(1, 6):
        for d in sorted(picks[tier], key=lambda d: d["norm"]):
            n_pages = len(pages[d["norm"]])
            if d["norm"] in forced:
                low = [i + 1 for i, t in enumerate(pages[d["norm"]]) if len(t.split()) < 5]
                high = [i + 1 for i, t in enumerate(pages[d["norm"]]) if len(t.split()) >= 5]
                chosen = [rng.choice(low), rng.choice(high)]
            else:
                chosen = rng.sample(range(1, n_pages + 1), sc["pages_per_doc"])
            for p in sorted(chosen):
                sample.append({"page_id": f"{d['norm']}#p{p}", "norm": d["norm"], "file": d["file"],
                               "path": str(d["path"]), "page_no": p})
    return sample


def acceptance(csv_path: Path, cfg: dict, eval_set: list[dict] | None = None) -> dict:
    sc = cfg["spotcheck"]
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    tiers = {d["norm"]: d["gold_tier"] for d in eval_set or []}
    by_family, by_tier = defaultdict(lambda: {"n": 0, "ok": 0}), defaultdict(lambda: {"n": 0, "ok": 0})
    n_ok = 0
    for r in rows:
        ok = r["rating"].strip().lower() in sc["accept_ratings"]
        n_ok += ok
        for key, bucket in ((_family(r["file"]), by_family),
                            (tiers.get(r["page_id"].split("#")[0]), by_tier)):
            if key is not None:
                bucket[key]["n"] += 1
                bucket[key]["ok"] += ok
    return {"n_pages": len(rows), "n_ok": n_ok, "accepted": n_ok >= sc["accept_min_pages"],
            "by_tier": dict(by_tier), "by_family": dict(by_family)}


if __name__ == "__main__":
    from extraction_loss.config import load_config
    from extraction_loss.goldset import load_eval_set

    s = draw_sample(load_eval_set(Path(__file__).resolve().parents[1]), load_config())
    SAMPLE_PATH.write_text(json.dumps(s, indent=2))
    print(f"wrote {len(s)} pages to {SAMPLE_PATH}")
