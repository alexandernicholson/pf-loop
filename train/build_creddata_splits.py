#!/usr/bin/env python3
"""Build strictly repo-disjoint Samsung/CredData (Apache-2.0) splits for pf-Loop:
  - train/data/gold_eval/gold_creddata.jsonl : 35 frozen eval repos (NEVER seen in train/calib!)
  - train/data/creddata_calib.jsonl          : 20 held-out calibration repos
  - train/data/creddata_train.jsonl          : up to 220 strictly disjoint training repos

Uses CredData's official snapshot, meta/*.csv, and obfuscate_creds.py (zero live secrets).
"""
import csv, json, os, re, shutil, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CRED_DIR = os.environ.get("PF_CREDDATA_DIR", os.path.join(REPO_ROOT, "train/data/CredData"))
sys.path.insert(0, CRED_DIR)

import download_data as dd
from obfuscate_creds import obfuscate_creds

_CRED_KW_RE = re.compile(r"(?i)(?:secret|token|key|pass|pwd|auth|cred|bearer|oauth|private|signing|hmac|salt|api)")

def main():
    os.chdir(CRED_DIR)
    snap = json.load(open("snapshot.json"))

    # Classify all 337 repos deterministically by CRC32 repo hash
    eval_cands = []
    other_cands = []
    for repo_id, url in snap.items():
        nid = dd.get_new_repo_id(repo_id)
        mp = f"meta/{nid}.csv"
        if not os.path.exists(mp):
            continue
        nt = nf = 0
        with open(mp) as f:
            for r in csv.DictReader(f):
                if r["GroundTruth"] == "T" and r["ValueStart"] and r["ValueEnd"]:
                    nt += 1
                elif r["GroundTruth"] == "F":
                    nf += 1
        item = (nt, nf, repo_id, nid, url)
        if 15 <= nt <= 180 and nf >= 20:
            eval_cands.append(item)
        elif nt >= 1 or nf >= 5:
            other_cands.append(item)

    eval_cands.sort(key=lambda x: x[3])
    other_cands.sort(key=lambda x: x[3])

    # Freeze FIRST 35 eval_cands (superset of the exact 25 repos we benchmarked!)
    eval_repos  = eval_cands[:35]
    calib_repos = eval_cands[35:55]
    # Remaining eval_cands + other_cands (cap huge single outliers >800 T to keep balance)
    train_pool  = eval_cands[55:] + [x for x in other_cands if x[0] <= 800]
    train_repos = train_pool[:220]

    eval_ids  = {x[3] for x in eval_repos}
    calib_ids = {x[3] for x in calib_repos}
    train_ids = {x[3] for x in train_repos}
    assert not (eval_ids & calib_ids) and not (eval_ids & train_ids) and not (calib_ids & train_ids)

    print(f"Split plan: eval={len(eval_repos)} repos (T={sum(x[0] for x in eval_repos)}), "
          f"calib={len(calib_repos)} repos (T={sum(x[0] for x in calib_repos)}), "
          f"train={len(train_repos)} repos (T={sum(x[0] for x in train_repos)})", flush=True)

    all_chosen = eval_repos + calib_repos + train_repos
    os.makedirs("tmp", exist_ok=True)
    t0 = time.time()
    ok_snap = {}

    def fetch_one(item):
        _, _, repo_id, nid, url = item
        try:
            dd.download_and_check((repo_id, url))
            return (repo_id, url)
        except Exception as e:
            return None

    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, res in enumerate(ex.map(fetch_one, all_chosen), 1):
            if res:
                ok_snap[res[0]] = res[1]
            if i % 40 == 0 or i == len(all_chosen):
                print(f"  Cloned {len(ok_snap)}/{i} (total {len(all_chosen)}) in {time.time()-t0:.1f}s", flush=True)

    if os.path.exists("data"):
        shutil.rmtree("data")
    dd.move_files(ok_snap, "data")

    if os.path.exists("meta_all"):
        shutil.rmtree("meta_all")
    os.makedirs("meta_all", exist_ok=True)
    for repo_id in ok_snap:
        nid = dd.get_new_repo_id(repo_id)
        src = f"meta/{nid}.csv"
        if os.path.exists(src):
            shutil.copy(src, f"meta_all/{nid}.csv")
    obfuscate_creds("meta_all", "data", 0)

    def extract_chunks(repo_list, is_train: bool):
        out_rows = []
        tot_T = tot_F = skipped_uuid = 0
        for _, _, repo_id, nid, _ in repo_list:
            if repo_id not in ok_snap:
                continue
            mp = f"meta_all/{nid}.csv"
            if not os.path.exists(mp):
                continue
            by_file = defaultdict(list)
            with open(mp) as f:
                for r in csv.DictReader(f):
                    by_file[r["FilePath"]].append(r)
            for fp, rows in sorted(by_file.items()):
                if not os.path.exists(fp):
                    continue
                try:
                    raw_lines = open(fp, "r", encoding="utf-8", errors="ignore").read().splitlines()
                except Exception:
                    continue
                if not raw_lines:
                    continue
                t_by_line = defaultdict(list)
                x_lines = set()
                active_lines = set()
                for r in rows:
                    ls = int(r["LineStart"]) - 1
                    le = int(r["LineEnd"]) - 1
                    if ls < 0 or ls >= len(raw_lines):
                        continue
                    g = r["GroundTruth"]
                    cat = r.get("Category", "")
                    if g == "X":
                        x_lines.add(ls)
                        continue
                    if g == "T" and ls == le and r["ValueStart"] and r["ValueEnd"]:
                        vs, ve = int(r["ValueStart"]), int(r["ValueEnd"])
                        if 0 <= vs < ve <= len(raw_lines[ls]):
                            # On TRAIN only: filter noisy non-credential bare UUIDs (e.g. x-github-request-id)
                            if is_train and cat == "UUID" and not _CRED_KW_RE.search(raw_lines[ls]):
                                skipped_uuid += 1
                                x_lines.add(ls)
                                continue
                            t_by_line[ls].append((vs, ve, cat))
                            active_lines.add(ls)
                            tot_T += 1
                    elif g == "F":
                        active_lines.add(ls)
                        tot_F += 1
                if not active_lines:
                    continue
                # Group active lines into nearby windows (+-8 lines context, max 45 lines)
                spans_l = []
                for l in sorted(active_lines):
                    a, b = max(0, l - 8), min(len(raw_lines), l + 9)
                    if spans_l and a <= spans_l[-1][1] and (b - spans_l[-1][0]) <= 45:
                        spans_l[-1][1] = max(spans_l[-1][1], b)
                    else:
                        spans_l.append([a, b])
                for a, b in spans_l:
                    # On train, skip chunks containing ambiguous X lines
                    if is_train and any(xl >= a and xl < b for xl in x_lines):
                        continue
                    parts = []
                    char_spans = []
                    off = 0
                    for li in range(a, b):
                        ln = raw_lines[li].replace("\r", " ").replace("\n", " ")
                        if len(ln) > 400:
                            ln = ln[:400]
                        for vs, ve, cat in t_by_line.get(li, []):
                            if ve <= len(ln):
                                char_spans.append([off + vs, off + ve, "secret"])
                        parts.append(ln)
                        off += len(ln) + 1
                    txt = " ".join(parts)
                    if txt.strip():
                        out_rows.append({"id": f"cd_{nid}_{len(out_rows)}", "src": "creddata", "repo": nid,
                                         "text": txt, "spans": char_spans})
        print(f"  Extracted (train={is_train}): {len(out_rows):,} chunks (T={tot_T:,}, F={tot_F:,}, skipped_noisy_uuid={skipped_uuid:,})", flush=True)
        return out_rows

    os.makedirs(os.path.join(REPO_ROOT, "train/data/gold_eval"), exist_ok=True)
    eval_rows  = extract_chunks(eval_repos,  is_train=False)
    calib_rows = extract_chunks(calib_repos, is_train=True)
    train_rows = extract_chunks(train_repos, is_train=True)

    # Save exact frozen eval repo IDs + all 3 splits
    with open(os.path.join(REPO_ROOT, "train/data/gold_eval/creddata_eval_repos.json"), "w") as f:
        json.dump({"eval_repos": sorted(eval_ids), "calib_repos": sorted(calib_ids), "train_repos": sorted(train_ids)}, f, indent=2)
    for rows, rel in [
        (eval_rows,  "train/data/gold_eval/gold_creddata.jsonl"),
        (calib_rows, "train/data/creddata_calib.jsonl"),
        (train_rows, "train/data/creddata_train.jsonl"),
    ]:
        p = os.path.join(REPO_ROOT, rel)
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {p}: {len(rows):,} rows", flush=True)

if __name__ == "__main__":
    main()
