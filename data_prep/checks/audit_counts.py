"""Duplicate and near-duplicate counts quoted in the report's data section.
Usage (from the repository root):  python data_prep/checks/audit_counts.py
Needs RODD/annotations, data_prep/cache/hashes.csv (01_hash_images.py) and data_prep/out/{train,val,test}.json.
Writes data_prep/checks/audit_counts.json.

  - byte-identical groups: files in RODD/images with the same SHA-256 under different names (all
    22,838 files, also those no annotation file uses), and how many of these groups have a member in
    the original train file and a member in the original val file
  - v1 cross-split pairs: dHash Hamming distance over every pair of images in different v1 splits
"""
import csv, json, itertools, collections
import numpy as np

R, C, O = "RODD", "data_prep", "data_prep/out"
H = {r["file_name"]: r for r in csv.DictReader(open(f"{C}/cache/hashes.csv"))}

# 1. byte-identical groups in the original files
side = collections.defaultdict(set)
for f, name in [("instances_train2017.json", "train"), ("instances_val2017.json", "val")]:
    for im in json.load(open(f"{R}/annotations/{f}"))["images"]:
        side[im["file_name"]].add(name)
groups = collections.defaultdict(set)
for fn in H:
    groups[H[fn]["sha256"]].add(fn)
dup = [g for g in groups.values() if len(g) > 1]
both = [g for g in dup if {"train", "val"} <= set().union(*(side.get(f, set()) for f in g))]

# 2. dHash distances between v1 splits
splits = {s: sorted({im["file_name"] for im in json.load(open(f"{O}/{s}.json"))["images"]}) for s in ("train", "val", "test")}
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def dh(files): return np.array([int(H[f]["dhash"], 16) for f in files], dtype=np.uint64)
def shas(files): return {H[f]["sha256"] for f in files}

hist = np.zeros(65, dtype=np.int64)
shared_sha = 0
for a, b in itertools.combinations(splits, 2):
    A, B = dh(splits[a]), dh(splits[b])
    shared_sha += len(shas(splits[a]) & shas(splits[b]))
    for i in range(0, len(A), 512):
        x = (A[i:i + 512, None] ^ B[None, :]).view(np.uint8).reshape(-1, len(B), 8)
        hist += np.bincount(POP[x].sum(axis=2, dtype=np.int64).ravel(), minlength=65)

out = {
    "original_byte_identical_groups": len(dup),
    "original_byte_identical_groups_in_train_and_val": len(both),
    "v1_cross_split_pairs": int(hist.sum()),
    "v1_cross_split_shared_sha256": shared_sha,
    "v1_cross_split_pairs_dhash_le_6": int(hist[:7].sum()),
    "v1_cross_split_pairs_dhash_7_or_8": int(hist[7:9].sum()),
    "v1_cross_split_pairs_dhash_7_to_10": int(hist[7:11].sum()),
}
json.dump(out, open(f"{C}/checks/audit_counts.json", "w"), indent=2)
for k, v in out.items(): print(f"{k:50} {v:,}")
