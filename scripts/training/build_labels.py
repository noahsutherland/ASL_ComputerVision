"""Build the label index for training (Steps 1-2).

Reads the official ASL Citizen split CSVs, checks which landmark files exist,
and writes:
    labels_all.csv  every video: split, participant, gloss, npz path, exists
    labels.csv      only the chosen vocabulary, with an integer label id
    vocab.json      gloss -> id (needed later by the live demo)


    # no options: uses scripts/training/my_glosses.txt if it exists, else top 30

    # the 30 glosses with the most training clips
    python scripts/training/build_labels.py --top-n 30

    # a hand-picked list (comma separated, or a text file with one gloss per line)
    python scripts/training/build_labels.py --glosses HELLO,THANKYOU,YES,NO,SORRY

    # look up exact gloss names first (substring match, case-insensitive)
    python scripts/training/build_labels.py --search hello,thank,sorry,please

    # everything
    python scripts/training/build_labels.py --all

Variants are NOT merged: 'SOCCER' and 'SOCCER2' stay separate classes.
Splits come only from the CSVs, never from folder names.
"""
import argparse
import difflib
import json
import os

import pandas as pd

SPLITS = ["train", "val", "test"]
DEFAULT_GLOSS_FILE = "scripts/training/my_glosses.txt"


def load_splits(splits_dir: str) -> pd.DataFrame:
    frames = []
    for s in SPLITS:
        df = pd.read_csv(os.path.join(splits_dir, f"{s}.csv"))
        df = df.rename(columns={"Participant ID": "participant",
                                "Video file": "video_file",
                                "Gloss": "gloss",
                                "ASL-LEX Code": "asl_lex"})
        df["split"] = s
        frames.append(df[["split", "participant", "video_file", "gloss", "asl_lex"]])
    out = pd.concat(frames, ignore_index=True)
    out["gloss"] = out["gloss"].astype(str).str.strip()
    return out


def check_files(df: pd.DataFrame, lm_dir: str) -> pd.DataFrame:
    """Mark rows whose landmark .npz exists and is non-empty."""
    sizes = {}
    with os.scandir(lm_dir) as it:  # one directory scan, much faster than 83k exists() calls
        for e in it:
            if e.name.endswith(".npz") and e.is_file():
                sizes[e.name] = e.stat().st_size
    stems = df["video_file"].str.replace(r"\.[^.]+$", "", regex=True)
    names = stems + ".npz"
    df = df.copy()
    df["npz_path"] = [os.path.join(lm_dir, n) for n in names]
    df["exists"] = [sizes.get(n, 0) > 0 for n in names]
    return df


def pick_vocab(df: pd.DataFrame, args) -> list[str]:
    ok = df[df["exists"]]
    train_counts = ok[ok["split"] == "train"]["gloss"].value_counts()
    all_glosses = set(ok["gloss"])

    if args.all:
        return sorted(all_glosses)

    if args.glosses:
        if os.path.isfile(args.glosses):
            wanted = [l.strip() for l in open(args.glosses) if l.strip()]
        else:
            wanted = [g.strip() for g in args.glosses.split(",") if g.strip()]
        unknown = [g for g in wanted if g not in all_glosses]
        for g in unknown:
            close = difflib.get_close_matches(g, all_glosses, n=3)
            print(f"  WARNING: '{g}' not found. Close matches: {close}")
        return sorted(set(wanted) - set(unknown))

    # top-N by training clips, but only glosses present in all three splits
    in_all = set.intersection(*[set(ok[ok["split"] == s]["gloss"]) for s in SPLITS])
    ranked = [g for g in train_counts.index if g in in_all]
    return sorted(ranked[: args.top_n])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits-dir", default="data/ASL_Citizen/splits")
    p.add_argument("--landmarks-dir", default="data/landmarks/asl_citizen")
    p.add_argument("--out-dir", default="scripts/training/artifacts")
    p.add_argument("--search", default=None,
                   help="comma list of words; prints matching gloss names with clip counts, then exits")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--top-n", type=int, default=None)
    g.add_argument("--glosses", default=None, help="comma list or text file")
    g.add_argument("--all", action="store_true")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # No vocabulary option given (e.g. the VS Code play button): use my_glosses.txt
    # if it exists, otherwise fall back to the 30 most common glosses.
    if args.top_n is None and not args.glosses and not args.all and not args.search:
        if os.path.isfile(DEFAULT_GLOSS_FILE):
            args.glosses = DEFAULT_GLOSS_FILE
            print(f"using {DEFAULT_GLOSS_FILE}")
        else:
            args.top_n = 30
            print(f"{DEFAULT_GLOSS_FILE} not found, using --top-n 30")

    df = load_splits(args.splits_dir)
    print(f"CSV rows: {len(df)}  " + str(df["split"].value_counts().to_dict()))

    # sanity: official splits should be signer-disjoint
    parts = {s: set(df[df["split"] == s]["participant"]) for s in SPLITS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        shared = parts[a] & parts[b]
        print(f"signers shared between {a} and {b}: {len(shared)}"
              + ("  <-- LEAK, investigate" if shared else ""))

    df = check_files(df, args.landmarks_dir)
    n_missing = int((~df["exists"]).sum())
    print(f"landmark files missing or empty: {n_missing} of {len(df)}")
    if n_missing:
        print(df[~df["exists"]].head(5)[["split", "video_file"]].to_string(index=False))

    if args.search:
        ok = df[df["exists"]]
        counts = ok.pivot_table(index="gloss", columns="split", values="video_file",
                                aggfunc="count", fill_value=0).reindex(columns=SPLITS, fill_value=0)
        for term in [t.strip() for t in args.search.split(",") if t.strip()]:
            hit = counts[counts.index.str.contains(term, case=False, regex=False)]
            print(f"\n'{term}': {len(hit)} match(es)")
            if len(hit):
                print(hit.to_string())
        print("\nUse the exact names in the left column with --glosses.")
        return

    df.to_csv(os.path.join(args.out_dir, "labels_all.csv"), index=False)

    vocab = pick_vocab(df, args)
    if not vocab:
        raise SystemExit("No glosses selected.")
    gloss2id = {g: i for i, g in enumerate(vocab)}

    sel = df[df["exists"] & df["gloss"].isin(gloss2id)].copy()
    sel["label"] = sel["gloss"].map(gloss2id)
    sel = sel[["split", "participant", "video_file", "gloss", "label", "npz_path"]]
    sel.to_csv(os.path.join(args.out_dir, "labels.csv"), index=False)
    with open(os.path.join(args.out_dir, "vocab.json"), "w") as fh:
        json.dump(gloss2id, fh, indent=1)

    print(f"\nvocabulary: {len(vocab)} glosses, {len(sel)} clips")
    per = sel.pivot_table(index="gloss", columns="split", values="label",
                          aggfunc="count", fill_value=0)[SPLITS]
    print(f"clips per gloss  min/median/max (train): "
          f"{per['train'].min()}/{int(per['train'].median())}/{per['train'].max()}")
    thin = per[(per[SPLITS] == 0).any(axis=1)]
    if len(thin):
        print("glosses with zero clips in some split:\n", thin.to_string())
    if len(vocab) <= 40:
        print(per.to_string())
    print(f"\nwrote {args.out_dir}/labels_all.csv, labels.csv, vocab.json")


if __name__ == "__main__":
    main()