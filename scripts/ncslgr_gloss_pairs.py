import json, os, re, sys

eaf_dir = sys.argv[1]              # e.g. data/ncslgr/elanBUcorpus
out_path = sys.argv[2]             # e.g. data/ncslgr/pairs.jsonl

def tier(xml, name):
    m = re.findall(f'TIER_ID="{name}">([\\s\\S]*?)</TIER>', xml)
    if not m:
        return []
    return [(int(s[2:]), int(e[2:]), t) for s, e, t in re.findall(
        r'TIME_SLOT_REF1="(.*)" TIME_SLOT_REF2="(.*)">\n.*<ANNOTATION_VALUE>(.*?)</ANNOTATION_VALUE>', m[0])]

n = 0
with open(out_path, "w") as out:
    for f in sorted(os.listdir(eaf_dir)):
        if not f.endswith(".eaf"):
            continue
        xml = open(os.path.join(eaf_dir, f), encoding="utf-8").read()
        glosses = tier(xml, "main gloss")
        for s, e, text in tier(xml, "English translation"):
            g = " ".join(t for s2, e2, t in glosses if s2 >= s and e2 <= e)
            if g and text:
                out.write(json.dumps({"file": f, "gloss": g, "text": text}) + "\n")
                n += 1
print(f"wrote {n} pairs")