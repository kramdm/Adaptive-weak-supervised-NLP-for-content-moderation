"""Export only new samples. Existing label rows are never rewritten."""
import argparse
import csv
import os
import tempfile
from pathlib import Path


def export(root):
    if not root.is_dir():
        raise SystemExit("No samples folder yet")
    path=root/"labels.csv"
    fields=["path","label","pack","split"]
    rows=[]
    if path.exists():
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f)
            if not set(fields)<=set(reader.fieldnames or []):
                raise ValueError("Wrong CSV header")
            fields=reader.fieldnames
            rows=list(reader)
    known={row["path"] for row in rows}
    splits={}
    for r in rows:
        if r["split"]:
            if splits.setdefault(r["pack"],r["split"])!=r["split"]:
                raise ValueError("Pack has conflicting splits")
    pending=[]
    for tile in sorted(root.glob("*/*.png")):
        name=tile.relative_to(root).as_posix()
        pack=tile.parent.name
        if name not in known:
            pending.append(dict(path=name,pack=pack,label="",split=splits.get(pack,"")))
    if pending:
        with tempfile.NamedTemporaryFile("w",encoding="utf-8-sig",newline="",dir=root,delete=False) as out:
            w=csv.DictWriter(out,fieldnames=fields)
            w.writeheader()
            w.writerows(rows+pending)
        os.replace(out.name,path)
    print("New:",len(pending),"Total:",len(rows)+len(pending),"CSV:",path)
    return len(pending)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",nargs="?",type=Path,default=Path(__file__).resolve().parents[1]/"data/ocr_samples")
    export(parser.parse_args().root)

