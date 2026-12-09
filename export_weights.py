"""Export trained models for the web app: one weights file each in web/models/, listed in web/models/index.json.

    python export_weights.py add runs/honeybee_32_1.0/model.pt --name "bee 1.0" --note "16 memory channels"
    python export_weights.py refresh          # re-export every listed model whose checkpoint is here

index.json is the full list, in menu order (the first is the default), one model per line so it is easy to edit by
hand: {"name": menu name and ?model= value, "note": shown after the name, "about": shown under the menu,
"file": the weights file, "source": the checkpoint}. `add` replaces the weights of a model already listed, keeping
its note and description unless new ones are given. Which models the website build offers is set in web/models.js.
"""
import argparse
import json
import os
import re

import torch

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", "models")
LIST = os.path.join(MODELS, "index.json")


def weights(path):
    """A checkpoint as TF.js-shaped weights (channels last)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m, hidden = ck["model"], ck["config"]["hidden"]

    def tensor(w):
        return dict(shape=list(w.shape), data=[round(float(v), 7) for v in w.flatten()])

    cin = 2 + hidden
    return dict(hidden=hidden, hclip=ck["config"].get("hclip", 4.0), arch="dw", fire=ck["fire"],
                budget=float(ck["target_img"].sum()), iter=ck["iter"], source=path,
                fc1=tensor(m["fc1.weight"].permute(2, 3, 1, 0)), fc2=tensor(m["fc2.weight"].permute(2, 3, 1, 0)),
                dw=tensor(m["dw_fixed"].view(cin, 4, 3, 3).permute(2, 3, 0, 1)))  # (kh, kw, channel, filter)


def read_list():
    if not os.path.exists(LIST):
        return []
    with open(LIST) as f:
        return json.load(f)


def write_list(entries):
    with open(LIST, "w") as f:
        f.write("[\n" + ",\n".join("  " + json.dumps(e, ensure_ascii=False) for e in entries) + "\n]\n")


def export(ckpt, file):
    data = weights(ckpt)
    with open(os.path.join(MODELS, file), "w") as f:
        json.dump(data, f, separators=(",", ":"))
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="export a checkpoint and list it")
    a.add_argument("ckpt")
    a.add_argument("--name", required=True, help="menu name, also what ?model= matches")
    a.add_argument("--note", help="short text after the name in the menu")
    a.add_argument("--about", help="description under the menu")
    a.add_argument("--file", help="weights file name (default: from the name)")
    a.add_argument("--first", action="store_true", help="put it first, making it the default")
    sub.add_parser("refresh", help="re-export every listed model whose checkpoint is here")
    args = ap.parse_args()

    os.makedirs(MODELS, exist_ok=True)
    entries = read_list()
    if args.cmd == "add":
        e = next((x for x in entries if x["name"] == args.name), None)
        if e is None:
            e = {"name": args.name, "note": "", "about": ""}
            entries.insert(0 if args.first else len(entries), e)
        elif args.first:
            entries.remove(e)
            entries.insert(0, e)
        e["file"] = args.file or e.get("file") or re.sub(r"[^a-z0-9.]+", "-", args.name.lower()).strip("-") + ".json"
        e["source"] = args.ckpt
        for k in ("note", "about"):
            if getattr(args, k) is not None:
                e[k] = getattr(args, k)
        data = export(args.ckpt, e["file"])
        write_list(entries)
        print(f"{e['name']} <- {args.ckpt} (iteration {data['iter']}) -> web/models/{e['file']}")
    else:
        for e in entries:
            if os.path.isfile(e.get("source", "")):
                export(e["source"], e["file"])
                print(f"  {e['name']} <- {e['source']}")
            else:
                print(f"  {e['name']}: {e.get('source')} isn't here; kept web/models/{e['file']}")


if __name__ == "__main__":
    main()
