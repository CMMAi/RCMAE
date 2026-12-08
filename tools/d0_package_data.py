"""Bundle everything the HPC D0 runs read into one tar (nothing is uploaded here).

Layout inside the tar (root folder d0_downstream/, matching jobs/d0_downstream.sh):
  original/<subfolder>/<id>/<graph file>          original graphs, 3 pools (2,500 frames)
  corrected/<subfolder>/<id>/<graph file>         corrected graphs (transposed-lookup fix)
  p1b_rebar/<sidecar pool>/<id>/rebar.pt          P1b reinforcement-ratio sidecars
  period_labels/<subfolder>/<id>/period_labels.json
  splits/...  labels/...                          copies of the repo files (the code upload has them too)
  MANIFEST.sha256                                 sha256  relative path, for `sha256sum -c` on the HPC

Every graph and sidecar is checked against the sha256 in splits/<task>/pool.json while it is read.

usage:
  python tools/d0_package_data.py --dry_run          # sizes only
  python tools/d0_package_data.py --out /path/to/d0_data/package/d0_downstream.tar
On the HPC:  tar xf d0_downstream.tar -C /path/to/datasets/
             cd .../d0_downstream && sha256sum -c --quiet MANIFEST.sha256

Inverted-triangle static labels (--static_labels tri): the same layout with root folder
d0_downstream_static_tri/ and the pools static_linear_tri, static_nonlinear_tri plus their 15-story
OOD sets (static_*_tri_ood15f); data from tools/d0_build_static_tri.py (default roots under
D0_data/static_tri). The default (v1) package is unchanged.
  python tools/d0_package_data.py --static_labels tri --dry_run
  python tools/d0_package_data.py --static_labels tri
"""
import argparse
import hashlib
import io
import os
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d0 import pools  # noqa: E402

ROOT = "d0_downstream"
TRI = {
    "root": "d0_downstream_static_tri",
    "pools": list(pools.TRI_TASKS) + list(pools.OOD15F_STATIC),
    "graph_root": "/path/to/d0_data/static_tri/original",
    "corrected_root": "/path/to/d0_data/static_tri/corrected",
    "rebar_root": "/path/to/d0_data/static_tri/p1b_rebar",
    "out": "/path/to/d0_data/package/d0_downstream_static_tri.tar",
}


def entries(a):
    """(kind, source path, archive path, expected sha256 or None)"""
    out = []
    for task in getattr(a, "pools", None) or pools.TASKS:
        tp = pools.get_task(task)
        man = pools.load_pool_manifest(task)
        for fid, r in man["frames"].items():
            rel = f"{r['subfolder']}/{fid}/{tp.graph_file}"
            out.append(("original", os.path.join(a.graph_root, rel), f"original/{rel}", r["sha256_original"]))
            out.append(("corrected", os.path.join(a.corrected_root, rel), f"corrected/{rel}", r["sha256_corrected"]))
            srel = f"{tp.sidecar_pool}/{fid}/rebar.pt"
            out.append(("p1b_rebar", os.path.join(a.rebar_root, srel), f"p1b_rebar/{srel}", r["sidecar_sha256"]))
            if task == "natural_period":
                lrel = f"{r['subfolder']}/{fid}/period_labels.json"
                out.append(("period_labels", os.path.join(a.label_root, lrel), f"period_labels/{lrel}", None))
    for sub in ("splits", "labels"):
        base = pools.REPO / sub
        for dp, _, fs in os.walk(base):
            for f in sorted(fs):
                p = os.path.join(dp, f)
                out.append((sub, p, f"{sub}/{os.path.relpath(p, base).replace(os.sep, '/')}", None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph_root", default=None, help="default /path/to/graphs (tri: see TRI)")
    ap.add_argument("--corrected_root", default=None, help="default /path/to/corrected_graphs")
    ap.add_argument("--rebar_root", default=None, help="default /path/to/rebar_sidecars")
    ap.add_argument("--label_root", default="/path/to/d0_data/period_labels")
    ap.add_argument("--out", default=None, help="default /path/to/d0_data/package/d0_downstream.tar")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--static_labels", default="v1", choices=list(pools.STATIC_LABEL_VERSIONS))
    a = ap.parse_args()
    global ROOT
    if a.static_labels == "tri":
        dflt = TRI
        ROOT = TRI["root"]
        a.pools = TRI["pools"]
    else:
        dflt = {"graph_root": "/path/to/graphs",
                "corrected_root": "/path/to/corrected_graphs",
                "rebar_root": "/path/to/rebar_sidecars",
                "out": "/path/to/d0_data/package/d0_downstream.tar"}
        a.pools = None
    for k in ("graph_root", "corrected_root", "rebar_root", "out"):
        if getattr(a, k) is None:
            setattr(a, k, dflt[k])
    ents = entries(a)
    sizes = {}
    missing = []
    for kind, src, _, _ in ents:
        if not os.path.exists(src):
            missing.append(src)
            continue
        n, b = sizes.get(kind, (0, 0))
        sizes[kind] = (n + 1, b + os.path.getsize(src))
    for kind, (n, b) in sizes.items():
        print(f"{kind:14s} {n:6d} files {b / 2**20:9.1f} MiB")
    tot = sum(b for _, b in sizes.values())
    print(f"{'total':14s} {sum(n for n, _ in sizes.values()):6d} files {tot / 2**20:9.1f} MiB")
    if missing:
        print(f"{len(missing)} missing files, e.g. {missing[:3]}")
        raise SystemExit(1)
    if a.dry_run:
        return
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    tmp = a.out + ".part"
    lines = []
    t0 = time.time()
    with tarfile.open(tmp, "w") as tar:
        for k, (kind, src, arc, want) in enumerate(ents):
            with open(src, "rb") as f:
                blob = f.read()
            h = hashlib.sha256(blob).hexdigest()
            if want is not None and h != want:
                raise SystemExit(f"sha256 mismatch for {src} (pool manifest {want[:12]}, file {h[:12]})")
            info = tarfile.TarInfo(f"{ROOT}/{arc}")
            info.size = len(blob)
            info.mtime = int(os.path.getmtime(src))
            tar.addfile(info, io.BytesIO(blob))
            lines.append(f"{h}  {arc}")
            if k % 1000 == 0:
                print(f"{k}/{len(ents)} {time.time() - t0:.0f}s", flush=True)
        man = ("\n".join(lines) + "\n").encode()
        info = tarfile.TarInfo(f"{ROOT}/MANIFEST.sha256")
        info.size = len(man)
        info.mtime = int(time.time())
        tar.addfile(info, io.BytesIO(man))
    os.replace(tmp, a.out)
    print(f"wrote {a.out} ({os.path.getsize(a.out) / 2**20:.1f} MiB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
