"""Stage 3 queue status, throughput by GPU type, and requeue (docs/08 section 8.8).

Stdlib only, so the same file runs under the syntax system python and locally.

  python3 -I src/m44_stage3_status.py --all            # local + syntax, combined
  python3 -I src/m44_stage3_status.py --root <dir>     # one side only
  python3 -I src/m44_stage3_status.py --root <dir> --requeue-failed
  python3 -I src/m44_stage3_status.py --root <dir> --requeue-stale 120

Requeue removes a claim directory so the next worker can take that chunk again.
--requeue-stale is for a worker killed mid-chunk (node drain, time limit): the
claim has a start and no done, and nothing has touched it for N minutes. Both
are opt-in, because a chunk that fails for a real reason must be looked at and
not silently retried forever.
"""
import argparse
import json
import os
import subprocess
import sys
import time

LOCAL = "/data/work/dream/data/immrep25/stage3"
SYNTAX = "/gpfs/jaeohshin/work/dream/immrep25_full10k/stage3"
ROWS = {"af3": 25, "pt2": 50, "boltz": 100}  # rows per chunk
# Fallback seconds per row, measured in the stage 2 probe (results/M41_probe100_audit.json):
# AF3 15.9 s on H100 NVL (job 497760), 45.5 s on A40, 55.6 s on A10; Protenix 22.3 s on
# H100, 24.3 s on A100; Boltz-2 19.5 s on the local 4090. Used until this run has medians.
SEED_SEC = {"af3": 16.0, "pt2": 23.0, "boltz": 19.5}


def scan(root, engines):
    out = {}
    for e in engines:
        q, cl = f"{root}/queue/{e}", f"{root}/claims/{e}"
        if not os.path.isdir(q):
            continue
        total = len([c for c in os.listdir(q) if c.startswith("chunk_")])
        claimed = sorted(os.listdir(cl)) if os.path.isdir(cl) else []
        done, failed, inflight, times, reserved = [], [], [], [], []
        for c in claimed:
            d = f"{cl}/{c}"
            if is_reserved(d):
                # Held for a worker on another filesystem (see docs/09 section 9.2).
                # It never gets a done here, so it must not count as in flight and
                # must never be requeued as stale: that would hand the same chunk
                # to a cluster worker while the local box is still folding it.
                reserved.append(c)
            elif os.path.exists(f"{d}/done"):
                done.append(c)
                try:
                    p = open(f"{d}/done").read().split()
                    times.append((" ".join(p[1:-2]) or p[1], int(p[-2])))
                except Exception:
                    pass
            elif os.path.exists(f"{d}/failed"):
                failed.append(c)
            else:
                age = time.time() - os.path.getmtime(d)
                inflight.append((c, int(age / 60)))
        by_gpu = {}
        for gpu, el in times:
            by_gpu.setdefault(gpu, []).append(el)
        out[e] = {
            "chunks_total": total,
            "chunks_done": len(done),
            "chunks_failed": len(failed),
            "chunks_inflight": len(inflight),
            "chunks_reserved": len(reserved),
            "chunks_pending": total - len(claimed),
            "rows_done": len(done) * ROWS[e],
            "rows_total": total * ROWS[e],
            "failed_chunks": failed[:10],
            "inflight": sorted(inflight, key=lambda x: -x[1])[:10],
            "sec_per_chunk_by_gpu": {
                g: {"n": len(v), "median": sorted(v)[len(v) // 2],
                    "per_row": round(sorted(v)[len(v) // 2] / ROWS[e], 1)}
                for g, v in sorted(by_gpu.items())
            },
        }
    return out


RESERVED_MARK = "reserved"


def is_reserved(claim_dir):
    """True if this claim is held for a worker we cannot see from here."""
    try:
        return RESERVED_MARK in open(f"{claim_dir}/start").read()
    except OSError:
        return False


def requeue(root, engines, failed=False, stale_min=0, release_reserved=False):
    import shutil
    n = 0
    for e in engines:
        cl = f"{root}/claims/{e}"
        if not os.path.isdir(cl):
            continue
        for c in sorted(os.listdir(cl)):
            d = f"{cl}/{c}"
            if os.path.exists(f"{d}/done"):
                continue
            if is_reserved(d) and not release_reserved:
                continue
            is_failed = os.path.exists(f"{d}/failed")
            age_min = (time.time() - os.path.getmtime(d)) / 60
            if (failed and is_failed) or (stale_min and not is_failed and age_min > stale_min):
                shutil.rmtree(d)
                print(f"requeued {e}/{c}" + (" (failed)" if is_failed else f" (stale {int(age_min)}m)"))
                n += 1
    print(f"requeued {n} chunks")


def eta(rep, workers):
    """Remaining GPU-hours and wall ETA given the measured per-row medians."""
    gpu_h, rows_left = 0.0, 0
    for e, r in rep.items():
        pr = [v["per_row"] for v in r["sec_per_chunk_by_gpu"].values()]
        med = sorted(pr)[len(pr) // 2] if pr else SEED_SEC[e]
        left = r["rows_total"] - r["rows_done"]
        rows_left += left
        gpu_h += left * med / 3600
    return gpu_h, rows_left, (gpu_h / workers if workers else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--remote", action="store_true",
                    help="scan the syntax queues over ssh (all three engines live there)")
    ap.add_argument("--engines", default="")
    ap.add_argument("--requeue-failed", action="store_true")
    ap.add_argument("--requeue-stale", type=int, default=0)
    ap.add_argument("--release-reserved", action="store_true",
                    help="also release claims reserved for another filesystem's worker; "
                         "only after confirming that worker has stopped")
    ap.add_argument("--workers", type=int, default=8, help="cluster GPUs, for the ETA")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.remote:
        root = a.root or SYNTAX
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "syntax-jaeohshin",
             f"python3 -I - --root {root} --engines af3,pt2,boltz --json"],
            input=open(__file__).read(), capture_output=True, text=True, timeout=180)
        if r.returncode != 0 or not r.stdout.strip():
            print(r.stderr.strip() or "ssh returned nothing", file=sys.stderr)
            sys.exit(1)
        rep = {k: v for k, v in json.loads(r.stdout).items() if v}
    elif a.all:
        rep = {}
        rep["boltz"] = scan(LOCAL, ["boltz"]).get("boltz", {})
        try:
            r = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "syntax-jaeohshin",
                 f"python3 -I - --root {SYNTAX} --engines af3,pt2 --json"],
                input=open(__file__).read(), capture_output=True, text=True, timeout=120)
            rep.update(json.loads(r.stdout))
        except Exception as ex:
            print(f"(syntax unreachable: {ex})", file=sys.stderr)
        rep = {k: v for k, v in rep.items() if v}
    else:
        root = a.root or LOCAL
        eng = a.engines.split(",") if a.engines else ["af3", "pt2", "boltz"]
        if a.requeue_failed or a.requeue_stale:
            requeue(root, eng, a.requeue_failed, a.requeue_stale, a.release_reserved)
            return
        rep = scan(root, eng)

    if a.json:
        print(json.dumps(rep))
        return

    for e, r in rep.items():
        print(f"=== {e} ===")
        res = r.get("chunks_reserved", 0)
        print(f"  chunks  : {r['chunks_done']} done / {r['chunks_failed']} failed / "
              f"{r['chunks_inflight']} in flight / {r['chunks_pending']} pending "
              f"of {r['chunks_total']}"
              + (f"   [{res} reserved elsewhere]" if res else ""))
        print(f"  rows    : {r['rows_done']} / {r['rows_total']}"
              f"  ({100 * r['rows_done'] / max(r['rows_total'], 1):.1f}%)")
        for g, v in r["sec_per_chunk_by_gpu"].items():
            print(f"    {g:<28} n={v['n']:<4} {v['per_row']}s/row")
        if r["failed_chunks"]:
            print(f"  FAILED  : {r['failed_chunks']}")
        if r["inflight"]:
            print(f"  oldest in flight: {r['inflight'][:3]}")
        print()
    gpu_h, rows_left, wall = eta(rep, a.workers)
    print(f"remaining: {rows_left} rows, {gpu_h:.0f} GPU-h  "
          f"-> ~{wall:.1f} h wall on {a.workers} GPUs (cluster engines only)")


if __name__ == "__main__":
    main()
