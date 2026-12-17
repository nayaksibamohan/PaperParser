"""Ingestion burst: upload N distinct PDFs at once and time them to a terminal status.

  python loadtest/ingestion_burst.py --api http://localhost:8000 --group <document_group_id> --count 50

Reports time-to-terminal per document (p50/p95/max), total wall time and
documents/minute as JSON (also written to --out). Pair it with the Ingestion
dashboard to see which stage and which worker replica was the bottleneck.
"""

import argparse
import concurrent.futures as cf
import json
import os
import statistics
import time
import uuid

import httpx

TERMINAL = {"done", "failed", "duplicate", "deleted", "superseded"}


def make_pdf(n: int, pages: int = 3) -> bytes:
    """A minimal valid multi-page text PDF whose text is unique per n (so dedup never collapses the burst)."""
    objs = []

    def add(body: str) -> int:
        objs.append(body)
        return len(objs)

    font = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    contents = []
    for p in range(pages):
        text = f"Burst document {n} page {p + 1} unique {uuid.uuid4().hex} " + ("lorem ipsum dolor sit amet " * 20)
        stream = f"BT /F1 10 Tf 40 750 Td ({text[:200]}) Tj ET"
        contents.append(add(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream"))
    pages_obj_id = len(objs) + pages + 1
    for c in contents:
        page_ids.append(add(f"<< /Type /Page /Parent {pages_obj_id} 0 R /MediaBox [0 0 612 792] "
                            f"/Contents {c} 0 R /Resources << /Font << /F1 {font} 0 R >> >> >>"))
    assert add("<< /Type /Pages /Kids [" + " ".join(f"{i} 0 R" for i in page_ids) + f"] /Count {pages} >>") == pages_obj_id
    catalog = add(f"<< /Type /Catalog /Pages {pages_obj_id} 0 R >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--group", required=True, help="document_group_id to upload into")
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--out", default="loadtest/results/ingestion_burst.json")
    args = ap.parse_args()

    client = httpx.Client(base_url=args.api, timeout=60)
    tok = client.post("/auth/login", json={"email": os.environ["LOADTEST_EMAIL"],
                                           "password": os.environ["LOADTEST_PASSWORD"]})
    tok.raise_for_status()
    client.headers["Authorization"] = f"Bearer {tok.json()['access_token']}"

    run = uuid.uuid4().hex[:6]
    started = {}

    def upload(i: int):
        name = f"burst-{run}-{i}.pdf"
        t = time.time()
        r = client.post("/documents", files={"file": (name, make_pdf(i), "application/pdf")},
                        data={"document_group_id": args.group})
        r.raise_for_status()
        started[r.json()["id"]] = t

    t0 = time.time()
    with cf.ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(upload, range(args.count)))
    upload_s = time.time() - t0

    finished: dict[str, tuple[float, str]] = {}
    while len(finished) < len(started) and time.time() - t0 < args.timeout:
        for d in client.get("/documents").json():
            if d["id"] in started and d["id"] not in finished and d["status"] in TERMINAL:
                finished[d["id"]] = (time.time() - started[d["id"]], d["status"])
        time.sleep(2)

    durations = sorted(v[0] for v in finished.values())
    pct = lambda q: durations[min(len(durations) - 1, int(q * len(durations)))] if durations else None  # noqa: E731
    statuses: dict[str, int] = {}
    for _, s in finished.values():
        statuses[s] = statuses.get(s, 0) + 1
    wall = time.time() - t0
    result = {
        "count": args.count, "uploaded_in_s": round(upload_s, 1), "wall_s": round(wall, 1),
        "completed": len(finished), "not_finished": len(started) - len(finished), "statuses": statuses,
        "time_to_terminal_s": {"p50": pct(0.5), "p95": pct(0.95), "max": durations[-1] if durations else None,
                               "mean": round(statistics.mean(durations), 1) if durations else None},
        "docs_per_minute": round(len(finished) / wall * 60, 2),
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(result, open(args.out, "w"), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
