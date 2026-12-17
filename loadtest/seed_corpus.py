"""Create a synthetic, already-indexed corpus for the query load tests.

Run inside the stack (it needs Postgres, Qdrant and the app code):

  docker compose -f docker-compose.yml -f docker-compose.loadtest.yml run --rm \
    -e PYTHONPATH=/app -e LOADTEST_EMAIL=... -e LOADTEST_PASSWORD=... \
    -v "$PWD/loadtest:/loadtest" worker python /loadtest/seed_corpus.py --docs 200

Prerequisite: an admin user (scripts/create_admin.py). The script is idempotent
per run name: it creates a User Group + Document Group, links them, then writes
--docs fake papers straight to Postgres and Qdrant (embeddings come from the
stub, so no OpenAI key is needed). Real parsing is covered by ingestion_burst.py.
"""

import argparse
import os
import sys
import uuid

import httpx

sys.path.insert(0, "/app")

from app.chunking import ChildChunk, ParentChunk  # noqa: E402
from app.doc_status import STATUS_DONE, create_document, update_status  # noqa: E402
from app.qdrant_store import get_qdrant_client  # noqa: E402
from app.config import settings  # noqa: E402
import worker  # noqa: E402

WORDS = ("attention transformer gradient protein folding graph retrieval embedding contrastive diffusion "
         "federated quantization tokenizer scaling benchmark ablation baseline latency throughput").split()


def synthetic_parents(seed: int, parents: int, children: int) -> list[ParentChunk]:
    out = []
    for p in range(parents):
        pid = str(uuid.uuid4())
        parent = ParentChunk(parent_id=pid, text="", page_number=p + 1, chunk_index=p)
        for c in range(children):
            text = " ".join(WORDS[(seed + p * 7 + c * 3 + k) % len(WORDS)] for k in range(60))
            parent.children.append(ChildChunk(child_id=str(uuid.uuid4()), parent_id=pid, text=text, page_number=p + 1))
        parent.text = " ".join(ch.text for ch in parent.children)
        out.append(parent)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=200)
    ap.add_argument("--api", default=os.getenv("API_URL", "http://api:8000"))
    ap.add_argument("--run", default="loadtest")
    args = ap.parse_args()

    with httpx.Client(base_url=args.api, timeout=30) as http:
        tok = http.post("/auth/login", json={"email": os.environ["LOADTEST_EMAIL"],
                                              "password": os.environ["LOADTEST_PASSWORD"]})
        tok.raise_for_status()
        http.headers["Authorization"] = f"Bearer {tok.json()['access_token']}"
        me = http.get("/auth/me").json()
        ug = http.post("/user-groups", json={"name": f"{args.run}-users-{uuid.uuid4().hex[:6]}"}).json()
        dg = http.post("/document-groups", json={"name": f"{args.run}-docs-{uuid.uuid4().hex[:6]}"}).json()
        http.post(f"/document-groups/{dg['id']}/associations", json={"user_group_id": ug["id"]}).raise_for_status()

    qdrant = get_qdrant_client()
    for i in range(args.docs):
        key = f"{args.run}-{uuid.uuid4().hex[:8]}-{i}.pdf"
        create_document(key, key, me["id"], dg["id"])
        worker.store_chunks_in_vector_db(synthetic_parents(i, parents=4, children=5), qdrant,
                                         settings.qdrant_collection, key, f"Synthetic paper {i}", "en")
        update_status(key, STATUS_DONE)
        if (i + 1) % 25 == 0:
            print(f"seeded {i + 1}/{args.docs}", flush=True)
    print(f"done: {args.docs} docs, {args.docs * 20} child chunks in document group {dg['id']}")


if __name__ == "__main__":
    main()
