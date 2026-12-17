"""Locust scenarios for PaperParser's query path.

Run against a stack started with docker-compose.loadtest.yml, which turns on
STUB_EXTERNALS (no OpenAI calls, no cost) and relaxes the rate limiter. See
docs/perf-baseline.md for the exact scenarios and commands.

Environment:
  LOADTEST_EMAIL / LOADTEST_PASSWORD   login of a user that can query the seeded group
  LOADTEST_REPEAT_RATIO                0..1, share of requests that repeat a question
                                       already asked (cache hits). 0.9 = hit-heavy, 0 = miss-heavy.
  LOADTEST_SHAPE                       ramp | soak | flat (flat = whatever -u/-r/-t say)
  LOADTEST_MAX_USERS, LOADTEST_SOAK_SECONDS
"""

import itertools
import os
import random
import uuid

from locust import HttpUser, LoadTestShape, between, events, task

REPEAT_RATIO = float(os.getenv("LOADTEST_REPEAT_RATIO", "0.5"))
POOL_SIZE = 20  # distinct questions that get repeated -> cache hits after the first ask

TOPICS = ["attention mechanisms", "protein folding", "graph neural networks", "retrieval augmented generation",
          "contrastive learning", "diffusion models", "federated learning", "quantization", "tokenization", "scaling laws"]
_counter = itertools.count()
REPEATED = [f"Explain {t} in paper number {i}" for i, t in enumerate(TOPICS * (POOL_SIZE // len(TOPICS)))]


def _question() -> str:
    if random.random() < REPEAT_RATIO:
        return random.choice(REPEATED)
    # Unique text -> guaranteed cache miss (a different embedding and cache key).
    return f"What does {random.choice(TOPICS)} say about case {uuid.uuid4().hex[:12]}?"


class QueryUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self):
        email = os.environ["LOADTEST_EMAIL"]
        password = os.environ["LOADTEST_PASSWORD"]
        r = self.client.post("/auth/login", json={"email": email, "password": password}, name="/auth/login")
        r.raise_for_status()
        self.client.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        self.document_group_id, self.user_group_id = self._discover_groups()

    def _discover_groups(self):
        dg = self.client.get("/document-groups", name="/document-groups").json()
        ug = self.client.get("/user-groups", name="/user-groups").json()
        if not dg or not ug:
            raise RuntimeError("no groups visible to the load-test user; run loadtest/seed_corpus.py first")
        return dg[0]["id"], ug[0]["id"]

    def _body(self, key: str, text: str) -> dict:
        return {key: text, "user_group_id": self.user_group_id, "document_group_id": self.document_group_id}

    @task(5)
    def search(self):
        self.client.post("/search", json=self._body("query", _question()), name="/search")

    @task(3)
    def ask(self):
        self.client.post("/ask", json=self._body("question", _question()), name="/ask")

    @task(2)
    def ask_stream(self):
        # Read the whole SSE body so the request lasts as long as the stream does.
        with self.client.post("/ask/stream", json=self._body("question", _question()),
                              name="/ask/stream", stream=True, catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"status {r.status_code}")
                return
            for _ in r.iter_lines():
                pass
            r.success()
    # /ask/agentic is left out on purpose: under STUB_EXTERNALS the stub does not
    # drive tool-calling loops, so it would not measure anything real.


@events.test_start.add_listener
def _announce(environment, **_):
    print(f"[loadtest] repeat ratio={REPEAT_RATIO} shape={os.getenv('LOADTEST_SHAPE', 'flat')}")


if os.getenv("LOADTEST_SHAPE") in ("ramp", "soak"):
    # Defined only when asked for: Locust activates any LoadTestShape subclass it
    # finds, which would override the -u/-r/-t flags of a plain run.

    class StagedShape(LoadTestShape):
        """ramp: 10 one-minute steps up to MAX users, then stop.
        soak: ramp to MAX/2 over 2 minutes, then hold for SOAK seconds."""

        max_users = int(os.getenv("LOADTEST_MAX_USERS", "100"))
        soak_seconds = int(os.getenv("LOADTEST_SOAK_SECONDS", "1800"))

        def tick(self):
            t = self.get_run_time()
            if os.getenv("LOADTEST_SHAPE") == "ramp":
                steps, step_s = 10, 60
                if t > steps * step_s + 120:
                    return None
                step = min(int(t // step_s) + 1, steps)
                return (self.max_users * step // steps, max(1, self.max_users // steps))
            hold = max(1, self.max_users // 2)
            if t > 120 + self.soak_seconds:
                return None
            return (min(hold, max(1, int(hold * t / 120))), max(1, hold // 10))
