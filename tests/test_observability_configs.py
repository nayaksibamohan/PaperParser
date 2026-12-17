"""The monitoring stack under observability/ is configuration, so nothing
fails loudly when it drifts from the code: rename a metric and the dashboard
panel just goes blank, mistype a label and an alert can never fire.

These tests tie the two together: every metric and label that an alert rule,
recording rule or dashboard panel mentions must be one the code actually
defines (found by parsing app/*.py, not by importing it), the runbook links
must resolve, and the Grafana layout must be valid. They do not replace
`promtool check rules` (syntax) - see docs/runbooks/observability.md.
"""

import ast
import json
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parent.parent
OBS = ROOT / "observability"
METRIC_FACTORIES = {"Counter", "Gauge", "Histogram"}
# Labels Prometheus/Grafana add themselves, plus labels carried by our recording rules.
BUILTIN_LABELS = {"job", "instance", "le", "quantile", "alertname", "alertstate", "severity", "system"}
SUFFIXES = ("_bucket", "_sum", "_count")


# --------------------------------------------------------------------------- #
# What the code defines
# --------------------------------------------------------------------------- #


def _defined_metrics() -> dict[str, set[str]]:
    """{metric name as exposed: declared label names}, parsed from source."""
    metrics: dict[str, set[str]] = {}
    for path in [*(ROOT / "app").rglob("*.py"), ROOT / "worker.py"]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name not in METRIC_FACTORIES or not node.args:
                continue
            first = node.args[0]
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                continue
            labels: set[str] = set()
            label_node = node.args[2] if len(node.args) > 2 else None
            for kw in node.keywords:
                if kw.arg == "labelnames":
                    label_node = kw.value
            if isinstance(label_node, (ast.List, ast.Tuple)):
                labels = {e.value for e in label_node.elts if isinstance(e, ast.Constant)}
            metrics[first.value] = labels
    return metrics


DEFINED = _defined_metrics()


def _base_metric(name: str) -> str | None:
    """Resolves series names used in PromQL (…_bucket/_sum/_count) to the
    metric the code defines."""
    if name in DEFINED:
        return name
    for suffix in SUFFIXES:
        if name.endswith(suffix) and name[: -len(suffix)] in DEFINED:
            return name[: -len(suffix)]
    return None


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #


def _load_rules():
    rules = []
    for path in sorted((OBS / "prometheus" / "rules").glob("*.yml")):
        for group in yaml.safe_load(path.read_text())["groups"]:
            for rule in group["rules"]:
                rules.append((path.name, group["name"], rule))
    return rules


RULES = _load_rules()
RECORDED = {rule["record"] for _, _, rule in RULES if "record" in rule}
ALERTS = [(f, g, r) for f, g, r in RULES if "alert" in r]


def _check_expr(expr: str, where: str) -> list[str]:
    """Problems with one PromQL expression: unknown metrics, labels that the
    referenced metrics do not have, unknown recording rules."""
    problems = []
    used = set(re.findall(r"\bpaperparser_[a-z0-9_]+", expr))
    allowed_labels = set(BUILTIN_LABELS)
    for series in used:
        base = _base_metric(series)
        if base is None:
            problems.append(f"{where}: unknown metric {series!r}")
            continue
        allowed_labels |= DEFINED[base]
    for recorded in re.findall(r"\bpaperparser:[a-z0-9_:]+", expr):
        if recorded not in RECORDED:
            problems.append(f"{where}: unknown recording rule {recorded!r}")
    # Recording rules aggregate by these, so alerts may select/join on them.
    allowed_labels |= {"endpoint", "route"}
    # Only paperparser metrics are checked: up / process_* / ALERTS have labels we do not declare.
    if used or "paperparser:" in expr:
        for selector in re.findall(r"\{([^{}]*)\}", expr):
            for label in re.findall(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=~|!~|!=|=)", selector):
                if label not in allowed_labels and not re.search(r"\b(up|process_\w+|ALERTS)\{", expr):
                    problems.append(f"{where}: label {label!r} is not on any metric used here")
        for grouping in re.findall(r"\b(?:by|without|on|ignoring)\s*\(([^)]*)\)", expr):
            for label in [g.strip() for g in grouping.split(",") if g.strip()]:
                if label not in allowed_labels:
                    problems.append(f"{where}: grouping label {label!r} is not on any metric used here")
    return problems


def test_rules_exist():
    assert RULES, "no rules found under observability/prometheus/rules"
    assert len(ALERTS) >= 10


@pytest.mark.parametrize("filename,group,rule", RULES, ids=lambda v: v if isinstance(v, str) else None)
def test_every_rule_references_only_metrics_and_labels_the_code_defines(filename, group, rule):
    name = rule.get("alert") or rule.get("record")
    problems = _check_expr(rule["expr"], f"{filename}:{name}")
    assert not problems, "\n".join(problems)


def _slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")


def _runbook_anchors() -> set[str]:
    runbook = ROOT / "docs" / "runbooks" / "observability.md"
    if not runbook.exists():
        return set()
    return {_slug(m.group(1).strip()) for m in re.finditer(r"^#{2,4}\s+(.+)$", runbook.read_text(), re.M)}


@pytest.mark.parametrize("filename,group,rule", ALERTS, ids=[a[2]["alert"] for a in ALERTS])
def test_every_alert_is_actionable(filename, group, rule):
    assert rule["labels"]["severity"] in {"warning", "critical"}
    for key in ("summary", "description", "runbook_url"):
        assert rule["annotations"].get(key), f"{rule['alert']} has no {key}"
    path, _, anchor = rule["annotations"]["runbook_url"].partition("#")
    assert (ROOT / path).exists(), f"{rule['alert']}: {path} does not exist"
    assert anchor in _runbook_anchors(), f"{rule['alert']}: no '{anchor}' section in the runbook"


def test_alert_names_are_unique():
    names = [r["alert"] for _, _, r in ALERTS]
    assert len(names) == len(set(names))


# --------------------------------------------------------------------------- #
# Scrape config, Alertmanager, Tempo, Grafana provisioning
# --------------------------------------------------------------------------- #


def _yaml(*parts):
    return yaml.safe_load(OBS.joinpath(*parts).read_text())


def test_prometheus_scrapes_every_replica_of_api_and_worker():
    from app.config import settings

    config = _yaml("prometheus", "prometheus.yml")
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    for name, service, port in (("paperparser-api", "api", 8000), ("paperparser-worker", "worker", settings.metrics_port)):
        sd = jobs[name]["dns_sd_configs"][0]  # DNS returns every scaled replica, a static target only one
        assert sd["names"] == [service] and sd["type"] == "A" and sd["port"] == port
    assert config["alerting"]["alertmanagers"][0]["static_configs"][0]["targets"] == ["alertmanager:9093"]
    assert "/etc/prometheus/rules/*.yml" in config["rule_files"]


def test_alertmanager_routes_to_a_defined_receiver():
    config = _yaml("alertmanager", "alertmanager.yml")
    receivers = {r["name"] for r in config["receivers"]}
    assert config["route"]["receiver"] in receivers
    for route in config["route"].get("routes", []):
        assert route["receiver"] in receivers


def test_tempo_accepts_otlp_http_on_the_port_the_services_export_to():
    config = _yaml("tempo", "tempo.yaml")
    assert config["distributor"]["receivers"]["otlp"]["protocols"]["http"]["endpoint"].endswith(":4318")


def test_grafana_datasources_have_the_uids_the_dashboards_use():
    uids = {d["uid"] for d in _yaml("grafana", "provisioning", "datasources", "datasources.yml")["datasources"]}
    assert {"prometheus", "tempo", "alertmanager"} <= uids


# --------------------------------------------------------------------------- #
# docker-compose wiring
# --------------------------------------------------------------------------- #


def _compose():
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text())


@pytest.mark.parametrize("service", ["tempo", "prometheus", "alertmanager", "grafana"])
def test_monitoring_images_are_pinned_and_ui_ports_are_local_only(service):
    spec = _compose()["services"][service]
    tag = spec["image"].partition(":")[2]
    assert tag and tag != "latest", f"{service} must pin a version"
    for port in spec.get("ports", []):
        assert str(port).startswith("127.0.0.1:"), f"{service} exposes {port} beyond localhost"


def test_compose_mounts_match_the_config_paths_inside_the_files():
    compose = _compose()["services"]
    grafana_mounts = " ".join(compose["grafana"]["volumes"])
    provider = _yaml("grafana", "provisioning", "dashboards", "dashboards.yml")["providers"][0]["options"]["path"]
    assert f"/observability/grafana/dashboards:{provider}" in grafana_mounts.replace("./", "/")
    assert "/etc/grafana/provisioning" in grafana_mounts
    assert any("/etc/prometheus/rules" in v for v in compose["prometheus"]["volumes"])


@pytest.mark.parametrize("service,name", [("api", "paperparser-api"), ("worker", "paperparser-worker")])
def test_api_and_worker_export_traces_to_tempo(service, name):
    env = dict(e.split("=", 1) for e in _compose()["services"][service]["environment"] if "=" in e)
    assert env["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://tempo:4318"
    assert env["OTEL_SERVICE_NAME"] == name
    assert env["OTEL_ENABLED"].startswith("${OTEL_ENABLED")


# --------------------------------------------------------------------------- #
# Dashboards
# --------------------------------------------------------------------------- #

DASHBOARD_FILES = sorted((OBS / "grafana" / "dashboards").glob("*.json"))


def test_the_three_dashboards_exist():
    assert {p.stem for p in DASHBOARD_FILES} >= {"paperparser-api", "paperparser-rag", "paperparser-ingestion"}


@pytest.mark.parametrize("path", DASHBOARD_FILES, ids=lambda p: p.stem)
def test_dashboard_structure(path):
    dash = json.loads(path.read_text())
    assert dash["uid"] == path.stem and dash["title"]
    panels = dash["panels"]
    ids = [p["id"] for p in panels]
    assert len(ids) == len(set(ids)), "duplicate panel ids"

    boxes = []
    for panel in panels:
        pos = panel["gridPos"]
        assert 0 <= pos["x"] and pos["x"] + pos["w"] <= 24, f"{panel['title']} runs off the 24-column grid"
        boxes.append((pos["x"], pos["y"], pos["w"], pos["h"], panel["title"]))
    for i, (x1, y1, w1, h1, t1) in enumerate(boxes):
        for x2, y2, w2, h2, t2 in boxes[i + 1 :]:
            overlap = x1 < x2 + w2 and x2 < x1 + w1 and y1 < y2 + h2 and y2 < y1 + h1
            assert not overlap, f"panels overlap: {t1!r} / {t2!r}"

    variables = {v["name"] for v in dash["templating"]["list"]}
    for panel in panels:
        if panel["type"] == "row":
            continue
        assert panel["targets"], f"{panel['title']} has no query"
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == "prometheus"
            for var in re.findall(r"\$(\w+)", target["expr"]):
                assert var in variables or var.startswith("__"), f"{panel['title']}: undefined variable ${var}"


@pytest.mark.parametrize("path", DASHBOARD_FILES, ids=lambda p: p.stem)
def test_every_dashboard_query_uses_metrics_and_labels_the_code_defines(path):
    dash = json.loads(path.read_text())
    problems = []
    for panel in dash["panels"]:
        for target in panel.get("targets", []):
            problems += _check_expr(target["expr"], f"{path.stem}/{panel['title']}")
    assert not problems, "\n".join(problems)
