"""Build a static HTML dashboard from the real run artifacts.

No Node or build step: reads ``runs/*.json`` and writes ``runs/dashboard.html``.

    python3 -m evals.build_dashboard
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RUNS = Path("runs")


def load(name: str) -> dict[str, Any] | None:
    path = RUNS / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def table(headers: list[str], rows: list[list[Any]]) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{'' if c is None else c}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def card(title: str, body: str) -> str:
    return f'<section class="card"><h2>{title}</h2>{body}</section>'


def build() -> str:
    sections: list[str] = []

    layer1 = load("layer1_suite.json")
    if layer1:
        comp = layer1.get("compliantSummary", {})
        fals = layer1.get("falsification", {})
        rows = [[v, d.get("episodes"), d.get("passRate")] for v, d in
                (comp.get("byVertical") or {}).items()]
        body = (
            f"<p><b>{comp.get('passed')}</b> / <b>{comp.get('episodes')}</b> compliant · "
            f"<b>{fals.get('detected')}</b> / <b>{fals.get('injected')}</b> defects detected</p>"
            + table(["vertical", "episodes", "pass rate"], rows)
        )
        sections.append(card("Layer 1 — deterministic gate", body))

    arena = load("cross_family_arena.json")
    if arena:
        rows = [[m["modelId"].split("/")[-1], m.get("f1"), m.get("cohensKappa"),
                 m.get("flipRate"), m.get("parseErrors")] for m in arena.get("models", [])]
        body = f"<p>Fleiss' κ = <b>{arena.get('fleissKappa')}</b></p>"
        body += table(["model", "F1", "κ", "flip", "parse errors"], rows)
        sections.append(card("Layer 4 — judge arena", body))

    lora_files = sorted(RUNS.glob("eval_lora_*.json"))
    if lora_files:
        rows = []
        for path in lora_files:
            data = json.loads(path.read_text())
            for group, v in data.get("groups", {}).items():
                if v.get("total") and group in ("all", "safety", "payment"):
                    rows.append([data.get("name"), group, v["total"], v.get("actionAcc"),
                                 v.get("toolAcc"), v.get("argsAcc"), v.get("jsonAcc")])
        sections.append(card("Skill adapters — focused eval",
                             table(["adapter", "group", "n", "action", "tool", "args", "json"],
                                   rows)))

    compose = load("compose_loras.json")
    if compose:
        rows = []
        for mode, groups in (compose.get("modes") or {}).items():
            rows.append([mode, groups.get("all", {}).get("actionAcc"),
                         groups.get("safety", {}).get("actionAcc"),
                         groups.get("payment", {}).get("actionAcc"),
                         groups.get("other", {}).get("actionAcc")])
        sections.append(card("LoRA composition",
                             table(["mode", "all", "safety", "payment", "other"], rows)))

    for name, title in (("latent_probe.json", "Latent probe"),
                        ("streaming_probe.json", "Piggyback streaming probe"),
                        ("single_layer_probe.json", "Single-layer hook probe")):
        data = load(name)
        if not data:
            continue
        keys = [k for k in ("gpu", "probeAuroc", "p50PlainMs", "p50HookMs",
                            "p50HiddenMs", "overheadMs", "hookOverheadMs",
                            "allHiddenOverheadMs", "hiddenStatesAvailable")
                if k in data]
        body = table(["metric", "value"], [[k, data[k]] for k in keys])
        sections.append(card(title, body))

    vllm = load("vllm_multi_lora.json")
    if vllm:
        rows = [
            ["fixed", vllm["fixedAdapter"]["p50Ms"], vllm["fixedAdapter"]["p95Ms"]],
            ["alternating", vllm["alternatingAdapters"]["p50Ms"],
             vllm["alternatingAdapters"]["p95Ms"]],
        ]
        body = f"<p>Switch overhead: <b>{vllm.get('switchOverheadMs')} ms</b></p>"
        body += table(["mode", "p50 ms", "p95 ms"], rows)
        sections.append(card("vLLM multi-LoRA serving", body))

    skills = load("skill_compile_report.json")
    if skills:
        rows = [[r["vertical"], len(r["skills"]), r["totalTokens"],
                 r["installOverheadTokens"], r["prefixStable"], len(r["conflicts"])]
                for r in skills.get("rows", []) if len(r["skills"]) in (0, 7)]
        sections.append(card("Skill compiler",
                             table(["vertical", "skills", "tokens", "overhead", "stable",
                                    "conflicts"], rows)))

    if not sections:
        sections.append(card("No artifacts", "<p>Run the eval suite first.</p>"))

    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>FinVal Voice Skill Lab</title>
<style>
body{{font-family:ui-sans-serif,system-ui;background:#0b1020;color:#e8ecf8;margin:0;padding:32px}}
h1{{font-size:28px;margin:0 0 4px}}
.sub{{color:#8b96b3;margin-bottom:24px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px}}
.card{{background:#131a30;border:1px solid #223055;border-radius:14px;padding:18px}}
h2{{font-size:16px;margin:0 0 12px;color:#9fc2ff}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{text-align:left;padding:6px 8px;border-bottom:1px solid #223055}}
th{{color:#8b96b3;font-weight:600}}
b{{color:#7ef0c0}}
</style></head><body>
<h1>FinVal Voice Skill Lab</h1>
<div class="sub">Generated from real run artifacts · 7 universal skills × 7 domain overlays</div>
<div class="grid">{''.join(sections)}</div>
</body></html>"""


def main() -> None:
    RUNS.mkdir(exist_ok=True)
    out = RUNS / "dashboard.html"
    out.write_text(build())
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
