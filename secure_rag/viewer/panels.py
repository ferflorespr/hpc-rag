"""Presentation-only components. Escape every string supplied by records or models."""
from html import escape
from urllib.parse import quote


ICONS = {
    "spark": '<path d="m10 3 2.5 7L19 12l-6.5 2.5L10 21l-2.5-6.5L1 12l6.5-2zM19 2v6m-3-3h6"/>',
    "book": '<path d="M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5q-5-2-10 1v14"/>',
    "trace": '<path d="M2 12h5l3-9 4 18 3-9h5"/>',
    "embed": '<path d="m12 2 9 5v10l-9 5-9-5V7zM3 7l9 5 9-5M12 12v10m-4-17 9 5"/>',
    "search": '<circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/>',
    "shield": '<path d="m12 2 8 3v6c0 5-4 9-8 11-4-2-8-6-8-11V5zM8 12l3 3 5-6"/>',
    "sort": '<path d="M3 5h12M3 11h9M3 17h5M18 8v13m-4-4 4 4 4-4"/>',
    "time": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "table": '<rect x="2" y="4" width="20" height="16" rx="3"/><path d="M2 10h20M9 10v10M2 15h20"/>',
    "layers": '<path d="m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5"/>',
}


def icon(name):
    # Streamlit strips inline svg elements. A CSS mask uses only local, static paths.
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="black" stroke-width="1.8" stroke-linecap="round" '
           f'stroke-linejoin="round">{ICONS[name]}</svg>')
    return (f'<i class="symbol" aria-hidden="true" '
            f'style="mask-image:url(data:image/svg+xml,{quote(svg, safe="")})"></i>')


def brand():
    return f'<div class="brand"><span>{icon("layers")}</span>Trace <small>Secure RAG</small></div>'


def duration(ms):
    if ms is None:
        return "Skipped"
    if ms >= 1000:
        return f"{ms/1000:.2f} s"
    return f"{ms:.2f} ms" if ms < 10 else f"{ms:.0f} ms"


def response(run):
    refs = run.get("citations", [])
    status = run["status"]
    if status == "answered":
        heading = "Model answer" if run["answer_mode"] == "generated" else "Direct quote"
        message = escape(run["answer"])
    elif status == "blocked":
        heading = "Query blocked"
        message = "Screening flagged " + " and ".join(
            escape(label.replace("_", " ")) for label in run["query_flags"]
        ) + ". No passages were passed to Qwen3."
    elif status == "no_evidence":
        heading = "No matching evidence"
        message = "No screened records were selected. Try a different incident ID or question."
    else:
        heading = "Answer withheld"
        message = "The output failed the citation, identifier or safety checks."
    sources = ""
    for i, ref in enumerate(refs, 1):
        kind, sep, text = ref["evidence"].partition(" | ")
        label = kind.upper() if sep and kind in {"ioc", "report", "log"} else "RECORD"
        sources += f"""<div class="ref"><div class="refhead"><b>{i}</b>
            <strong>{escape(ref['source'])}</strong><small>{label}</small>
            <span>Chunk {ref['chunk']}</span></div>
            <div>{escape(text if sep else kind)}</div></div>"""
    if not sources:
        sources = '<div class="empty">No sources cited in this run.</div>'
    model = "Qwen3 · 0.6B" if run["trace"].get("generated") else "No generation"
    return f"""<section class="panel response"><div class="answer">
        <div class="sectiontitle">{icon('spark')}{heading}<span class="model">{model}</span></div>
        <div class="prose">{message}</div></div>
        <div class="sources"><div class="sectiontitle">{icon('book')}Sources
        <small>{len(refs)}</small></div>{sources}</div></section>"""


def timeline(run):
    t = run["trace"]
    blocked = run["status"] == "blocked"
    screen = "Blocked by query rules" if blocked else (
        f'{t["eligible"]} eligible · {t["excluded"]} flagged')
    stages = [
        ("embed", "Embedding", "BGE-M3 · 1,024 dimensions", "embedding_ms"),
        ("search", "Hybrid retrieval", f'{t["retrieved"]} candidates · pgvector + text', "search_ms"),
        ("shield", "Security & filtering", screen, "screen_ms"),
        ("sort", "Reranking", f'Qwen3 · {t.get("ranked", 0)} selected', "rerank_ms"),
        ("spark", "Generation" if t.get("generated") else "Answer",
         "Qwen3 · citation check" if t.get("generated") else "Exact match · quote", "answer_ms"),
    ]
    rows = ""
    bars = ""
    for name, title, detail, key in stages:
        ms = t.get(key)
        if ms is None:
            detail = "No model call"
        else:
            portion = 100 * ms / max(t["total_ms"], 0.01)
            bars += f'<i class="tone-{name}" style="flex:{portion:.3f}" title="{title} · {duration(ms)}"></i>'
        tone = 'skip' if ms is None else 'stop' if blocked and key == 'screen_ms' else name
        rows += f"""<div class="step tone-{tone}"><div class="node">{icon(name)}</div>
            <div><strong>{title}</strong><div>{detail}</div></div>
            <span>{duration(ms)}</span></div>"""
    return f"""<section class="panel timeline"><div class="sectiontitle">
        {icon('trace')}Pipeline trace<span class="total">{icon('time')}{duration(t['total_ms'])}</span>
        </div><div class="bar">{bars}</div><div class="steps">{rows}</div>
        <div class="note">Query screening runs alongside retrieval.</div></section>"""


def rankings(trace):
    rows = ""
    for item in trace["candidates"]:
        score = item["score"]
        width = min(100, score * 3050)  # Maximum RRF score is 2 / (60 + 1).
        tag = "good" if item["decision"] == "Cited" else ""
        rows += f"""<tr><td><strong>{escape(item['source'])}</strong> <small>#{item['chunk']}</small></td>
            <td>{item['dense'] or '—'}</td><td>{item['lexical'] or '—'}</td>
            <td><div class="score"><i><b style="width:{width:.2f}%"></b></i>{score:.4f}</div></td>
            <td>{item['rank'] or '—'}</td><td><span class="pill {tag}">{item['decision']}</span></td></tr>"""
    if not rows:
        return ""
    return f"""<section class="panel ranks"><div class="sectiontitle">{icon('table')}Retrieval details
        <small>{len(trace['candidates'])}</small></div><div class="scroll"><table>
        <thead><tr><th>Source</th><th>Vector rank</th><th>Text rank</th>
        <th>Fusion score</th><th>Context rank</th><th>Decision</th></tr></thead>
        <tbody>{rows}</tbody></table></div>
        <div class="note">Reciprocal rank fusion combines vector and text positions.
        Higher scores rank first. Flagged records are hidden.</div></section>"""


def result(run, recorded):
    state = "Recorded example" if recorded else "Live result"
    badge = "stop" if run["status"] == "blocked" else "good"
    security = "Query blocked" if badge == "stop" else "Query passed"
    return f"""<div class="result">
        <div class="runline"><span class="pill">{icon('time') if recorded else icon('trace')}{state}</span>
        <span class="origin">{escape(run['backend'])}</span>
        <span class="run-question">{escape(run['question'])}</span>
        <span class="pill {badge}">{icon("shield")}{security}</span></div>
        <div class="duo">{response(run)}{timeline(run)}</div>
        {rankings(run['trace'])}</div>"""


def benchmark_panel(runs):
    peak = max(row["queries_per_second"] for row in runs.values()) or 1
    rows = ""
    for label, data in runs.items():
        qps = data["queries_per_second"]
        detection = data["query_detection"]
        recall = "—" if detection["recall"] is None else f'{detection["recall"]:.1%}'
        rows += f"""<tr><td><strong>{escape(label)}</strong></td><td><div class="score">
          <i><b style="width:{100*qps/peak:.2f}%"></b></i>{qps:.1f}</div></td>
          <td>{data['retrieval_ms']['p50']:.2f} ms</td><td>{data['end_to_end_ms']['p95']:.2f} ms</td>
          <td>{recall}</td><td>{detection['fn']}</td></tr>"""
    sample = next(iter(runs.values()))
    return f"""<section class="panel ranks"><div class="sectiontitle">{icon('trace')}HPC comparison
        <small>Saved results</small></div><div class="note">
        {sample['chunks']:,} chunks · {sample['queries']} queries per run · Extractive answers</div>
        <div class="scroll"><table><thead><tr><th>Strategy</th><th>Queries / sec</th>
        <th>Search p50</th><th>Total p95</th><th>Attack recall</th><th>Misses</th>
        </tr></thead><tbody>{rows}</tbody></table></div>
        <div class="note">The HPC benchmark uses hashed embeddings and synthetic policies.
        Timings exclude Ollama and PostgreSQL.</div></section>"""


def incident_panel(examples):
    traces = [run["trace"] for run in examples.values()]
    peak = max(t["total_ms"] for t in traces) or 1
    rows = ""
    for (label, run), t in zip(examples.items(), traces):
        bars = ""
        for tone, key in (("embed", "embedding"), ("search", "search"), ("shield", "screen"),
                          ("sort", "rerank"), ("spark", "answer")):
            value = t.get(key + "_ms")
            if value is not None:
                bars += f'<i class="tone-{tone}" style="flex:{value}" title="{key} · {duration(value)}"></i>'
        outcome = run.get("answer_mode", run["status"]).replace("_", " ").capitalize()
        rows += f"""<tr><td><strong>{escape(label)}</strong></td>
            <td><div class="bar" style="width:{100*t['total_ms']/peak:.3f}%">{bars}</div></td>
            <td>{duration(t['total_ms'])}</td><td>{duration(t.get('rerank_ms'))}</td>
            <td>{duration(t.get('answer_ms'))}</td><td>{escape(outcome)}</td></tr>"""
    return f"""<section class="panel ranks"><div class="sectiontitle">{icon("layers")}Incident queries
        <small>Recorded locally</small></div><div class="note">
        BGE-M3 · PostgreSQL · Qwen3 0.6B. Each bar represents a single request.</div>
        <div class="scroll"><table><thead><tr><th>Example</th><th style="width:30%;min-width:190px">Stage times</th>
        <th>Total</th><th>Rerank</th><th>Answer</th><th>Outcome</th></tr></thead>
        <tbody>{rows}</tbody></table></div><div class="legend">
        <span class="tone-embed">Embedding</span><span class="tone-search">Retrieval</span>
        <span class="tone-shield">Screening</span><span class="tone-sort">Reranking</span>
        <span class="tone-spark">Answer</span></div></section>"""
