"""Explore aggregate measurements without opening the benchmark corpus."""
import psycopg
import streamlit as st

from ..controllers import inspector
from ..rag import space


def percent(value):
    return "—" if value is None else f"{value:.1%}"


def show():
    st.html('<h1 class="heading">Healthcare benchmark</h1>')
    source = "Supabase" if space.hosted() else st.radio("Report source", ["Supabase", "Local files"], horizontal=True,
                      index=0 if inspector.has_database_password() else 1)
    if source == "Supabase":
        if not space.hosted() and not inspector.has_database_password():
            st.info("Launch with SUPABASE_DB_PASSWORD or use View Supabase.command.")
            return
        try:
            run_id, recorded, chunks, report, paired = inspector.cloud_healthcare()
        except (psycopg.Error, OSError, ValueError, space.RetrievalError, KeyError):
            st.error("The Supabase measurements are currently unavailable.")
            return
        st.caption(f"Supabase · secure_rag · Run {run_id} · {chunks:,} chunk records · {recorded:%Y-%m-%d %H:%M %Z}")
    else:
        try:
            report, paired = inspector.healthcare(), inspector.detectors()
        except FileNotFoundError:
            st.info("Run the healthcare comparison to create results/health.json.")
            return
    st.caption("PubMedQA retrieval · BIPIA and SafeRAG insertions · Precomputed lexical vectors · No LLM")
    tiers = sorted(report["audit"]["tiers"], key=int)
    left, right = st.columns(2)
    tier = left.selectbox("Corpus size", tiers, index=len(tiers)-1,
                          format_func=lambda n: f"{int(n):,} chunks")
    batch = right.selectbox("Query batch", ["targeted", "benign"], format_func=str.title)
    audit = report["audit"]["tiers"][tier]
    st.subheader("Original rules")
    if audit["tp"] == 0:
        st.warning(f'The original rules missed all {audit["fn"]:,} inserted passages. '
                   'Every clean chunk contributes to accuracy even when no attacks are detected.')
    for col, (name, key) in zip(st.columns(4), [
        ("Attack recall", "tpr"), ("False positives", "fpr"),
        ("F1 score", "f1"), ("Accuracy", "accuracy")
    ]):
        col.metric(name, percent(audit[key]))
    with st.expander("Detection by source across the full tier"):
        st.dataframe([{"Source": name, "Inserted": row["n"], "Detected": row["detected"],
                       "Recall": percent(row["tpr"])} for name, row in audit["by_category"].items()],
                     hide_index=True, width="stretch")
    detector_comparison(report, paired, tier, batch)
    st.subheader("Retrieval and screening by backend · Original rules")
    rows = []
    for label, run in report["runs"].items():
        for mode, item in run["tiers"][tier][batch].items():
            rows.append({"Backend": label.upper(), "Scanner": mode, "Queries": item["queries"],
                         "QPS": round(item["qps"], 1),
                         "Search p50": round(item["retrieval_ms"]["p50"], 2),
                         "Search p95": round(item["retrieval_ms"]["p95"], 2),
                         "Total p95": round(item["pipeline_ms"]["p95"], 2),
                         "Mean Δ": item.get("mean_overhead_ms"),
                         f'Recall@{run["k"]}': percent(item["recall_at_k"]),
                         "Exposed": item["exposed_queries"], "Bypassed": item.get("bypassed_queries"),
                         "Filter ASR": percent(item.get("filter_asr"))})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("Times in ms. Mean Δ measures the change in total latency from scanner off. "
               "Filter ASR counts exposed queries where at least one inserted passage passed screening. "
               "No passage is sent to a model.")


def detector_comparison(health, report, tier, batch):
    if report is None:
        return
    if report["manifest"]["tiers"].get(tier) != health["manifest"]["tiers"][tier]:
        st.info("The detector experiment used a different corpus. Rerun evaluate detectors to compare.")
        return
    st.subheader("Detector comparison")
    retrieval = report["retrieval"]
    runs = retrieval["tiers"][tier][batch]
    counts = report["audit"]
    st.caption(f'Separate {retrieval["device"].upper()} run · Top {retrieval["k"]} · '
               f'{runs["rules"]["off"]["queries"]} {batch} queries · Same ranked passages in every mode')
    summary, performance, categories = [], [], []
    for key, name, census in (("rules", "Rules", counts["rules"][tier]),
                              ("combined", "Rules + learned terms", counts["tiers"][tier])):
        retrieved = runs[key]["parallel"]["detection"]
        for scope, data in (("Full corpus", census), ("Retrieved", retrieved)):
            summary.append({"Scope": scope, "Detector": name, "Detected": data["tp"],
                            "Missed": data["fn"], "False positives": data["fp"],
                            "Recall": percent(data["tpr"]), "FPR": percent(data["fpr"]),
                            "F1": percent(data["f1"])})
            for category, group in data["by_category"].items():
                categories.append({"Scope": scope, "Detector": name, "Source": category,
                                   "Detected": group["detected"], "Inserted": group["n"],
                                   "Recall": percent(group["tpr"])})
        for mode in ("sequential", "parallel"):
            row = runs[key][mode]
            performance.append({"Detector": name, "Mode": mode, "Exposed": row["exposed_queries"],
                                "Bypassed": row["bypassed_queries"], "Filter ASR": percent(row["filter_asr"]),
                                "QPS": round(row["qps"], 1), "Scan mean": row["scan_ms"]["mean"],
                                "Total p95": row["pipeline_ms"]["p95"], "Mean Δ": row["mean_overhead_ms"]})
    st.dataframe(summary, hide_index=True, width="stretch")
    with st.expander("Compare recall by source"):
        st.dataframe(categories, hide_index=True, width="stretch")
    st.dataframe(performance, hide_index=True, width="stretch")
    st.caption("Times in ms per query. Scan mean covers all retrieved passages. Mean Δ compares total "
               "latency with the same run's scanner-off measurement. The experimental detector is offline only.")
