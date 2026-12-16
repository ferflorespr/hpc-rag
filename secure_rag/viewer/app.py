"""Streamlit view. Run from the repository root with make viewer."""
from http.client import HTTPException
from pathlib import Path

import psycopg
import streamlit as st

from secure_rag.controllers import inspector
from secure_rag.viewer import panels


def choose(name):
    st.session_state.example = name
    st.session_state.question = inspector.examples()[name]["question"]
    reset()


def reset():
    st.session_state.pop("live", None)
    st.session_state.pop("error", None)


def run(question, backend, password):
    reset()
    if not question.strip():
        st.session_state.error = "Enter a question first."
        return
    if backend == "Supabase" and not password:
        st.session_state.error = "Enter the database password to run a Supabase query."
        return
    progress = st.empty()
    try:
        progress.info("Connecting to the database…")
        st.session_state.live = inspector.inspect(
            question, backend, password, lambda msg: progress.info(msg + "…"))
    except psycopg.Error:
        st.session_state.error = (
            "Could not query Supabase. Check the connection, password and demo schema."
            if backend == "Supabase" else
            "Local database unavailable. Run ./local-stack start and check the demo index.")
    except FileNotFoundError:
        st.session_state.error = "Run python main.py supabase configure to set up the connection."
    except (OSError, RuntimeError, HTTPException, ValueError, KeyError):
        st.session_state.error = "Check the local models and connection settings. Run ./local-stack start to restart Ollama."
    finally:
        progress.empty()


def query_view():
    examples = inspector.examples()
    state = st.session_state
    if "example" not in state:
        choose(next(iter(examples)))
    if "question" not in state:
        state.question = state.get("live", examples[state.example])["question"]

    with st.container(horizontal=True, vertical_alignment="center", key="heading"):
        st.html('<h1 class="heading">Query inspector</h1>')
        backend = st.selectbox("Database", ["Local PostgreSQL", "Supabase"],
                               key="db", label_visibility="collapsed", width=218,
                               icon=":material/database:", on_change=reset)
    cloud = backend == "Supabase"
    with st.container(key="query"):
        if cloud:
            st.caption("Synthetic questions only. Search terms and query embeddings go to Supabase, even if screening blocks the question.")
        with st.form("ask", border=False):
            password = ""
            if cloud:
                password = st.text_input("Supabase database password", type="password",
                                         key=f"secret_{state.get('epoch', 0)}", autocomplete="off")
            with st.container(horizontal=True, vertical_alignment="center", key="search"):
                question = st.text_input("Question", key="question", label_visibility="collapsed",
                                         icon=":material/search:", placeholder="Ask about an incident or indicator")
                submitted = st.form_submit_button("Run query", type="primary", icon=":material/play_arrow:")
        with st.container(horizontal=True, vertical_alignment="center", key="examples"):
            st.html('<span class="try">Examples</span>', width="content")
            for name in examples:
                st.button(name, key="ex_" + name, on_click=choose, args=(name,),
                          help="Load a recorded local example")
    if submitted:
        if len(question) > 800:
            reset()
            state.error = "Keep questions under 801 characters."
        else:
            run(question, backend, password)
        if cloud:
            state.epoch = state.get("epoch", 0) + 1
            st.rerun()
    if state.get("error"):
        st.error(state.error)
        return
    live = state.get("live")
    item = live or examples[state.example]
    st.html(panels.result(item, recorded=not live))
    with st.expander("View run data"):
        st.json(item)


def main():
    st.set_page_config(page_title="Trace · Secure RAG", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    with st.container(horizontal=True, key="nav", vertical_alignment="center"):
        st.html(panels.brand())
        page = st.segmented_control("Workspace", ["Inspector", "Benchmarks"],
                                    key="page", required=True, default="Inspector",
                                    label_visibility="collapsed")
    if page == "Benchmarks":
        st.html('<h1 class="heading">Benchmarks</h1>')
        st.html(panels.incident_panel(inspector.examples()))
        st.html(panels.benchmark_panel(inspector.benchmarks()))
    else:
        query_view()


if __name__ == "__main__":
    main()
