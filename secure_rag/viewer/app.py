"""Streamlit view. Run from the repository root with make viewer."""
from http.client import HTTPException
from pathlib import Path

import psycopg
import streamlit as st

from secure_rag.controllers import inspector
from secure_rag.rag import space
from secure_rag.viewer import health, panels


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
    if not space.hosted() and backend == "Supabase" and not password and not inspector.has_database_password():
        st.session_state.error = "Enter the database password to run a Supabase query."
        return
    progress = st.empty()
    try:
        progress.info("Connecting to the database…")
        st.session_state.live = inspector.inspect(
            question, backend, password, lambda msg: progress.info(msg + "…"))
    except space.RetrievalError:
        st.session_state.error = "The demo evidence service is unavailable. Please try again shortly."
    except TimeoutError:
        st.session_state.error = "The model is busy. Please try again in a moment."
    except psycopg.Error:
        st.session_state.error = (
            "Could not query Supabase. Check the connection, password and demo schema."
            if backend == "Supabase" else
            "Local database unavailable. Run ./local-stack start and check the demo index.")
    except FileNotFoundError:
        st.session_state.error = "Run python main.py supabase configure to set up the connection."
    except (OSError, RuntimeError, HTTPException, ValueError, KeyError):
        st.session_state.error = (
            "The hosted model could not finish this query. Try again after the Space warms up."
            if space.hosted() else
            "Check the local models and connection settings. Run ./local-stack start to restart Ollama."
        )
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
        if space.hosted():
            backend = "Supabase"
            st.caption("Qwen3 0.6B · BGE-M3 · Supabase")
        else:
            backend = st.selectbox("Database", ["Local PostgreSQL", "Supabase"],
                                   index=1 if inspector.has_database_password() else 0,
                                   key="db", label_visibility="collapsed", width=218,
                                   icon=":material/database:", on_change=reset)
    cloud = backend == "Supabase"
    with st.container(key="query"):
        if space.hosted():
            st.caption("Ask about the synthetic invoice incident, lost device, mail gateway or exercise indicator. "
                       "Questions are processed on Hugging Face. Search terms and embeddings go to Supabase. "
                       "Keep private data out of this public demo.")
        elif cloud:
            st.caption("Synthetic questions only. Search terms and query embeddings go to Supabase, even if screening blocks the question.")
        with st.form("ask", border=False):
            password = ""
            if cloud and not space.hosted() and not inspector.has_database_password():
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
                          help="Fill in a question, then select Run query" if space.hosted() else "Load a recorded local example")
    if submitted:
        if len(question) > 800:
            reset()
            state.error = "Keep questions under 801 characters."
        else:
            run(question, backend, password)
        if cloud and not space.hosted():
            state.epoch = state.get("epoch", 0) + 1
            st.rerun()
    if state.get("error"):
        st.error(state.error)
        return
    live = state.get("live")
    if space.hosted() and not live:
        st.info("Select Run query for a live answer with evidence. The first request can take longer while the models load.")
        return
    item = live or examples[state.example]
    st.html(panels.result(item, recorded=not live))
    with st.expander("View run data"):
        st.json(item)


def main():
    st.set_page_config(page_title="Trace · Secure RAG", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    with st.container(horizontal=True, key="nav", vertical_alignment="center"):
        st.html(panels.brand())
        page = st.segmented_control("Workspace", ["Inspector", "Benchmarks", "Healthcare"],
                                    key="page", required=True, default="Inspector",
                                    label_visibility="collapsed")
    if page == "Healthcare":
        health.show()
    elif page == "Benchmarks":
        st.html('<h1 class="heading">Benchmarks</h1>')
        st.html(panels.incident_panel(inspector.examples()))
        st.html(panels.benchmark_panel(inspector.benchmarks()))
    else:
        query_view()


if __name__ == "__main__":
    main()
