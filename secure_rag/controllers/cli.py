"""Incident pipeline commands for local PostgreSQL and Supabase."""
import argparse
from getpass import getpass
import json
from pathlib import Path
import re
import sys

from ..llm import ollama
from ..rag import postgres, supabase
from ..rag.pipeline import ask
from ..rag.benchmark import benchmark


def local_main(argv):
    parser = argparse.ArgumentParser(prog="python main.py local", description="Local incident search using PostgreSQL and Ollama.")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("benchmark", help="evaluate the synthetic incidents and roll back the import")
    build = sub.add_parser("index", help="replace one collection with a JSONL snapshot")
    build.add_argument("--input", type=Path)
    query = sub.add_parser("ask", help="read the question from stdin or --query")
    query.add_argument("--query")
    for command in (build, query):
        command.add_argument("--collection", default="demo")
    args = parser.parse_args(argv)
    if args.action == "benchmark":
        args.collection = "benchmark"
    elif args.collection == "benchmark" or not re.fullmatch(r"[a-z0-9_-]{1,40}", args.collection):
        parser.error("Expected a short lowercase collection name")
    if args.action == "index" and (args.input is None) != (args.collection == "demo"):
        parser.error("Use both --input and a non-demo --collection for custom data")
    try:
        import psycopg
    except ImportError:
        parser.error("Install requirements-local.txt")
    try:
        with postgres.connect() as db:
            if args.action == "benchmark":
                result = benchmark(db)
            elif args.action == "index":
                with (args.input or postgres.DEMO).open(encoding="utf-8") as lines:
                    result = postgres.index(db, args.collection, lines)
            else:
                question = args.query if args.query is not None else sys.stdin.read(801)
                result = ask(db, args.collection, question)
    except psycopg.Error:
        parser.error("Database operation failed. Check ./local-stack start and index the collection.")
    except (OSError, RuntimeError, KeyError, json.JSONDecodeError):
        parser.error("Check input file and local models. Run ./local-stack setup for first use.")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"collection": args.collection, "embedding": ollama.EMBED,
                      "reranker": ollama.QWEN, "generator": ollama.QWEN, **result},
                     ensure_ascii=False, indent=2))


def supabase_main(argv):
    parser = argparse.ArgumentParser(prog="python main.py supabase", description="Supabase synthetic incident demo.")
    sub = parser.add_subparsers(dest="action", required=True)
    config = sub.add_parser("configure", help="prepare a password-free DataGrip profile")
    config.add_argument("--ref")
    config.add_argument("--host")
    sub.add_parser("check", help="verify the demo rows and dimensions without writing")
    sub.add_parser("setup", help="create schema and seed only the screened synthetic data")
    ask = sub.add_parser("ask", help="send search terms and embedding to Supabase")
    ask.add_argument("--query", required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "configure":
            ref = args.ref or input("Project reference or Session pooler user: ").strip()
            host = args.host or input("Direct or Session pooler host: ").strip()
            print(json.dumps(supabase.configure(ref, host), indent=2))
            return
        params = supabase.connection_params()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    import psycopg

    try:
        password = supabase.database_password() or getpass("Supabase database password: ")
        with supabase.connect(password, params) as db:
            if args.action == "setup":
                result = {"sources": supabase.initialize(db)}
            else:
                supabase.read_only(db)
                result = supabase.check(db) if args.action == "check" else ask(db, "demo", args.query)
    except psycopg.Error as exc:
        parser.error(f"Supabase {type(exc).__name__}. Check the host, network, password and schema.")
    except (OSError, RuntimeError, ValueError):
        parser.error("Check the question and local Ollama service")
    print(json.dumps(result, indent=2))
