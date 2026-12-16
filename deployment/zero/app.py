"""Gradio entry point. No local database or model service required."""

import spaces
import gradio as gr

import models
from secure_rag.rag import pipeline, space
from secure_rag.security import scan

EXAMPLES = [
    "What happened in INC-1042?",
    "When did the gateway quarantine the message?",
    "Which exercise used 192.0.2.72?",
    "What happened to the lost device?",
    "What happened in INC-9999?",
]


def run_pipeline(question, device):
    trace = {}
    try:
        model_pair = models.gpu if device == "cuda" else models.for_device("cpu")
        result = pipeline.ask(None, "demo", question, trace=trace, search=space.search, models=model_pair)
    except space.RetrievalError:
        result = {"status": "retrieval_unavailable"}
    trace["compute"] = "Hugging Face CPU" if device == "cpu" else "Hugging Face ZeroGPU"
    return result, trace


@spaces.GPU(duration=20)
def infer(question):
    return run_pipeline(question, "cuda")


def ask(question):
    question = question.strip()
    if not question or len(question) > 800 or "\0" in question:
        return "Enter a question of 1 to 800 characters.", [], {}
    if scan(question):
        return "Question blocked by screening.", [], {"status": "blocked"}
    try:
        result, trace = infer(question)
    except Exception as gpu_error:
        # Allocation and quota failures can be raised outside the decorated function.
        print("GPU request failed:", type(gpu_error).__name__, flush=True)
        try:
            result, trace = run_pipeline(question, "cpu")
        except Exception as cpu_error:
            print("CPU request failed:", type(cpu_error).__name__, flush=True)
            return ("The hosted models could not complete this query. Please retry in a moment.",
                    [], {"status": "inference_unavailable"})
        trace["fallback"] = "GPU request could not complete"
    status = result["status"]
    trace["status"] = status
    if status != "answered":
        message = {"retrieval_unavailable": "Supabase retrieval is unavailable. Please try again shortly.",
                   "blocked": "Question blocked by screening.",
                   "no_evidence": "No matching evidence in the four synthetic incident records.",
                   "unsupported_output": "Answer withheld because the citation or safety checks failed."}
        return message[status], [], trace
    trace["answer_mode"] = result["answer_mode"]
    citations = [[c["source"], c["chunk"], c["evidence"]] for c in result["citations"]]
    return result["answer"], citations, trace


def metrics():
    try:
        run, when, n, original, paired = space.healthcare()
        tier = str(n)
        rows = []
        for name, counts, key in (("Rules", paired["audit"]["rules"][tier], "rules"),
                                  ("Rules + learned terms", paired["audit"]["tiers"][tier], "combined")):
            stats = paired["retrieval"]["tiers"][tier]["targeted"][key]["parallel"]
            rows.append([name, counts["tp"], counts["fp"], counts["tpr"], counts["f1"],
                         stats["bypassed_queries"], stats["exposed_queries"]])
        return f"Supabase run {run} · {n:,} chunks · {when:%Y-%m-%d}", rows
    except space.RetrievalError as exc:
        print("Metrics retrieval failed:", str(exc), flush=True)
        return f"Metrics retrieval failed: {exc}", []

    except (KeyError, ValueError, TypeError) as exc:
        print("Metrics parsing failed:", type(exc).__name__, flush=True)
        return f"Metrics parsing failed: {type(exc).__name__}", []


with gr.Blocks(title="Trace · Secure RAG") as app:
    gr.Markdown("# Trace · Secure RAG\nAsk a question about a synthetic incident and inspect its evidence.")
    with gr.Tab("Query inspector"):
        gr.Markdown("**BGE-M3** embeddings · **Supabase** hybrid retrieval · **Qwen3 0.6B** ranking and answers")
        q = gr.Textbox(label="Question", value=EXAMPLES[0], max_lines=3)
        button = gr.Button("Run query", variant="primary")
        gr.Markdown("Synthetic questions only. Hugging Face processes your question and Supabase receives search terms and an embedding. If the shared GPU is unavailable, this Space uses its CPU. CPU answers can take longer.")
        answer = gr.Textbox(label="Live answer", interactive=False, lines=2)
        sources = gr.Dataframe(headers=["Source", "Chunk", "Evidence"], datatype=["str", "number", "str"],
                               label="Citations", interactive=False)
        gr.Examples(examples=[[s] for s in EXAMPLES], inputs=q, cache_examples=False)
        with gr.Accordion("Pipeline trace · milliseconds", open=False):
            trace = gr.JSON(label="Live retrieval, screening, ranking and validation")
        gr.on(triggers=[button.click, q.submit], fn=ask, inputs=q, outputs=[answer, sources, trace],
              api_name="ask", concurrency_limit=1)
    with gr.Tab("Healthcare benchmark"):
        gr.Markdown("A separate offline detector comparison. The public question box searches synthetic incidents only.")
        refresh = gr.Button("Load latest Supabase results")
        summary = gr.Textbox(label="Snapshot", interactive=False)
        table = gr.Dataframe(headers=["Detector", "Detected", "False positives", "Recall", "F1",
                                     "Targeted bypasses", "Exposed queries"], interactive=False)
        refresh.click(
            metrics,
            outputs=[summary, table],
            api_name="metrics"
        )

    app.load(metrics, outputs=[summary, table])

app.queue(max_size=8).launch(show_error=False)