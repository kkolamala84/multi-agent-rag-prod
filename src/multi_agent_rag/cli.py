"""CLI: marag ingest|ask|serve|mcp-server|eval"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="marag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ingest = sub.add_parser("ingest")
    p_ingest.add_argument("path")
    p_ingest.add_argument("--tenant", default="default")
    p_ask = sub.add_parser("ask")
    p_ask.add_argument("question")
    p_ask.add_argument("--tenant", default="default")
    p_ask.add_argument("--user", default="anonymous")
    p_ask.add_argument("--corpus", default="data/docs")
    sub.add_parser("serve")
    sub.add_parser("seed")
    sub.add_parser("mcp-server")
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--gate", default="evals/gate.json")
    p_eval.add_argument("--out", default="results")
    p_traces = sub.add_parser("traces", help="summarize a local traces.jsonl")
    p_traces.add_argument("path")
    args = parser.parse_args()

    if args.cmd == "traces":
        from collections import Counter
        names, traces = Counter(), set()
        for line in Path(args.path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                names[row.get("name", "?")] += 1
                traces.add(row.get("trace_id"))
        print(json.dumps({"spans": sum(names.values()), "traces": len(traces),
                          "span_names": dict(names.most_common())}, indent=2))
        return
    from .config import load_settings
    from .service import RAGService

    if args.cmd == "eval":
        from evals.runner import main as eval_main
        raise SystemExit(eval_main(["--gate", args.gate, "--out", args.out]))
    if args.cmd == "mcp-server":
        from .mcp_server import main as mcp_main
        mcp_main()
        return
    settings = load_settings()
    svc = RAGService(settings)
    if args.cmd == "seed":
        from .seed import seed_demo
        print(json.dumps(seed_demo(svc), indent=2))
    elif args.cmd == "ingest":
        print(json.dumps(svc.ingest_dir(args.path, args.tenant), indent=2))
    elif args.cmd == "ask":
        if os.path.isdir(args.corpus):
            svc.ingest_dir(args.corpus, args.tenant)
        result = svc.ask(args.question, tenant_id=args.tenant, user_id=args.user)
        print(result["answer"])
        print(json.dumps({k: result[k] for k in
                          ("citations", "abstained", "safety_action", "intent",
                           "sub_queries", "thread_id", "trace_id", "latency_ms")}, indent=2))
    elif args.cmd == "serve":
        import uvicorn

        from .api import create_app
        uvicorn.run(create_app(settings, svc), host="0.0.0.0",  # noqa: S104
                    port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
