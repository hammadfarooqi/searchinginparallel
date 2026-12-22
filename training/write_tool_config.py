import argparse
import json

from agent.prompt import TOOLS


def tool_config(base_url: str) -> dict:
    return {"tools": [{"class_name": "tools.verl_tools.RetrievalTool",
                       "config": {"type": "native", "base_url": base_url, "timeout": 180,
                                  "retries": 1, "max_connections": 64},
                       "tool_schema": schema} for schema in TOOLS]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.out, "w") as f:
        json.dump(tool_config(f"http://127.0.0.1:{args.port}"), f, indent=2)
