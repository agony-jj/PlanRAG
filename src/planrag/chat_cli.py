"""Manual text chat / online smoke test. Running this module calls paid APIs."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from planrag.config import MissingAPIKeyError, Settings
from planrag.services.deepseek_chat import ChatError, DeepSeekChatClient


def smoke_test(client):
    """Three requests: single-turn JSON, session memory, follow-up recall."""
    single = client.complete([{"role": "user", "content": '只输出 JSON 对象：{"answer": 2}，不要其他文字。'}], json_mode=True)
    single_ok = json.loads(single.content) == {"answer": 2}
    marker = uuid4().hex[:8]
    session = client.new_session("你是接口验收助手。每轮只输出用户要求的 JSON 对象。")
    first = session.send(f'记住本会话的测试标识 {marker}。只输出 JSON 对象，字段 marker 为该标识。', json_mode=True)
    first_ok = json.loads(first.content) == {"marker": marker}
    second = session.send('刚才记住的测试标识是什么？只输出 JSON 对象，字段 marker 为该标识。', json_mode=True)
    recall_ok = json.loads(second.content) == {"marker": marker}
    results = [single, first, second]
    return {"successful": single_ok and first_ok and recall_ok,
            "checks": {"single_turn_json": single_ok, "first_turn": first_ok, "multi_turn_recall": recall_ok},
            "reasoning_present": [bool(r.reasoning_content) for r in results],
            "note": "Thinking enabled is explicitly sent; reasoning_present is an observation, not proof of reasoning quality."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Run three real API requests")
    parser.add_argument("--report", type=Path, default=Path("reports/deepseek-chat-live.json"))
    args = parser.parse_args(argv)
    # Interactive/manual acceptance defaults to no automatic network retries.
    client = DeepSeekChatClient(Settings(deepseek_max_retries=0))
    summary = {"successful": False}
    exit_code = 0
    try:
        if args.smoke_test:
            print("Running three DeepSeek API requests (thinking enabled, high).", flush=True)
            summary = smoke_test(client)
            exit_code = 0 if summary["successful"] else 1
        else:
            session = client.new_session("你是教学资源助手，请使用中文回答。")
            print("DeepSeek chat: /exit exits, /clear resets history. Thinking enabled (high).")
            while True:
                text = input("You> ").strip()
                if text == "/exit":
                    break
                if text == "/clear":
                    session.clear()
                    print("History cleared.")
                elif text:
                    try:
                        result = session.send(text)
                        print("Assistant>", result.content)
                        print("Usage>", result.call.usage.model_dump_json())
                    except ChatError as exc:
                        print(str(exc))
    except (ChatError, MissingAPIKeyError) as exc:
        summary = {"successful": False, "error": str(exc)}
        print(str(exc))
        exit_code = 1
    except (ValueError, EOFError, KeyboardInterrupt):
        summary = {"successful": False, "error": "output_validation_failed_or_interrupted"}
        exit_code = 1
    finally:
        if args.smoke_test:
            summary["calls"] = [call.model_dump(mode="json") for call in client.calls]
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"successful": summary["successful"], "calls": len(client.calls),
                              "report": str(args.report)}, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
