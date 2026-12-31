"""One opt-in chat-completions selection. The default CLI uses a loopback stub."""

import argparse
import json
import os
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from time import perf_counter
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from catalog import registry
from planner import Planner
from router import Router


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise ValueError("不跟随重定向")


def select(query, options, *, url, model, key="", rates=(0.0, 0.0)):
    parsed = urlsplit(url)
    local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("请只提供端点 URL，不要在 URL 中传递凭据")
    if parsed.scheme != "https" and not (local and parsed.scheme == "http" and not key):
        raise ValueError("仅本地无凭据测试允许 HTTP")
    if not options or not model:
        raise ValueError("模型和候选不能为空")
    payload = {
        "model": model,
        "max_tokens": 32,
        "messages": [
            {
                "role": "system",
                "content": "仅从候选中选择一个工具，只返回编号，无法判断返回 NONE。不执行操作。",
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"输入": query, "候选": [t.prompt for t in options]}, ensure_ascii=False
                ),
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = Request(url, headers=headers, data=json.dumps(payload).encode())
    client = build_opener(NoRedirect(), ProxyHandler({}) if local else ProxyHandler())
    start = perf_counter()
    with client.open(req, timeout=20) as resp:
        body = json.loads(resp.read(1024 * 1024))
    answer = body["choices"][0]["message"]["content"].strip()
    if answer not in {t.id for t in options} | {"NONE"}:
        raise ValueError("模型返回了候选集之外的编号")
    usage = body.get("usage") or {}
    inp, out = usage.get("prompt_tokens"), usage.get("completion_tokens")
    price = None
    if inp is not None and out is not None and rates != (0.0, 0.0):
        price = (inp * rates[0] + out * rates[1]) / 1e6
    return {
        "id": answer,
        "prompt_tokens": inp,
        "completion_tokens": out,
        "estimated_cost": price,
        "http_ms": round((perf_counter() - start) * 1000, 2),
    }


@contextmanager
def stub(reply):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if (
                self.path != "/v1/chat/completions"
                or "Authorization" in self.headers
                or not payload.get("messages")
            ):
                self.send_error(400)
                return
            data = json.dumps(
                {
                    "choices": [{"message": {"content": reply}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 3},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--live", action="store_true", help="向显式配置的外部端点发送一次合成请求")
    cli.add_argument("--input-rate", type=float, default=0.0)
    cli.add_argument("--output-rate", type=float, default=0.0)
    args = cli.parse_args()
    query = "查询订单"
    step = Planner(Router(registry(100)).fit(), 0.25).plan(query)[0]
    rates = (args.input_rate, args.output_rate)
    if args.live:
        result = select(
            query,
            step.pool,
            url=os.environ["ROUTELAB_CHAT_URL"],
            model=os.environ["ROUTELAB_MODEL"],
            key=os.environ["ROUTELAB_API_KEY"],
            rates=rates,
        )
    else:
        with stub(step.tool.id) as endpoint:
            result = select(query, step.pool, url=endpoint, model="loopback", rates=rates)
    print("live" if args.live else "mock (fixture usage)", result)
