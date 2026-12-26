#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mock_ollama.py —— 用于自测的本地 Ollama 模拟服务。

在没有安装 Ollama 的机器上验证 md_notes_ai.py 的完整流程：
- POST /api/generate  模拟模型生成
- 所有收到的请求都会记录到 mock_ollama.log，便于断言"是否调用了模型"

模拟规则（确定性，保证"删索引重跑结果一致"可验证）：
- 摘要请求（提示词含"一句话"）  -> 取笔记标题生成"本文介绍了<标题>的核心要点"
- 关键词请求（提示词含"关键词"）-> 从提示词中抽取中文词片段作为关键词
- 问答请求（提示词含"只能使用"）-> 只依据材料中是否出现问题关键词作答：
    出现 -> 用材料第一句话复述（模拟"只依据材料"）
    未出现 -> 回复"笔记中没有相关内容"（模拟不编造）
"""

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

LOG_FILE = "mock_ollama.log"


def mock_generate(prompt: str) -> str:
    if "只能使用" in prompt:
        # 问答阶段：从【问题】里取词，看材料里是否真的有。
        # 注意：提示词前言中也出现过"【问题】"字样（"【问题】可能是一个完整的问题……"），
        # 因此必须取【最后一次】匹配——真正的问题行位于提示词末段。
        qms = re.findall(r"【问题】(.+?)\n", prompt)
        query = qms[-1].strip() if qms else ""
        materials = prompt.split("【材料如下】")[-1]
        terms = [t for t in re.split(r"\s+", query) if t]
        hit_terms = [t for t in terms if t and t in materials]
        if not hit_terms:
            return "笔记中没有相关内容"
        return (
            f"根据材料：材料中提到了“{hit_terms[0]}”相关内容。"
            f"（mock 模型仅复述材料原句，不使用外部知识）"
        )
    if "一句话" in prompt:
        m = re.search(r"笔记标题：(.+?)\n", prompt)
        title = m.group(1).strip() if m else "这篇笔记"
        return f"本文介绍了{title}的核心要点。"
    if "关键词" in prompt:
        # 从笔记正文抽取若干 2~4 字的中文词片段模拟关键词
        text = prompt.split("笔记内容：")[-1]
        words = re.findall(r"[\u4e00-\u9fa5]{2,4}", text)
        seen, out = set(), []
        for w in words:
            if w not in seen:
                seen.add(w)
                out.append(w)
            if len(out) >= 4:
                break
        return ",".join(out) if out else "笔记"
    return "（mock 未识别的请求类型）"


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/api/generate":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        prompt = body.get("prompt", "")
        # 模拟"模型不存在"：真实 Ollama 对未知模型返回 404
        if body.get("model", "").startswith("bad"):
            self.send_error(404, "model not found")
            return
        resp_text = mock_generate(prompt)

        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "kind": "qa" if "只能使用" in prompt
                else "summary" if "一句话" in prompt
                else "keywords" if "关键词" in prompt
                else "other",
                "prompt_head": prompt[:80],
            }, ensure_ascii=False) + "\n")

        payload = json.dumps({"response": resp_text}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # 静默默认访问日志
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 11434
    print(f"mock ollama listening on http://127.0.0.1:{port}")
    try:
        HTTPServer(("127.0.0.1", port), Handler).serve_forever()
    except KeyboardInterrupt:
        pass
