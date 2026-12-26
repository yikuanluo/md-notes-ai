#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
llm_client.py —— 模型客户端：构造请求、发送、解析返回。

支持两种后端（与真实部署解耦）：
- ollama : Ollama 原生 POST /api/generate，返回 JSON 的 response 字段
- openai : OpenAI 兼容 POST /v1/chat/completions，返回 choices[0].message.content
           （llama.cpp 的 llama-server / vLLM / 各云服务商兼容 API 均可）

本文件同时定义与模型服务相关的两类异常（五类异常中的 4、5）：
- OllamaConnError：无法连接服务（服务未启动 / 地址错误）
- OllamaGenError ：模型调用失败（模型不存在 404、响应异常、超时、空回答）

对外主要接口：
- summarize_note(title, text)   -> (summary, keywords)：为单篇笔记生成摘要与关键词
- answer_with_materials(query, materials)：让模型只依据给定材料回答问题
"""

import json
import urllib.error
import urllib.request

import config


# ---------------------------------------------------------------- 异常定义（4/5）
class OllamaConnError(Exception):
    """异常4：无法连接模型服务（服务未启动 / 地址错误）"""


class OllamaGenError(Exception):
    """异常5：模型调用失败（模型不存在、响应异常、超时、返回为空）"""


# 运行期由 main.py 按命令行参数填充（模块级单例，避免在每个函数间传递）
CFG = {"backend": config.DEFAULT_BACKEND, "api_key": None}


# ---------------------------------------------------------------- 底层请求
def call_model(prompt: str, model: str, host: str) -> str:
    """
    调用大模型，返回其回答文本。

    输入：
        prompt : str  完整提示词
        model  : str  模型名称（如 qwen2.5:1.5b-instruct）
        host   : str  服务地址（如 http://127.0.0.1:11434）
    输出：
        str 模型回答（已去除首尾空白；为空则抛 OllamaGenError）
    异常：
        OllamaConnError —— 网络层失败（连不上服务）
        OllamaGenError  —— HTTP 错误（如模型未拉取返回 404）、响应非法、回答为空
    """
    if CFG["backend"] == "ollama":
        url = host.rstrip("/") + "/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3},   # 摘要/整合任务需要稳定输出，取低温度
        }
    else:  # openai 兼容后端
        # 兼容两种 --host 写法：根地址（http://host:8080）与
        # 已含 /v1 的基址（https://api.xxx.com/v1），都拼出 /v1/chat/completions
        base = host.rstrip("/")
        if base.endswith("/v1"):
            url = base + "/chat/completions"
        else:
            url = base + "/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "temperature": 0.3,   # 摘要/整合任务需要稳定输出，取低温度
        }

    headers = {"Content-Type": "application/json"}
    if CFG["api_key"]:
        headers["Authorization"] = f"Bearer {CFG['api_key']}"

    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers
    )
    try:
        with urllib.request.urlopen(req, timeout=config.HTTP_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # 注意：HTTPError 是 URLError 的子类，必须放在它前面捕获，
        # 否则"模型不存在(404)"会被误报成"连接失败"。
        if CFG["backend"] == "ollama":
            hint = f"请确认模型已拉取：`ollama pull {model}`"
        else:
            hint = f"请确认模型名 “{model}” 与所用服务提供的名称一致，且账号有访问权限"
        raise OllamaGenError(
            f"模型调用失败，HTTP {e.code}：{e.reason}。{hint}"
        ) from e
    except (urllib.error.URLError, OSError) as e:
        raise OllamaConnError(
            f"无法连接模型服务（{url}）：{e}\n"
            f"请确认服务已启动（ollama serve / llama-server），模型可用：{model}"
        ) from e
    except json.JSONDecodeError as e:
        raise OllamaGenError(f"模型响应不是合法 JSON：{e}") from e

    # ---- 解析回答（两种后端返回结构不同）----
    if CFG["backend"] == "ollama":
        answer = (data.get("response") or "").strip()
    else:
        try:
            answer = (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError) as e:
            raise OllamaGenError(f"模型响应结构异常：{data}") from e
    if not answer:
        raise OllamaGenError("模型返回了空内容，请重试或更换模型")
    return answer


# ---------------------------------------------------------------- 上层业务调用
def summarize_note(title: str, text: str, model: str, host: str):
    """
    为单篇笔记生成一句话摘要与关键词（两次轻量模型调用）。

    输入：title 标题 / text 正文 / model、host 模型与服务
    输出：(summary: str, keywords: list[str])
        summary   —— 不超过 50 字的一句话摘要
        keywords   —— 3~5 个主题关键词（已按中英文逗号切分、去空、去标点、最多 8 个）
    异常：透传 call_model 的 OllamaConnError / OllamaGenError
    """
    snippet = text[:config.MAX_NOTE_CHARS]   # 截断防超上下文

    summary_prompt = (
        "请阅读下面这篇笔记，用一句中文（不超过 50 字）概括它的核心内容。\n"
        "只输出这一句话本身，不要前缀、编号、引号或任何解释。\n\n"
        f"笔记标题：{title}\n笔记内容：\n{snippet}"
    )
    summary = call_model(summary_prompt, model, host)

    kw_prompt = (
        "请从下面的笔记内容中提取 3~5 个最能代表其主题的关键词"
        "（中文或英文单词均可）。\n"
        "只输出这些关键词本身，用英文逗号分隔，不要编号或其他文字。\n\n"
        f"笔记内容：\n{snippet}"
    )
    kw_raw = call_model(kw_prompt, model, host)
    keywords = [
        k.strip().strip("。，、；:：") for k in kw_raw.replace("，", ",").split(",")
    ]
    keywords = [k for k in keywords if k][:8]
    return summary, keywords


def answer_with_materials(query: str, materials: str, model: str, host: str) -> str:
    """
    生成阶段：把候选材料连同问题发给模型，要求只依据材料作答。

    输入：query 用户查询词 / materials 已编号组装好的候选笔记正文
    输出：str 模型回答（材料不足时应恰为 config.EMPTY_ANSWER 那句话）
    异常：透传 call_model 的 OllamaConnError / OllamaGenError
    """
    prompt = (
        "你是一个笔记检索助手。回答问题时【只能使用下列材料】中的内容，"
        "禁止使用材料之外的任何知识，禁止编造。\n\n"
        "判断规则（按顺序执行）：\n"
        "1. 先检查材料中是否出现与【问题】相同或相关的词语、主题。\n"
        "2. 只要材料里出现了问题相关的词语或主题，就必须依据材料总结相关内容要点作答"
        "（【问题】可能是一个完整的问题，也可能只是一组关键词，两种情况都按此处理）。\n"
        "3. 只有当材料与问题完全无关、确实找不到任何相关内容时，"
        f"才必须只回复这一句话：{config.EMPTY_ANSWER}\n\n"
        "回答请简洁，并在必要时注明参考的材料编号。\n\n"
        f"【问题】{query}\n\n"
        f"【材料如下】\n{materials}"
    )
    return call_model(prompt, model, host)
