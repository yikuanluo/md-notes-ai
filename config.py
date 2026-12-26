#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
config.py —— 全局配置集中存放：模型名称、服务地址、超时时间等。

修改模型或服务地址的两种方式（优先级从高到低）：
1. 命令行参数 --model / --host / --backend（见 main.py）
2. 修改本文件中的 DEFAULT_* 常量
"""

# ---------------- 模型服务 ----------------
DEFAULT_BACKEND = "ollama"   # ollama：Ollama 原生 /api/generate
#                             # openai：OpenAI 兼容 /v1/chat/completions
#                             #         （llama-server / vLLM / 云端兼容 API 通用）
DEFAULT_MODEL = "qwen2.5:1.5b-instruct"   # 推荐：效果与速度平衡
# 备选：qwen2.5:0.5b-instruct（机器性能受限）、llama3.2:1b（英文笔记）
DEFAULT_HOST = "http://127.0.0.1:11434"   # Ollama 默认地址；
#                                          llama-server 默认为 http://127.0.0.1:8080
HTTP_TIMEOUT = 120           # 模型单次调用超时（秒）

# ---------------- 索引与检索 ----------------
MAX_NOTE_CHARS = 1500        # 每篇笔记送入模型的正文截断长度（防小模型上下文溢出）
DEFAULT_TOP = 5              # 最多取评分前 N 篇候选交给模型

# ---------------- 输出约定 ----------------
EMPTY_ANSWER = "笔记中没有相关内容"   # 材料不足时模型必须回复的固定句
