#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py —— 程序入口：命令行交互与流程调度（先检索、再生成）。

流程：
    扫描/加载索引（storage + llm_client）
        -> 检索：包含匹配筛候选（retrieval，不调用模型）
            -> 候选为空：直接提示未找到，不调用模型
            -> 候选非空：组装材料（storage）交给模型（llm_client）
                -> 输出回答并列出引用的笔记文件名，结果落盘（storage）

用法示例：
    python main.py --dir ./notes                       # 只建索引（不存在时）
    python main.py --dir ./notes --rebuild             # 强制重建索引
    python main.py --dir ./notes --query "列表推导式"     # 检索并生成回答
    python main.py --dir ./notes --query "咖啡" \
        --backend openai --host http://127.0.0.1:8080   # 走 llama-server 等 OpenAI 兼容服务

五类异常在此统一捕获并给出针对性提示（见文末 main() 的 except 分支）。
"""

import argparse
import os
import sys
from pathlib import Path

# Windows 控制台避免中文乱码
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

import config
import llm_client
import retrieval
import storage


# ---------------------------------------------------------------- 索引生命周期
def build_index(notes, model: str, host: str) -> list:
    """
    逐篇调用模型生成摘要与关键词，组装索引。
    输入：notes storage.scan_notes 的结果 [(Path, 标题, 正文)] / model、host
    输出：list[dict] 索引字典列表，每条含 file/title/summary/keywords
    """
    index = []
    total = len(notes)
    for i, (path, title, text) in enumerate(notes, 1):
        print(f"[{i}/{total}] 正在生成摘要: {path.name} ...")
        summary, keywords = llm_client.summarize_note(title, text, model, host)
        index.append({
            "file": path.name,        # 文件名（含扩展名），作为主键
            "title": title,           # 一级标题
            "summary": summary,       # 一句话摘要
            "keywords": keywords,     # 关键词列表
        })
    return index


def get_index(notes_dir: Path, index_path: Path, model: str, host: str,
              rebuild: bool) -> list:
    """
    索引策略（题目要求 3）：
    - 索引不存在 -> 自动扫描并调用模型生成，写入 index.json；
    - 索引已存在 -> 直接复用，不调用模型（避免每次启动重复调用）；
    - --rebuild  -> 强制重建；
    - 索引损坏   -> 警告并自动重建（额外的鲁棒性处理）。
    """
    if rebuild:
        print(f"[索引] 强制重建索引: {index_path}")
    elif index_path.exists():
        try:
            index = storage.load_index(index_path)
            print(f"[索引] 复用已有索引（{len(index)} 条）: {index_path}")
            return index
        except (ValueError, OSError) as e:      # 损坏（含 JSONDecodeError）-> 自动重建
            print(f"[索引] 索引文件损坏，将自动重建（{e}）")

    notes = storage.scan_notes(notes_dir)      # 异常 1/2 在此抛出
    print(f"[索引] 扫描到 {len(notes)} 篇有效笔记，开始调用模型生成摘要 ...")
    index = build_index(notes, model, host)     # 异常 4/5 在此抛出
    storage.save_index(index, index_path)
    print(f"[索引] 已写入索引文件: {index_path}")
    return index


# ---------------------------------------------------------------- 命令行
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Markdown 笔记 AI 检索汇总工具（先检索、再生成）"
    )
    parser.add_argument("--dir", required=True, help="Markdown 笔记目录")
    parser.add_argument("--query", default=None,
                        help="查询关键词（不给则只建/复用索引）")
    parser.add_argument("--model", default=config.DEFAULT_MODEL,
                        help=f"模型名（默认 {config.DEFAULT_MODEL}）")
    parser.add_argument("--host", default=config.DEFAULT_HOST,
                        help=f"模型服务地址（默认 {config.DEFAULT_HOST}）")
    parser.add_argument("--backend", choices=["ollama", "openai"],
                        default=config.DEFAULT_BACKEND,
                        help="模型后端：ollama 用原生 /api/generate；"
                             "openai 用 OpenAI 兼容 /v1/chat/completions"
                             "（llama-server / vLLM / 云端兼容 API）")
    parser.add_argument("--api-key", default=None,
                        help="OpenAI 兼容后端的 API Key（本地服务不需要）；"
                             "不传时读取环境变量 LLM_API_KEY")
    parser.add_argument("--rebuild", action="store_true",
                        help="强制重建索引（忽略已有 index.json）")
    parser.add_argument("--top", type=int, default=config.DEFAULT_TOP,
                        help=f"最多交给模型的候选篇数（默认 {config.DEFAULT_TOP}）")
    args = parser.parse_args(argv)

    # 密钥放环境变量，避免留在命令行历史/截图中
    if not args.api_key:
        args.api_key = os.environ.get("LLM_API_KEY")
    return args


# ---------------------------------------------------------------- 主流程
def main(argv=None):
    args = parse_args(argv)

    llm_client.CFG["backend"] = args.backend
    llm_client.CFG["api_key"] = args.api_key

    notes_dir = Path(args.dir).expanduser().resolve()
    index_path = storage.index_path_of(notes_dir)

    try:
        # ---- 索引阶段（异常 1/2/4/5 在此暴露）----
        index = get_index(notes_dir, index_path, args.model, args.host,
                          rebuild=args.rebuild)

        if args.query is None:
            print(f"[完成] 索引就绪，共 {len(index)} 条。可用 --query 查询。")
            return 0

        # ---- 检索阶段（纯文本匹配，不调用模型）----
        candidates = retrieval.match_notes(args.query, index, args.top)
        print(f"[检索] 关键词 “{args.query}” 命中 {len(candidates)} 篇笔记")
        for entry, score in candidates:
            print(f"    - {entry['file']}（命中 {score} 次）｜摘要: {entry['summary']}")

        if not candidates:
            # 验收点：候选为空时直接提示未找到，不调用模型
            print(f"[未找到] 未找到与 “{args.query}” 相关的笔记，不调用模型。")
            return 0

        # ---- 生成阶段 ----
        materials, valid = storage.build_materials(candidates, notes_dir)
        print("[生成] 正在将候选笔记交给模型整合回答 ...")
        answer = llm_client.answer_with_materials(
            args.query, materials, args.model, args.host
        )

        print("\n" + "=" * 60)
        print("回答：")
        print(answer)
        print("=" * 60)
        print("引用的笔记文件：")
        for entry in valid:
            print(f"    - {entry['file']}")

        # 查询结果落盘（data/results.jsonl，已被 .gitignore 排除）
        result_path = storage.append_result(
            args.query, answer, [e["file"] for e in valid]
        )
        print(f"[记录] 本次问答已保存至: {result_path}")
        return 0

    except storage.NotesDirError as e:
        print(f"[错误·目录无效] {e}", file=sys.stderr)
    except storage.NoNotesError as e:
        print(f"[错误·无可用笔记] {e}", file=sys.stderr)
    except storage.NoteReadError as e:
        print(f"[错误·笔记读取失败] {e}", file=sys.stderr)
    except llm_client.OllamaConnError as e:
        print(f"[错误·模型服务连接失败] {e}", file=sys.stderr)
    except llm_client.OllamaGenError as e:
        print(f"[错误·模型调用失败] {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
