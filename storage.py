#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
storage.py —— 数据持久化与笔记文件读写：扫描、读取、索引、结果记录。

职责：
- 笔记扫描与读取（含一级标题提取、空文件忽略、编码兼容）
- 索引 index.json 的保存与加载（含损坏检测）
- 候选笔记正文的材料组装
- 查询结果落盘（data/results.jsonl，运行产物，已被 .gitignore 排除）

本文件同时定义与文件系统相关的三类异常（五类异常中的 1、2、3）：
- NotesDirError ：笔记目录不存在或不是目录
- NoNotesError  ：目录下没有任何 .md 文件（或全部为空文件，无可用笔记）
- NoteReadError ：笔记文件读取失败（编码损坏、无权限等）
"""

import json
import time
from pathlib import Path

import config

# 运行产生的数据目录（索引之外的查询结果等）；相对仓库根目录
DATA_DIR = Path(__file__).resolve().parent / "data"


# ---------------------------------------------------------------- 异常定义（1/2/3）
class NotesDirError(Exception):
    """异常1：笔记目录不存在或不是目录"""


class NoNotesError(Exception):
    """异常2：目录下没有任何 .md 文件（或全部为空文件，无可用笔记）"""


class NoteReadError(Exception):
    """异常3：笔记文件读取失败（编码损坏、无权限等）"""


# ---------------------------------------------------------------- 单文件读写
def extract_title(text: str, fallback: str) -> str:
    """
    从笔记正文提取一级标题：第一个以 '# ' 开头的行（'## ' 不算）。
    输入：text 笔记全文 / fallback 兜底值（文件名去扩展名）
    输出：str 一级标题文字；没有一级标题时返回 fallback
    """
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not stripped.startswith("## "):
            return stripped[2:].strip()
    return fallback


def read_note_file(path: Path) -> str:
    """
    读取单个笔记文件，优先 UTF-8，失败退回 GBK（兼容 Windows 记事本旧编码）。
    输入：path 笔记文件路径
    输出：str 文件全文
    异常：NoteReadError —— 权限/IO 错误，或两种编码都无法解析
    """
    for enc in ("utf-8", "gbk"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
        except OSError as e:
            raise NoteReadError(f"读取文件失败 {path.name}: {e}") from e
    raise NoteReadError(f"文件编码无法解析（utf-8/gbk 均失败）: {path.name}")


# ---------------------------------------------------------------- 目录扫描
def scan_notes(notes_dir: Path) -> list:
    """
    扫描目录下所有 .md 文件（按文件名排序，保证确定性）。
    空文件与不可读文件会被忽略并打印提示；两者都不算有效笔记。

    输入：notes_dir 笔记目录路径
    输出：list[(Path, 标题, 正文)]，每项为一个三元组
    异常：NotesDirError —— 目录不存在/不是目录
          NoNotesError —— 没有任何 .md，或全部为空/不可读
    """
    if not notes_dir.exists() or not notes_dir.is_dir():
        raise NotesDirError(f"笔记目录不存在或不是目录: {notes_dir}")

    files = sorted(notes_dir.glob("*.md"))
    if not files:
        raise NoNotesError(f"目录下没有任何 .md 文件: {notes_dir}")

    notes, skipped = [], []
    for path in files:
        try:
            text = read_note_file(path)
        except NoteReadError as e:
            print(f"[警告] 跳过无法读取的文件: {e}")
            skipped.append(path.name)
            continue
        if not text.strip():          # 忽略空文件
            skipped.append(path.name)
            continue
        title = extract_title(text, fallback=path.stem)
        notes.append((path, title, text))

    if not notes:
        raise NoNotesError(
            f"目录下的 .md 全部为空文件或不可读，没有可用笔记: {notes_dir}"
        )
    if skipped:
        print(f"[提示] 已忽略 {len(skipped)} 个空文件/不可读文件: {skipped}")
    return notes


# ---------------------------------------------------------------- 索引持久化
def index_path_of(notes_dir: Path) -> Path:
    """索引文件与笔记同目录存放：<notes_dir>/index.json（就近原则，多套笔记互不干扰）。"""
    return notes_dir / "index.json"


def load_index(index_path: Path) -> list:
    """
    加载已有索引。
    输入：index_path 索引文件路径
    输出：list[dict] 索引（字典列表）
    异常：ValueError / json.JSONDecodeError / OSError —— 文件损坏或不可读，
          由调用方决定是否触发自动重建
    """
    raw = index_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, list):
        raise ValueError("索引顶层不是列表")
    return data


def save_index(index: list, index_path: Path) -> None:
    """
    把索引写入 index.json（UTF-8、缩进 2、中文不转义）。
    输入：index 索引字典列表 / index_path 目标路径
    输出：无（写文件）
    """
    index_path.write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )


# ---------------------------------------------------------------- 材料组装
def build_materials(candidates, notes_dir: Path):
    """
    读取候选笔记正文，组装成带编号的材料文本（送入模型）。
    每篇正文截断至 config.MAX_NOTE_CHARS，防止小模型上下文溢出。

    输入：candidates 检索返回的 [(条目, 命中分), ...] / notes_dir 笔记目录
    输出：(materials: str, valid: list[dict])
        materials —— "【材料1】文件名/标题/正文..." 拼接文本
        valid     —— 实际成功读到的候选条目（用于最终列出引用文件名）
    异常：NoteReadError —— 候选正文读取失败（此阶段文件刚被索引过，读失败属异常，直接报错）
    """
    blocks, valid = [], []
    for i, (entry, score) in enumerate(candidates, 1):
        path = notes_dir / entry["file"]
        text = read_note_file(path)
        blocks.append(
            f"【材料{i}】文件名：{entry['file']}\n"
            f"标题：{entry.get('title', '')}\n"
            f"正文：\n{text[:config.MAX_NOTE_CHARS]}"
        )
        valid.append(entry)
    return "\n\n".join(blocks), valid


# ---------------------------------------------------------------- 查询结果落盘
def append_result(query: str, answer: str, cited_files: list) -> Path:
    """
    把一次成功问答追加记录到 data/results.jsonl（JSON Lines，一行一次问答）。
    data/ 属运行产物，已被 .gitignore 排除，不影响仓库。

    输入：query 查询词 / answer 模型回答 / cited_files 引用的笔记文件名列表
    输出：Path 结果文件路径
    """
    DATA_DIR.mkdir(exist_ok=True)
    record = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "query": query,
        "answer": answer,
        "cited_files": cited_files,
    }
    result_path = DATA_DIR / "results.jsonl"
    with result_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return result_path
