#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
retrieval.py —— 检索阶段：对索引做最简单的“包含匹配”，筛出候选笔记。

实现要点（题目要求“最简单的包含匹配”，并在报告中分析其失效原因）：
- 查询词按空白切分为多个 term；
- 对每条索引，把 标题 + 摘要 + 关键词 拼成一个字符串，统一转小写；
- 统计每个 term 在其中的子串出现次数，求和作为命中分；
- 命中分 > 0 者进入候选，按命中分降序（同分按文件名）取前 top_n 篇。

已知缺陷（详见报告第八节）：
- 同义词失效：包含匹配工作在“字形”层面，无 词→概念 映射；
- 错别字失效：子串匹配要求每一位字符都相同，一位之差即整体失败。
"""


def match_notes(query: str, index: list, top_n: int = 5):
    """
    在索引中按标题、摘要、关键词做（不区分大小写的）子串包含匹配。

    输入：
        query : str 查询词（可含多个空格分隔的子词，如 "python 入门"）
        index : list[dict] 索引，每条含 file/title/summary/keywords
        top_n : int 最多返回的候选篇数
    输出：
        list[(entry, score)] —— 候选索引条目与命中分，按命中分降序、
        同分按文件名升序排列，最多 top_n 条；无命中返回 []
    """
    terms = [t.lower() for t in query.split() if t.strip()]
    hits = []
    for entry in index:
        hay = " ".join([
            entry.get("title", ""),
            entry.get("summary", ""),
            " ".join(entry.get("keywords", [])),
        ]).lower()
        score = sum(hay.count(t) for t in terms if t in hay)
        if score > 0:
            hits.append((entry, score))
    hits.sort(key=lambda x: (-x[1], x[0].get("file", "")))
    return hits[:top_n]
