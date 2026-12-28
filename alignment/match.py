from __future__ import annotations

import re
import numpy as np
from difflib import SequenceMatcher
from typing import List, Tuple, Set

FUZZY_SIM = 0.70
SCORE_MATCH, SCORE_FUZZY, SCORE_MISMATCH, SCORE_GAP = 2., 1., -1.5, -1.

def norm_token(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", str(word).lower())


def char_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def pair_score(a: str, b: str) -> float:
    """一对词的对齐得分：完全相同 / 词形近 -> 正，否则负。"""
    if a == b:
        return SCORE_MATCH
    if char_similarity(a, b) >= FUZZY_SIM:
        return SCORE_FUZZY
    return SCORE_MISMATCH


def align_sequences(ref: List[str], asr: List[str]) -> Tuple[List[Tuple[int, int, float]],
                                                            Set[int], Set[int]]:
    """Needleman-Wunsch 全局对齐，返回 (配对列表, 参考侧 gap, ASR 侧 gap)。"""
    n, m = len(ref), len(asr)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + SCORE_GAP
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + SCORE_GAP
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = dp[i - 1][j - 1] + pair_score(ref[i - 1], asr[j - 1])
            up = dp[i - 1][j] + SCORE_GAP
            left = dp[i][j - 1] + SCORE_GAP
            dp[i][j] = max(diag, up, left)

    pairs: List[Tuple[int, int, float]] = []
    ref_gap: Set[int] = set()
    asr_gap: Set[int] = set()
    i, j = n, m
    while i > 0 and j > 0:
        s = pair_score(ref[i - 1], asr[j - 1])
        if abs(dp[i][j] - (dp[i - 1][j - 1] + s)) < 1e-9:
            pairs.append((i - 1, j - 1, s))
            i -= 1
            j -= 1
        elif abs(dp[i][j] - (dp[i - 1][j] + SCORE_GAP)) < 1e-9:
            ref_gap.add(i - 1)
            i -= 1
        else:
            asr_gap.add(j - 1)
            j -= 1
    while i > 0:
        ref_gap.add(i - 1)
        i -= 1
    while j > 0:
        asr_gap.add(j - 1)
        j -= 1
    return pairs[::-1], ref_gap, asr_gap




def token_windows(text, offsets, words):
    refs = [m for m in re.finditer(r"\S+", text) if norm_token(m.group())]
    matches, _, _ = align_sequences([norm_token(m.group()) for m in refs],
                                    [norm_token(w["word"]) for w in words])
    spans = np.full((len(offsets), 2), -1.0)
    for i, j, score in matches:
        w = words[j]
        if score <= 0 or w["end"] <= w["start"]:
            continue
        pos = (offsets[:, 0] < refs[i].end()) & (offsets[:, 1] > refs[i].start())
        spans[pos] = w["start"], w["end"]
    return spans
