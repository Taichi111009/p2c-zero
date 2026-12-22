#!/usr/bin/env python3
"""Generate a reproducible Edax-4.7-balanced, D4-disjoint 8-ply XOT holdout set.

Uses only the Python 3 standard library. Matches src/arena/xot.hpp bitboard,
move-notation, filter, and D4-symmetry conventions exactly.
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Bitboard Othello engine (matches src/core/board.hpp & src/arena/xot.hpp)
# Bit indexing: sq = row * 8 + col (a1=0, h1=7, a8=56, h8=63)
# ---------------------------------------------------------------------------

MASK_64 = 0xFFFFFFFFFFFFFFFF
NOT_A_FILE = 0xFEFEFEFEFEFEFEFE
NOT_H_FILE = 0x7F7F7F7F7F7F7F7F
CORNER_MASK = 0x8100000000000081

# Initial board: Black (P) at e4 (28), d5 (35); White (O) at d4 (27), e5 (36)
INIT_P = (1 << 28) | (1 << 35)
INIT_O = (1 << 27) | (1 << 36)


def popcount(x: int) -> int:
    return x.bit_count()


def _shift_e(b: int) -> int:
    return (b & NOT_H_FILE) << 1


def _shift_w(b: int) -> int:
    return (b & NOT_A_FILE) >> 1


def _shift_s(b: int) -> int:
    return (b << 8) & MASK_64


def _shift_n(b: int) -> int:
    return b >> 8


def _shift_se(b: int) -> int:
    return ((b & NOT_H_FILE) << 9) & MASK_64


def _shift_sw(b: int) -> int:
    return ((b & NOT_A_FILE) << 7) & MASK_64


def _shift_ne(b: int) -> int:
    return (b & NOT_H_FILE) >> 7


def _shift_nw(b: int) -> int:
    return (b & NOT_A_FILE) >> 9


_SHIFTS = (
    _shift_e,
    _shift_w,
    _shift_s,
    _shift_n,
    _shift_se,
    _shift_sw,
    _shift_ne,
    _shift_nw,
)


def get_moves(p: int, o: int) -> int:
    empty = (~(p | o)) & MASK_64
    moves = 0
    for sh in _SHIFTS:
        m = sh(p) & o
        m |= sh(m) & o
        m |= sh(m) & o
        m |= sh(m) & o
        m |= sh(m) & o
        m |= sh(m) & o
        moves |= sh(m) & empty
    return moves


def calc_flip(p: int, o: int, sq: int) -> int:
    mv = 1 << sq
    flips = 0
    for sh in _SHIFTS:
        m = sh(mv) & o
        m |= sh(m) & o
        m |= sh(m) & o
        m |= sh(m) & o
        m |= sh(m) & o
        m |= sh(m) & o
        if sh(m) & p:
            flips |= m
    return flips


def apply_move(p: int, o: int, sq: int) -> Tuple[int, int]:
    fl = calc_flip(p, o, sq)
    new_p = p | fl | (1 << sq)
    new_o = o ^ fl
    # Swap sides so returned tuple is (next_P, next_O)
    return new_o, new_p


def sq_to_str(sq: int) -> str:
    return chr(ord("a") + (sq & 7)) + chr(ord("1") + (sq >> 3))


def parse_sq(file_ch: str, rank_ch: str) -> int:
    f = file_ch.lower()
    if f < "a" or f > "h" or rank_ch < "1" or rank_ch > "8":
        return -1
    return (ord(rank_ch) - ord("1")) * 8 + (ord(f) - ord("a"))


def replay_opening_line(raw: str) -> Optional[Tuple[str, int, int, int]]:
    """Replay an opening move sequence from the initial position.

    Returns (clean_line, P, O, ply) or None if invalid/illegal.
    """
    clean = "".join(ch for ch in raw if ch not in " \t\r\n").lower()
    if not clean or (len(clean) & 1) != 0:
        return None
    p, o = INIT_P, INIT_O
    ply = 0
    for i in range(0, len(clean), 2):
        legal = get_moves(p, o)
        if legal == 0:
            return None
        sq = parse_sq(clean[i], clean[i + 1])
        if sq < 0 or sq >= 64 or not ((legal >> sq) & 1):
            return None
        p, o = apply_move(p, o, sq)
        ply += 1
    return clean, p, o, ply


# Precompute D4 bitboard permutation tables (8 symmetries x 64 squares)
def _build_d4_tables() -> List[List[int]]:
    tables: List[List[int]] = []
    for sym in range(8):
        tbl = [0] * 64
        for sq in range(64):
            r, c = sq >> 3, sq & 7
            if sym == 0:
                nr, nc = r, c
            elif sym == 1:
                nr, nc = r, 7 - c
            elif sym == 2:
                nr, nc = 7 - r, c
            elif sym == 3:
                nr, nc = 7 - r, 7 - c
            elif sym == 4:
                nr, nc = c, r
            elif sym == 5:
                nr, nc = c, 7 - r
            elif sym == 6:
                nr, nc = 7 - c, r
            else:
                nr, nc = 7 - c, 7 - r
            tbl[sq] = 1 << (nr * 8 + nc)
        tables.append(tbl)
    return tables


_D4_TABLES = _build_d4_tables()


def transform_bb(bb: int, sym: int) -> int:
    if sym == 0:
        return bb
    tbl = _D4_TABLES[sym]
    out = 0
    x = bb
    while x:
        lsb = x & -x
        out |= tbl[lsb.bit_length() - 1]
        x ^= lsb
    return out


def canon_pair(p: int, o: int) -> Tuple[int, int]:
    best = (p, o)
    for sym in range(1, 8):
        cand = (transform_bb(p, sym), transform_bb(o, sym))
        if cand < best:
            best = cand
    return best


def board_to_obf(p: int, o: int, side_char: str = "X") -> str:
    """Format board in Edax .obf format (a1..h8, X=P, O=O, -=empty)."""
    chars = []
    for sq in range(64):
        bit = 1 << sq
        if p & bit:
            chars.append("X")
        elif o & bit:
            chars.append("O")
        else:
            chars.append("-")
    return "".join(chars) + f" {side_char};"


# ---------------------------------------------------------------------------
# Exclude loading & candidate generation
# ---------------------------------------------------------------------------


def load_xot_lines(path: str) -> List[str]:
    lines: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            if "#" in s:
                s = s.split("#", 1)[0].strip()
            if s:
                lines.append(s)
    return lines


def load_exclude_canon(exclude_paths: Sequence[str]) -> Tuple[Set[Tuple[int, int]], int]:
    seen: Set[Tuple[int, int]] = set()
    total_loaded = 0
    for p in exclude_paths:
        if not p:
            continue
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Exclude file not found: {p}")
        for line in load_xot_lines(p):
            res = replay_opening_line(line)
            if res is None:
                raise ValueError(f"Invalid opening line in {p}: {line!r}")
            _, bp, bo, _ = res
            seen.add(canon_pair(bp, bo))
            total_loaded += 1
    return seen, total_loaded


def generate_candidates(
    rng: random.Random,
    seen_canon: Set[Tuple[int, int]],
    batch_size: int,
) -> List[Tuple[str, int, int]]:
    """Generate `batch_size` valid, corner-free, D4-unique 8-ply candidates."""
    out: List[Tuple[str, int, int]] = []
    while len(out) < batch_size:
        p, o = INIT_P, INIT_O
        moves_str: List[str] = []
        ok = True
        for _ in range(8):
            m = get_moves(p, o)
            if m == 0:
                ok = False
                break
            cnt = popcount(m)
            pick = rng.randrange(cnt)
            x = m
            for _ in range(pick):
                x &= x - 1
            sq = (x & -x).bit_length() - 1
            p, o = apply_move(p, o, sq)
            moves_str.append(sq_to_str(sq))
        if not ok:
            continue
        if (p | o) & CORNER_MASK:
            continue
        mp = get_moves(p, o)
        mo = get_moves(o, p)
        if mp == 0 or mo == 0:
            continue
        if abs(popcount(mp) - popcount(mo)) > 4:
            continue
        key = canon_pair(p, o)
        if key in seen_canon:
            continue
        seen_canon.add(key)
        out.append(("".join(moves_str), p, o))
    return out


# ---------------------------------------------------------------------------
# Edax binary/eval discovery & -solve batch evaluation
# ---------------------------------------------------------------------------


def discover_edax_bin(explicit_path: str) -> Optional[str]:
    if explicit_path:
        expanded = os.path.expanduser(explicit_path)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded
        return None
    for name in ("lEdax", "edax", "edax-4.7", "edax-4.6"):
        found = shutil.which(name)
        if found:
            return found
    home = os.path.expanduser("~")
    patterns = [
        os.path.join(home, "edax-reversi", "bin", "lEdax*"),
        os.path.join(home, "edax-reversi", "bin", "edax*"),
    ]
    for pat in patterns:
        for cand in sorted(glob.glob(pat)):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
    return None


def discover_edax_eval(edax_bin: str, explicit_eval: str) -> Optional[str]:
    if explicit_eval:
        expanded = os.path.expanduser(explicit_eval)
        return expanded if os.path.isfile(expanded) else None
    bin_path = Path(edax_bin).resolve()
    candidates = [
        bin_path.parent / "data" / "eval.dat",
        bin_path.parent.parent / "data" / "eval.dat",
        bin_path.parent / "eval.dat",
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


# Matches real Edax 4.x `-solve` output lines such as:
#   "  1|   10   +00        0:00.008        119032   14879000 d3 C5 ..."
#   "  2| 10@73% +02        0:00.012        180000   15000000 c4 c3 ..."
#   "  3|   10  <-02        0:00.010        150000   15000000 f4 e3 ..."
# Column 1: problem #, Column 2: depth (e.g. "10" or "10@73%"), Column 3: score (e.g. "+00", "-02", "+01")
_EDAX_SOLVE_LINE_RE = re.compile(
    r"^\s*(\d+)\s*\|\s*\d+(?:@\d+%)?\s+[<>]?\s*([+-]?\d+)(?:\s|$|[.(%])"
)


def parse_edax_solve_output(stdout_text: str, expected_count: int) -> List[int]:
    """Parse problem-ordered integer scores from Edax `-solve` stdout."""
    parsed: List[Tuple[int, int]] = []
    for line in stdout_text.splitlines():
        m = _EDAX_SOLVE_LINE_RE.match(line)
        if m:
            idx = int(m.group(1))
            score = int(m.group(2))
            parsed.append((idx, score))
    if len(parsed) != expected_count:
        sample = "\n".join(stdout_text.splitlines()[:15])
        raise RuntimeError(
            f"Edax -solve parse mismatch: expected {expected_count} scores, "
            f"got {len(parsed)}.\nFirst 15 lines of output:\n{sample}"
        )
    scores: List[int] = []
    for expected_idx, (idx, score) in enumerate(parsed, start=1):
        if idx != expected_idx:
            raise RuntimeError(
                f"Edax -solve problem index out of order: expected {expected_idx}, got {idx}"
            )
        scores.append(score)
    return scores


def evaluate_batch_edax(
    edax_bin: str,
    edax_eval: Optional[str],
    candidates: Sequence[Tuple[str, int, int]],
    level: int,
    threads: int,
) -> List[int]:
    """Write candidates to a temporary .obf file and evaluate via Edax -solve."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".obf", prefix="p2c_xot_", delete=False, encoding="utf-8"
    ) as tf:
        obf_path = tf.name
        for _, p, o in candidates:
            tf.write(board_to_obf(p, o, "X") + "\n")
    try:
        cmd = [
            edax_bin,
            "-solve",
            obf_path,
            "-l",
            str(level),
            "-book-usage",
            "off",
            "-ponder",
            "off",
            "-n",
            str(threads),
        ]
        if edax_eval:
            cmd.extend(["-eval-file", edax_eval])
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Edax exited with code {proc.returncode}.\n"
                f"cmd: {' '.join(cmd)}\nstderr:\n{proc.stderr[:1000]}"
            )
        return parse_edax_solve_output(proc.stdout, len(candidates))
    finally:
        try:
            os.remove(obf_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Exact symmetric selection (mean == 0.00, count(+k) == count(-k))
# ---------------------------------------------------------------------------


def select_symmetric(
    buckets: Dict[int, List[str]],
    count: int,
    max_abs_score: int,
) -> Optional[List[Tuple[str, int]]]:
    """Select exactly `count` openings with count(+k) == count(-k) and mean == 0.00.

    Returns None if the current buckets do not yet have enough positions.
    """
    z_avail = len(buckets.get(0, []))
    pair_avail = {
        k: min(len(buckets.get(k, [])), len(buckets.get(-k, [])))
        for k in range(1, max_abs_score + 1)
    }
    total_pairs_avail = sum(pair_avail.values())

    # Maximum usable zeros matching parity of `count`
    max_z = z_avail
    if (count - max_z) & 1:
        max_z -= 1
    if max_z < 0:
        return None
    if max_z + 2 * total_pairs_avail < count:
        return None

    # Target ~1/3 zeros, flexible if pair buckets are short
    z_target = min(max_z, count // 3)
    if (count - z_target) & 1:
        if z_target + 1 <= max_z:
            z_target += 1
        elif z_target > 0:
            z_target -= 1
        else:
            return None

    pairs_needed = (count - z_target) // 2
    if pairs_needed > total_pairs_avail:
        # Take additional zeros in multiples of 2 to bridge any pair deficit
        extra_pairs_deficit = pairs_needed - total_pairs_avail
        z_take = z_target + 2 * extra_pairs_deficit
        if z_take > max_z:
            return None
        pairs_needed = total_pairs_avail
    else:
        z_take = z_target

    # Distribute `pairs_needed` evenly across k = 1..max_abs_score
    pair_take: Dict[int, int] = {k: 0 for k in range(1, max_abs_score + 1)}
    rem = pairs_needed
    while rem > 0:
        progressed = False
        for k in range(1, max_abs_score + 1):
            if rem == 0:
                break
            if pair_take[k] < pair_avail[k]:
                pair_take[k] += 1
                rem -= 1
                progressed = True
        if not progressed:
            return None

    selected: List[Tuple[str, int]] = []
    for line in buckets.get(0, [])[:z_take]:
        selected.append((line, 0))
    for k in range(1, max_abs_score + 1):
        tk = pair_take[k]
        for line in buckets.get(k, [])[:tk]:
            selected.append((line, k))
        for line in buckets.get(-k, [])[:tk]:
            selected.append((line, -k))

    assert len(selected) == count
    assert sum(sc for _, sc in selected) == 0
    for k in range(1, max_abs_score + 1):
        c_pos = sum(1 for _, sc in selected if sc == k)
        c_neg = sum(1 for _, sc in selected if sc == -k)
        assert c_pos == c_neg
    return selected


# ---------------------------------------------------------------------------
# Output & post-write self-verification
# ---------------------------------------------------------------------------


def verify_saved_file(
    out_path: str,
    expected_count: int,
    exclude_paths: Sequence[str],
    score_map: Optional[Dict[str, int]] = None,
) -> None:
    exclude_canon, excl_n = load_exclude_canon(exclude_paths)
    lines = load_xot_lines(out_path)
    assert len(lines) == expected_count, f"Expected {expected_count} lines, got {len(lines)}"

    internal_canon: Set[Tuple[int, int]] = set()
    d4_overlap = 0
    hist: Counter[int] = Counter()

    for line in lines:
        assert len(line) == 16 and line == line.lower(), f"Bad line format: {line!r}"
        res = replay_opening_line(line)
        assert res is not None, f"Illegal replay: {line!r}"
        _, p, o, ply = res
        assert ply == 8, f"Expected ply=8, got {ply} for {line!r}"
        assert ((p | o) & CORNER_MASK) == 0, f"Corner occupied in {line!r}"
        mp = get_moves(p, o)
        mo = get_moves(o, p)
        assert mp != 0 and mo != 0, f"No legal move after 8-ply in {line!r}"
        assert abs(popcount(mp) - popcount(mo)) <= 4, f"|mob_diff| > 4 in {line!r}"
        key = canon_pair(p, o)
        assert key not in internal_canon, f"Duplicate D4 position inside output: {line!r}"
        internal_canon.add(key)
        if key in exclude_canon:
            d4_overlap += 1
        if score_map is not None:
            hist[score_map[line]] += 1

    assert len(internal_canon) == expected_count
    assert d4_overlap == 0, f"Found {d4_overlap} D4 overlaps with exclude set!"

    print(f"=== Self-Verification Report: {out_path} ===")
    print(f"  Count              : {len(lines)} / {expected_count} (all 16-char, 8-ply, corner-free, |mob_diff|<=4)")
    print(f"  Internal D4 unique : {len(internal_canon)} / {expected_count}")
    print(f"  Exclude D4 overlap : {d4_overlap} (checked against {excl_n} excluded openings)")
    if score_map is not None:
        mean_sc = sum(k * v for k, v in hist.items()) / float(len(lines))
        dist_str = " ".join(f"{k:+d}:{hist[k]}" for k in sorted(hist.keys()))
        print(f"  Score distribution : {dist_str}")
        print(f"  Score mean         : {mean_sc:+.4f}")
        assert abs(mean_sc) < 1e-12, f"Non-zero mean: {mean_sc}"


# ---------------------------------------------------------------------------
# Built-in self-test (no Edax required)
# ---------------------------------------------------------------------------


def run_self_test(exclude_paths: Sequence[str]) -> int:
    print("=== Running gen_balanced_xot.py self-test ===")
    # 1. Verify bitboard replay & D4 canon on existing exclude file(s)
    seen_canon, excl_n = load_exclude_canon(exclude_paths)
    assert excl_n > 0 and len(seen_canon) > 0
    print(f"  [OK] Replayed {excl_n} excluded openings ({len(seen_canon)} unique D4 keys)")

    # 2. Verify Edax -solve parser on realistic mock output
    mock_stdout = (
        "Edax version 4.7 Dec  7 2026 11:37:19 for Linux\n"
        " # | depth|score|       time   |  nodes (N)  |   N/s    | principal variation\n"
        "---+------+-----+--------------+-------------+----------+---------------------\n"
        "  1|   10   +02        0:00.008        119032   14879000 d3 C5 e6\n"
        "  2| 10@73% +00        0:00.007        102345   14620714 e3 d3 c4\n"
        "  3|   10   -02        0:00.009        134567   14951888 f4 e3 d2\n"
        "  4|   10   +01        0:00.008        110000   13750000 d3 c3 b4\n"
        "  5|   10  >-01        0:00.008        115000   14375000 c5 d6 e7\n"
        "---+------+-----+--------------+-------------+----------+---------------------\n"
    )
    parsed = parse_edax_solve_output(mock_stdout, 5)
    assert parsed == [2, 0, -2, 1, -1], f"Unexpected parse: {parsed}"
    print("  [OK] Edax -solve output parser verified (5/5 mock lines)")

    # 3. Verify candidate generation, D4 disjointness, symmetric selection & file round-trip
    rng = random.Random(2026122301)
    work_seen = set(seen_canon)
    cands = generate_candidates(rng, work_seen, 600)
    assert len(cands) == 600

    # Mock deterministic scores in [-4, +4]
    mock_rng = random.Random(12345)
    buckets: Dict[int, List[str]] = {s: [] for s in range(-2, 3)}
    score_map: Dict[str, int] = {}
    for line, p, o in cands:
        obf = board_to_obf(p, o, "X")
        assert len(obf) == 67 and obf.endswith(" X;")
        sc = mock_rng.randint(-4, 4)
        if -2 <= sc <= 2:
            buckets[sc].append(line)
            score_map[line] = sc

    sel = select_symmetric(buckets, count=60, max_abs_score=2)
    assert sel is not None and len(sel) == 60
    random.Random(2026122301 ^ 0x5A5A5A5A).shuffle(sel)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", prefix="p2c_xot_selftest_", delete=False, encoding="utf-8"
    ) as tf:
        tmp_out = tf.name
        tf.write("# Self-test temporary holdout file\n")
        for line, _ in sel:
            tf.write(line + "\n")
    try:
        verify_saved_file(tmp_out, 60, exclude_paths, score_map)
    finally:
        try:
            os.remove(tmp_out)
        except OSError:
            pass

    print("[PASS] gen_balanced_xot.py self-test PASSED")
    return 0


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Generate Edax-4.7-balanced, D4-disjoint 8-ply XOT holdout openings."
    )
    ap.add_argument("--edax-bin", default="", help="Path to Edax binary (auto-detected if omitted)")
    ap.add_argument("--edax-eval", default="", help="Path to Edax eval.dat (auto-detected if omitted)")
    ap.add_argument(
        "--exclude",
        default="data/xot_openings.txt",
        help="Comma-separated XOT files to exclude via D4 symmetry",
    )
    ap.add_argument("--out", default="data/xot_holdout_300.txt", help="Output XOT file path")
    ap.add_argument("--count", type=int, default=300, help="Number of openings to output")
    ap.add_argument("--level", type=int, default=10, help="Edax search depth (-l)")
    ap.add_argument("--max-abs-score", type=int, default=2, help="Max |score| allowed (default 2 -> [-2,+2])")
    ap.add_argument("--threads", type=int, default=4, help="Edax threads (-n)")
    ap.add_argument("--seed", type=int, default=2026122301, help="PRNG seed")
    ap.add_argument("--batch-size", type=int, default=2500, help="Candidates per Edax batch")
    ap.add_argument("--self-test", action="store_true", help="Run internal unit tests without Edax")
    args = ap.parse_args(argv)

    exclude_paths = [p.strip() for p in args.exclude.split(",") if p.strip()]
    if args.self_test:
        return run_self_test(exclude_paths)

    if args.count <= 0:
        print("Error: --count must be > 0", file=sys.stderr)
        return 1
    if args.max_abs_score < 0:
        print("Error: --max-abs-score must be >= 0", file=sys.stderr)
        return 1

    edax_bin = discover_edax_bin(args.edax_bin)
    if not edax_bin:
        print(
            "Error: Edax binary not found. Pass --edax-bin <path> (e.g. ~/edax-reversi/bin/lEdax-armv8.2-a).",
            file=sys.stderr,
        )
        return 1
    edax_eval = discover_edax_eval(edax_bin, args.edax_eval)
    print(f"Using Edax: {edax_bin} (eval={edax_eval or 'default'}, level={args.level}, threads={args.threads})")

    seen_canon, excl_n = load_exclude_canon(exclude_paths)
    print(f"Loaded {excl_n} excluded openings ({len(seen_canon)} unique D4 keys) from {exclude_paths}")

    rng = random.Random(args.seed)

    # Smoke-parse 5 positions first to verify Edax -solve output format early
    smoke_cands = generate_candidates(rng, seen_canon, 5)
    smoke_scores = evaluate_batch_edax(edax_bin, edax_eval, smoke_cands, args.level, args.threads)
    print(f"Smoke test OK (5 positions): scores={smoke_scores}")

    buckets: Dict[int, List[str]] = {s: [] for s in range(-args.max_abs_score, args.max_abs_score + 1)}
    score_map: Dict[str, int] = {}

    def ingest(cands: Sequence[Tuple[str, int, int]], scores: Sequence[int]) -> None:
        for (line, _, _), sc in zip(cands, scores):
            if -args.max_abs_score <= sc <= args.max_abs_score:
                buckets[sc].append(line)
                score_map[line] = sc

    ingest(smoke_cands, smoke_scores)

    batch_idx = 0
    selected = select_symmetric(buckets, args.count, args.max_abs_score)
    while selected is None:
        batch_idx += 1
        cands = generate_candidates(rng, seen_canon, args.batch_size)
        scores = evaluate_batch_edax(edax_bin, edax_eval, cands, args.level, args.threads)
        ingest(cands, scores)
        counts_str = " ".join(f"{k:+d}:{len(buckets[k])}" for k in sorted(buckets.keys()))
        print(f"[Batch {batch_idx}] evaluated={len(cands)} | buckets: {counts_str}")
        selected = select_symmetric(buckets, args.count, args.max_abs_score)

    # Deterministic shuffle before writing
    random.Random(args.seed ^ 0x5A5A5A5A).shuffle(selected)

    excl_label = ",".join(os.path.basename(p) for p in exclude_paths) if exclude_paths else "none"
    header = (
        f"# P2C-Zero Edax-4.7-Balanced XOT 8-ply Holdout openings "
        f"({args.count} positions, Edax 4.7 d={args.level} score in [-{args.max_abs_score},+{args.max_abs_score}], "
        f"exact symmetric mean=0.00, D4-disjoint from {excl_label})\n"
    )

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(header)
        for line, _ in selected:
            f.write(line + "\n")

    verify_saved_file(args.out, args.count, exclude_paths, score_map)
    return 0


if __name__ == "__main__":
    sys.exit(main())
