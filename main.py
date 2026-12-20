"""Fastest maze shortest-path solver: a hybrid chosen per maze.

The input file holds several mazes separated by one empty line.  Each maze
is R lines of C characters ('#', '.', 'S', 'E'); the answer per maze is the
fewest 4-directional moves from S to E, or -1 when E is unreachable.

No single search wins on every maze shape, so each maze is routed by cheap
sampled statistics (wall density and mean open-run length in both
orientations, from 16 pseudo-randomly chosen rows and columns):

* Long open runs (open grids, serpentines, rooms, wall lines, diagonals):
  a Dijkstra search over maximal open runs.  A state is entering a run at
  a column x with distance d; leaving to an overlapping run in the next
  line at the overlap point nearest x is never worse than any other exit
  point (triangle inequality), so each run needs only a few entry states
  and a 300k-cell serpentine collapses to a few hundred heap events.
* Low wall density: bucket A* (f = g + Manhattan distance, one bucket per
  f value, LIFO inside a bucket so equal-f search dives toward E).  If the
  f excess over the Manhattan bound grows while many cells are popped --
  a long detour or no path -- it aborts to the bidirectional search.
* Otherwise (random walls, looped and perfect mazes): bidirectional
  BFS expanding the smaller frontier.  The two visited balls stay
  disjoint until an expansion touches the other ball, and at that
  moment the answer is exactly da + db.

Before A*, a bounded flood from each end (768 cells) detects a boxed-in
S or E, which A* from S would otherwise discover only after exploring
the whole S component.

Grids are kept as the raw bytes with stride C+1: the newline byte acts as
the wall between rows, '.'/'S'/'E' are all above '#' and the newline, so
one comparison per neighbour decides whether it can be entered, and
claiming a cell is writing a small marker byte over it.  Pure stdlib.
"""

import os
import re
from heapq import heappop, heappush

RUN_H = re.compile(rb"[^#\n]+")
RUN_V = re.compile(rb"[^#]+")
# '.'/'S'/'E' -> 1, '#' -> 0, for sampled run-length statistics.
TAB01 = bytes.maketrans(b".#SE", b"\x01\x00\x01\x01")


def cell_bi(raw, W):
    """Bidirectional BFS, smaller frontier first. Exact by the ball argument."""
    n = len(raw)
    g = bytearray(n + 2 * W)
    g[W:W + n] = raw
    s = raw.find(83) + W
    e = raw.find(69) + W
    g[s] = 1
    g[e] = 3
    fa = [s]
    fb = [e]
    da = db = 0
    while fa and fb:
        if len(fa) <= len(fb):
            da += 1
            nf = []
            ap = nf.append
            for p in fa:
                nb = p - 1
                v = g[nb]
                if v > 35:
                    g[nb] = 1
                    ap(nb)
                elif v == 3:
                    return da + db
                nb = p + 1
                v = g[nb]
                if v > 35:
                    g[nb] = 1
                    ap(nb)
                elif v == 3:
                    return da + db
                nb = p - W
                v = g[nb]
                if v > 35:
                    g[nb] = 1
                    ap(nb)
                elif v == 3:
                    return da + db
                nb = p + W
                v = g[nb]
                if v > 35:
                    g[nb] = 1
                    ap(nb)
                elif v == 3:
                    return da + db
            fa = nf
        else:
            db += 1
            nf = []
            ap = nf.append
            for p in fb:
                nb = p - 1
                v = g[nb]
                if v > 35:
                    g[nb] = 3
                    ap(nb)
                elif v == 1:
                    return da + db
                nb = p + 1
                v = g[nb]
                if v > 35:
                    g[nb] = 3
                    ap(nb)
                elif v == 1:
                    return da + db
                nb = p - W
                v = g[nb]
                if v > 35:
                    g[nb] = 3
                    ap(nb)
                elif v == 1:
                    return da + db
                nb = p + W
                v = g[nb]
                if v > 35:
                    g[nb] = 3
                    ap(nb)
                elif v == 1:
                    return da + db
            fb = nf
    return -1



def astar(raw, W):
    """Bucket A*; aborts to bidirectional BFS on a long detour / no path."""
    n = len(raw)
    g = bytearray(n + 2 * W)
    g[W:W + n] = raw
    s = raw.find(83) + W
    e = raw.find(69) + W
    er, ec = divmod(e, W)
    sr, sc = divmod(s, W)
    h0 = abs(er - sr) + abs(ec - sc)
    dist = [1 << 30] * (n + 2 * W)
    dist[s] = 0
    buckets = [[] for _ in range(h0 + 2)]
    buckets[h0].append((s, sr, sc, 0))
    f = h0
    pops = 0
    while f < len(buckets):
        if pops >= 3000 and f - h0 >= 12:
            return cell_bi(raw, W)
        b = buckets[f]
        while b:
            p, r, c, d = b.pop()
            pops += 1
            if pops >= 90000:
                return cell_bi(raw, W)
            if d != dist[p]:
                continue
            if p == e:
                return d
            nd = d + 1
            hr = abs(er - r)
            hc = abs(ec - c)
            nb = p - 1
            if g[nb] > 35 and nd < dist[nb]:
                dist[nb] = nd
                nf = nd + hr + abs(ec - c + 1)
                while nf >= len(buckets):
                    buckets.append([])
                buckets[nf].append((nb, r, c - 1, nd))
            nb = p + 1
            if g[nb] > 35 and nd < dist[nb]:
                dist[nb] = nd
                nf = nd + hr + abs(ec - c - 1)
                while nf >= len(buckets):
                    buckets.append([])
                buckets[nf].append((nb, r, c + 1, nd))
            nb = p - W
            if g[nb] > 35 and nd < dist[nb]:
                dist[nb] = nd
                nf = nd + hc + abs(er - r + 1)
                while nf >= len(buckets):
                    buckets.append([])
                buckets[nf].append((nb, r - 1, c, nd))
            nb = p + W
            if g[nb] > 35 and nd < dist[nb]:
                dist[nb] = nd
                nf = nd + hc + abs(er - r - 1)
                while nf >= len(buckets):
                    buckets.append([])
                buckets[nf].append((nb, r + 1, c, nd))
        f += 1
    return -1


def segment(raw, W, vertical):
    """Dijkstra over maximal open runs; None if there are too many runs."""
    R = len(raw) // W
    C = W - 1
    sr, sc = divmod(raw.find(83), W)
    er, ec = divmod(raw.find(69), W)
    lines = []
    runs = []  # (line, lo, hi) inclusive, along-line coordinates
    if not vertical:
        cur_line = -1
        cur = []
        for m in RUN_H.finditer(raw):
            a = m.start()
            line = a // W
            lo = a - line * W
            if line != cur_line:
                while len(lines) < line:
                    lines.append([])
                cur = []
                lines.append(cur)
                cur_line = line
            cur.append(len(runs))
            runs.append((line, lo, lo + (m.end() - a) - 1))
            if len(runs) > 45000:
                return None
        while len(lines) < R:
            lines.append([])
        s_line, s_pos, e_line, e_pos = sr, sc, er, ec
    else:
        for c in range(C):
            col = raw[c::W]
            cur = []
            for m in RUN_V.finditer(col):
                cur.append(len(runs))
                runs.append((c, m.start(), m.end() - 1))
                if len(runs) > 45000:
                    return None
            lines.append(cur)
        s_line, s_pos, e_line, e_pos = sc, sr, ec, er
    # Overlaps between runs of adjacent lines (two-pointer merge).
    adj = [[] for _ in runs]
    for line in range(len(lines) - 1):
        A = lines[line]
        Bp = lines[line + 1]
        i = j = 0
        while i < len(A) and j < len(Bp):
            ra = runs[A[i]]
            rb = runs[Bp[j]]
            lo = ra[1] if ra[1] > rb[1] else rb[1]
            hi = ra[2] if ra[2] < rb[2] else rb[2]
            if lo <= hi:
                adj[A[i]].append((Bp[j], lo, hi))
                adj[Bp[j]].append((A[i], lo, hi))
            if ra[2] < rb[2]:
                i += 1
            else:
                j += 1

    def find_run(line, pos):
        for rid in lines[line]:
            if runs[rid][1] <= pos <= runs[rid][2]:
                return rid
        return -1

    s_run = find_run(s_line, s_pos)
    e_run = find_run(e_line, e_pos)
    entries = [[] for _ in runs]
    heap = [(0, s_run, s_pos)]
    best = None
    pops = 0
    while heap:
        d, rid, x = heappop(heap)
        pops += 1
        if pops > 250000:
            return None
        if best is not None and d >= best:
            break
        ent = entries[rid]
        for x0, d0 in ent:
            if d0 + abs(x - x0) <= d:
                break
        else:
            ent.append((x, d))
            if rid == e_run:
                cand = d + abs(e_pos - x)
                if best is None or cand < best:
                    best = cand
            for nid, lo, hi in adj[rid]:
                nx = lo if x < lo else (hi if x > hi else x)
                heappush(heap, (d + abs(nx - x) + 1, nid, nx))
    return -1 if best is None else best


def probe_boxed(raw, W, limit=768):
    """Answer if S or E sits in a component of at most `limit` cells.

    Returns the distance when the bounded flood reaches the other end,
    -1 when a component exhausts without it, else None.  The newline
    byte at each row end is not > 35, so left/right moves need no
    column check.
    """
    n = len(raw)
    s = raw.find(83)
    e = raw.find(69)
    for start, target in ((s, e), (e, s)):
        seen = {start}
        q = [start]
        head = 0
        d = 0
        while head < len(q):
            d += 1
            end = len(q)
            while head < end:
                p = q[head]
                head += 1
                for nb in (p - 1, p + 1, p - W, p + W):
                    if 0 <= nb < n and raw[nb] > 35 and nb not in seen:
                        if nb == target:
                            return d
                        seen.add(nb)
                        q.append(nb)
            if len(seen) > limit:
                break
        if len(seen) <= limit:
            return -1
    return None


def sample_stats(raw, W, R, C):
    """Mean open-run length per orientation and wall density, sampled.

    16 pseudo-random rows and columns; a sampled line translated to 0/1
    bytes read as a little-endian integer has one bit per cell, so its
    open count and run count are two bit_count calls.
    """
    open_h = runs_h = 0
    for k in range(16):
        r = (k * 197 + 31) % R
        x = int.from_bytes(raw[r * W:r * W + C].translate(TAB01), "little")
        o = x.bit_count()
        open_h += o
        runs_h += o - (x & (x >> 8)).bit_count()
    open_v = runs_v = 0
    for k in range(16):
        c = (k * 197 + 17) % C
        x = int.from_bytes(raw[c::W].translate(TAB01), "little")
        o = x.bit_count()
        open_v += o
        runs_v += o - (x & (x >> 8)).bit_count()
    avg_h = open_h / runs_h if runs_h else 0.0
    avg_v = open_v / runs_v if runs_v else 0.0
    sampled = 16 * (R + C)
    dens = 1.0 - (open_h + open_v) / sampled if sampled else 0.0
    return avg_h, avg_v, dens


def solve_maze(raw, W):
    R = len(raw) // W
    C = W - 1
    N = R * C
    if N < 2500:
        return cell_bi(raw, W)
    avg_h, avg_v, dens = sample_stats(raw, W, R, C)
    open_est = N * (1.0 - dens)
    if avg_h >= 14 and avg_h >= avg_v and open_est / avg_h <= 25000:
        ans = segment(raw, W, False)
        if ans is not None:
            return ans
    elif avg_v >= 14 and open_est / avg_v <= 25000:
        ans = segment(raw, W, True)
        if ans is not None:
            return ans
    if dens < 0.30:
        if N > 20000:
            ans = probe_boxed(raw, W)
            if ans is not None:
                return ans
        return astar(raw, W)
    return cell_bi(raw, W)


def solve(data):
    out = []
    for chunk in data.split(b"\n\n"):
        if not chunk:
            continue
        raw = chunk if chunk.endswith(b"\n") else chunk + b"\n"
        W = raw.find(10) + 1
        out.append(str(solve_maze(raw, W)))
    return "\n".join(out) + "\n"


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
    except OSError:
        names = []
    if not names:
        # No input directory (local run): read stdin, write stdout.
        import sys
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write(solve(data))


if __name__ == "__main__":
    main()
