"""Fastest maze shortest-path solver.

Strategy per maze, chosen by wall density (counted in C via bytes.count):
- No walls: the answer is the Manhattan distance.
- Large maze, at most 28% walls: bucket A* (Dial's algorithm).  Edge cost
  is 1 and the Manhattan heuristic changes by exactly 1 per step, so a
  neighbour's f is either the current f (step toward the goal) or f + 2
  (step away); two bucket lists per level replace a heap.  LIFO order
  inside a bucket breaks ties toward the goal, so open grids, lattices
  and sparse random mazes are solved after expanding little more than
  the path itself.  A pop cap guards the cases where the heuristic
  misleads (a diagonal wall sealing the goal, dense random walls):
  past the cap the search is abandoned and the bidirectional BFS below
  runs instead, so the waste is bounded.
- Otherwise: bidirectional level BFS on a wall-padded byte grid,
  expanding the smaller frontier.  Newlines stay in the grid as wall
  bytes, so left/right moves off a row edge hit a newline and need no
  column check; padded wall rows guard the top and bottom.  Visited
  cells are marked in the grid itself (1 = from S, 2 = from E) and a
  signed distance list records how far each side has reached, which
  gives the exact total when the frontiers touch.  When a frontier is
  a single cell the corridor ahead is forced, so it is walked directly
  without queue traffic until it branches, meets the other side, or
  dead-ends; this is what makes serpentine corridors and perfect
  mazes cheap.  A dead end on a forced walk means that side's whole
  component is explored without reaching the other side: no path.
"""

import os


def _padded(block, stride):
    grid = bytearray(b"#" * stride)
    grid += block
    grid += b"\n"
    grid += b"#" * stride
    return grid


def _astar(block, stride, walls):
    """Bucket A*; returns the distance, -1, or None if the pop cap hit."""
    grid = _padded(block, stride)
    start = grid.find(83)
    goal = grid.find(69)
    goal_row, goal_col = divmod(goal, stride)
    start_row, start_col = divmod(start, stride)
    h0 = abs(start_row - goal_row) + abs(start_col - goal_col)
    if walls * 33 < len(block):
        # Very sparse: open grids finish in a few times h0 pops; a low
        # cap makes a sealing diagonal wall cheap to abandon.
        cap = 3000 + 7 * h0
    else:
        cap = max(20000, (len(block) - walls) // 3)
    # g_plus[i] = g(i) + 1 for discovered cells, 0 = undiscovered.
    g_plus = [0] * len(grid)
    g_plus[start] = 1
    grid[start] = 3  # discovered; 1 = closed, 46/69 = undiscovered open
    buckets = [[] for _ in range(h0 + 66)]
    buckets[h0].append(start)
    f = h0
    pops = 0
    while f < len(buckets):
        bucket = buckets[f]
        while bucket:
            i = bucket.pop()
            pops += 1
            if pops > cap:
                return None
            if grid[i] == 1:
                continue
            grid[i] = 1
            gi = g_plus[i]
            if i == goal:
                return gi - 1
            row, col = divmod(i, stride)
            ng = gi + 1
            if f + 2 >= len(buckets):
                buckets.extend([] for _ in range(256))
            same = buckets[f]
            away = buckets[f + 2]
            nb = i - 1
            ch = grid[nb]
            if ch == 46 or ch == 69:
                grid[nb] = 3
                g_plus[nb] = ng
                (same if col > goal_col else away).append(nb)
            elif ch == 3 and g_plus[nb] > ng:
                g_plus[nb] = ng
                (same if col > goal_col else away).append(nb)
            nb = i + 1
            ch = grid[nb]
            if ch == 46 or ch == 69:
                grid[nb] = 3
                g_plus[nb] = ng
                (same if col < goal_col else away).append(nb)
            elif ch == 3 and g_plus[nb] > ng:
                g_plus[nb] = ng
                (same if col < goal_col else away).append(nb)
            nb = i - stride
            ch = grid[nb]
            if ch == 46 or ch == 69:
                grid[nb] = 3
                g_plus[nb] = ng
                (same if row > goal_row else away).append(nb)
            elif ch == 3 and g_plus[nb] > ng:
                g_plus[nb] = ng
                (same if row > goal_row else away).append(nb)
            nb = i + stride
            ch = grid[nb]
            if ch == 46 or ch == 69:
                grid[nb] = 3
                g_plus[nb] = ng
                (same if row < goal_row else away).append(nb)
            elif ch == 3 and g_plus[nb] > ng:
                g_plus[nb] = ng
                (same if row < goal_row else away).append(nb)
        f += 2
    return -1


def _bidir(block, stride):
    """Bidirectional level BFS, smaller frontier first, corridor walks."""
    grid = _padded(block, stride)
    start = grid.find(83)
    goal = grid.find(69)
    # dist[i] = distance from S + 1, or -(distance from E + 1).
    dist = [0] * len(grid)
    grid[start] = 1
    grid[goal] = 2
    dist[start] = 1
    dist[goal] = -1
    front_a = [start]
    front_b = [goal]
    da = 0
    db = 0
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            if len(front_a) == 1:
                i = front_a[0]
                while True:
                    nxt = -1
                    cnt = 0
                    nb = i - 1
                    ch = grid[nb]
                    if ch == 46:
                        cnt = 1
                        nxt = nb
                    elif ch == 2:
                        return da - dist[nb]
                    nb = i + 1
                    ch = grid[nb]
                    if ch == 46:
                        cnt += 1
                        nxt = nb
                    elif ch == 2:
                        return da - dist[nb]
                    nb = i - stride
                    ch = grid[nb]
                    if ch == 46:
                        cnt += 1
                        nxt = nb
                    elif ch == 2:
                        return da - dist[nb]
                    nb = i + stride
                    ch = grid[nb]
                    if ch == 46:
                        cnt += 1
                        nxt = nb
                    elif ch == 2:
                        return da - dist[nb]
                    if cnt == 0:
                        return -1
                    if cnt > 1:
                        break
                    da += 1
                    grid[nxt] = 1
                    dist[nxt] = da + 1
                    i = nxt
                front_a = [i]
            da += 1
            nd = da + 1
            new_front = []
            append = new_front.append
            for i in front_a:
                nb = i - 1
                ch = grid[nb]
                if ch == 46:
                    grid[nb] = 1
                    dist[nb] = nd
                    append(nb)
                elif ch == 2:
                    return da - dist[nb] - 1
                nb = i + 1
                ch = grid[nb]
                if ch == 46:
                    grid[nb] = 1
                    dist[nb] = nd
                    append(nb)
                elif ch == 2:
                    return da - dist[nb] - 1
                nb = i - stride
                ch = grid[nb]
                if ch == 46:
                    grid[nb] = 1
                    dist[nb] = nd
                    append(nb)
                elif ch == 2:
                    return da - dist[nb] - 1
                nb = i + stride
                ch = grid[nb]
                if ch == 46:
                    grid[nb] = 1
                    dist[nb] = nd
                    append(nb)
                elif ch == 2:
                    return da - dist[nb] - 1
            front_a = new_front
        else:
            if len(front_b) == 1:
                i = front_b[0]
                while True:
                    nxt = -1
                    cnt = 0
                    nb = i - 1
                    ch = grid[nb]
                    if ch == 46:
                        cnt = 1
                        nxt = nb
                    elif ch == 1:
                        return db + dist[nb]
                    nb = i + 1
                    ch = grid[nb]
                    if ch == 46:
                        cnt += 1
                        nxt = nb
                    elif ch == 1:
                        return db + dist[nb]
                    nb = i - stride
                    ch = grid[nb]
                    if ch == 46:
                        cnt += 1
                        nxt = nb
                    elif ch == 1:
                        return db + dist[nb]
                    nb = i + stride
                    ch = grid[nb]
                    if ch == 46:
                        cnt += 1
                        nxt = nb
                    elif ch == 1:
                        return db + dist[nb]
                    if cnt == 0:
                        return -1
                    if cnt > 1:
                        break
                    db += 1
                    grid[nxt] = 2
                    dist[nxt] = -db - 1
                    i = nxt
                front_b = [i]
            db += 1
            nd = -db - 1
            new_front = []
            append = new_front.append
            for i in front_b:
                nb = i - 1
                ch = grid[nb]
                if ch == 46:
                    grid[nb] = 2
                    dist[nb] = nd
                    append(nb)
                elif ch == 1:
                    return db + dist[nb] - 1
                nb = i + 1
                ch = grid[nb]
                if ch == 46:
                    grid[nb] = 2
                    dist[nb] = nd
                    append(nb)
                elif ch == 1:
                    return db + dist[nb] - 1
                nb = i - stride
                ch = grid[nb]
                if ch == 46:
                    grid[nb] = 2
                    dist[nb] = nd
                    append(nb)
                elif ch == 1:
                    return db + dist[nb] - 1
                nb = i + stride
                ch = grid[nb]
                if ch == 46:
                    grid[nb] = 2
                    dist[nb] = nd
                    append(nb)
                elif ch == 1:
                    return db + dist[nb] - 1
            front_b = new_front
    return -1


def _solve_block(block):
    nl = block.find(b"\n")
    stride = nl + 1 if nl >= 0 else len(block) + 1
    walls = block.count(35)
    if walls == 0:
        s_row, s_col = divmod(block.find(83), stride)
        e_row, e_col = divmod(block.find(69), stride)
        return abs(s_row - e_row) + abs(s_col - e_col)
    if len(block) >= 6000 and walls * 100 <= 28 * len(block):
        answer = _astar(block, stride, walls)
        if answer is not None:
            return answer
    return _bidir(block, stride)


def solve(data):
    blocks = [b for b in data.rstrip(b"\n").split(b"\n\n") if b]
    return "".join("%d\n" % _solve_block(b) for b in blocks).encode()


def main():
    names = sorted(n for n in os.listdir("/input") if n.endswith(".in"))
    os.makedirs("/output", exist_ok=True)
    for name in names:
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        with open("/output/" + name[:-3] + ".out", "wb") as fh:
            fh.write(solve(data))


if __name__ == "__main__":
    main()
