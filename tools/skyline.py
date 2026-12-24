"""Skylines of café terraces, so the app can tell sun from building and terrain shade without 3D tests.

For every café and every 1° of compass direction this finds the highest angle above the horizon that a building
roof or the ground reaches, seen from the terrace (EYE m above the ground). The sun is blocked when its altitude
is below the skyline in its direction. This gives the same answer as casting a ray at the sun, just worked out once
here instead of in every visitor's browser. Buildings within DETAIL_RANGE are the detailed models the map shows (real
roofs): seen from the terrace, a triangle is always highest on one of its edges, so the edges are enough. Buildings
further away are prisms as high as their ridge (a few metres of roof are below the 0.5° steps there).

Used by build_cafes.py. Needs numpy.
"""
import base64
import functools
import math

import numpy as np

EYE = 1.2  # m above the ground, as in app.js
BINS = 360  # compass directions, 1° each; bin k covers k°..k+1°, measured clockwise from north
STEPS_PER_DEGREE = 2  # stored as round(angle × 2) in one byte: 0.5° steps up to 127.5°
BUILDING_RANGE = 3000  # m
DETAIL_RANGE = 1000  # m: chunks closer than this count with their real roofs
CHUNK = 600  # m, the map's building chunks
MIN_ANGLE = math.radians(0.5)  # buildings lower than this as seen from the terrace are skipped early
CELL = 250  # m, grid for finding nearby walls
TERRAIN_RANGE = 15000  # m


def _terrain_samples():
    """Distances along each direction at which the terrain is sampled: dense near the terrace, sparse far away."""
    d, out = 5.0, []
    while d < TERRAIN_RANGE:
        out.append(d)
        d += 5 if d < 200 else 20 if d < 1000 else d * 0.02
    return np.array(out)


def mesh_edges(meshes):
    """Edges of detailed building meshes (common.load_tile), each once: [ax, ay, az, bx, by, bz] in local m."""
    out = [np.empty((0, 6), np.float32)]
    for x0, y0, n_verts, n_tris, bits, at, data in meshes:
        pos = np.frombuffer(data, "<i2", n_verts * 3, at).reshape(-1, 3).astype(np.float32) / 10  # x, height, -y
        p = np.stack([pos[:, 0] + x0 / 10, y0 / 10 - pos[:, 2], pos[:, 1]], axis=1)
        after = at + (n_verts * 6 + 3) // 4 * 4
        t = np.frombuffer(data, "<u4" if bits == 32 else "<u2", n_tris * 3, after).reshape(-1, 3).astype(np.int64)
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        e = np.unique(e[:, 0] * n_verts + e[:, 1])
        out.append(np.concatenate([p[e // n_verts], p[e % n_verts]], axis=1).astype(np.float32))
    return np.concatenate(out)


class Skylines:
    def __init__(self, parts, tops, terrain, chunks=None, tiles=(), load_tile=None, landmarks=()):
        """parts: footprints as lists of rings of (x, y) in m; tops: roof height per part (same datum as terrain).

        For real roofs: chunks: map chunk "i_j" per part (None: landmark); tiles: the chunks that have a detailed
        tile; load_tile(key): its meshes; landmarks: the landmark buildings' meshes. Without them, prisms only."""
        self.tiles = {key: k for k, key in enumerate(sorted(tiles))}
        self.tile_edges = functools.lru_cache(maxsize=100)(lambda key: mesh_edges(load_tile(key)))
        self.landmarks = mesh_edges(landmarks)
        ax, ay, bx, by, top, chunk = [], [], [], [], [], []
        for p, (rings, t) in enumerate(zip(parts, tops)):
            if tiles and chunks[p] is None:
                continue  # a landmark: always with its real roof
            c = self.tiles.get(chunks[p], -1) if tiles else -1
            for ring in rings:
                for i in range(len(ring)):
                    (x0, y0), (x1, y1) = ring[i - 1], ring[i]
                    ax.append(x0), ay.append(y0), bx.append(x1), by.append(y1), top.append(t), chunk.append(c)
        self.ax, self.ay, self.bx, self.by, self.top = (np.array(v, float) for v in (ax, ay, bx, by, top))
        self.chunk = np.array(chunk, np.int64)  # number of the detailed tile that has this wall's building, or -1
        mx, my = (self.ax + self.bx) / 2, (self.ay + self.by) / 2
        cells = np.floor(mx / CELL).astype(np.int64) * 100000 + np.floor(my / CELL).astype(np.int64)
        order = np.argsort(cells, kind="stable")
        keys, starts = np.unique(cells[order], return_index=True)
        ends = np.append(starts[1:], len(order))
        self.grid = {int(k): order[s:e] for k, s, e in zip(keys, starts, ends)}

        self.terrain = terrain
        self.h = np.array(terrain.h).reshape(terrain.ny, terrain.nx)
        self.samples = _terrain_samples()
        centres = np.radians(np.arange(BINS) + 0.5)
        self.dir_e, self.dir_n = np.sin(centres), np.cos(centres)

    def _terrain_at(self, x, y):
        """Height of the terrain mesh itself (its triangles), as terrainAt() in app.js."""
        t = self.terrain
        fx = np.clip((x - t.x0) / t.cell, 0, t.nx - 1.001)
        fy = np.clip((y - t.y0) / t.cell, 0, t.ny - 1.001)
        i, j = fx.astype(np.int64), fy.astype(np.int64)
        tx, ty = fx - i, fy - j
        a, b = self.h[j, i], self.h[j, i + 1]
        c, d = self.h[j + 1, i], self.h[j + 1, i + 1]
        return np.where(tx >= ty, a + (b - a) * tx + (d - b) * ty, a + (d - c) * tx + (c - a) * ty)

    def of(self, x, y, z):
        """Skyline (radians per bin) of a terrace at (x, y) whose ground is at height z."""
        eye = z + EYE
        sky = np.zeros(BINS)

        # Terrain: sample along the centre ray of every bin.
        px = x + np.outer(self.dir_e, self.samples)
        py = y + np.outer(self.dir_n, self.samples)
        t = self.terrain
        inside = (px >= t.x0) & (px <= t.x0 + (t.nx - 1) * t.cell) & (py >= t.y0) & (py <= t.y0 + (t.ny - 1) * t.cell)
        ang = np.where(inside, np.arctan2(self._terrain_at(px, py) - eye, self.samples), -1.0)
        sky = np.maximum(sky, ang.max(axis=1))

        # Detailed buildings nearby and the landmarks.
        self._raise(sky, *(self.landmarks - np.float32([x, y, eye, x, y, eye])).T)
        detailed = []
        reach = DETAIL_RANGE // CHUNK + 1
        ci, cj = math.floor(x / CHUNK), math.floor(y / CHUNK)
        for i in range(ci - reach, ci + reach + 1):
            for j in range(cj - reach, cj + reach + 1):
                key = f"{i}_{j}"
                away = math.hypot(max(i * CHUNK - x, 0, x - (i + 1) * CHUNK), max(j * CHUNK - y, 0, y - (j + 1) * CHUNK))
                if key in self.tiles and away < DETAIL_RANGE:
                    detailed.append(self.tiles[key])
                    self._raise(sky, *(self.tile_edges(key) - np.float32([x, y, eye, x, y, eye])).T)

        # The other buildings: walls within range.
        reach = BUILDING_RANGE // CELL + 1
        ci, cj = math.floor(x / CELL), math.floor(y / CELL)
        idx = [self.grid[k] for di in range(-reach, reach + 1) for dj in range(-reach, reach + 1)
               if (k := (ci + di) * 100000 + cj + dj) in self.grid]
        if idx:
            idx = np.concatenate(idx)
            idx = idx[~np.isin(self.chunk[idx], detailed)]
            rise = self.top[idx] - eye
            self._raise(sky, self.ax[idx] - x, self.ay[idx] - y, rise, self.bx[idx] - x, self.by[idx] - y, rise)
        return sky

    def _raise(self, sky, ax, ay, az, bx, by, bz):
        """Raise the skyline to edges from a to b (m from the eye), each met by the centre rays of the bins it covers."""
        half = np.hypot(bx - ax, by - ay) / 2
        near = np.maximum(np.hypot((ax + bx) / 2, (ay + by) / 2) - half, 0.1)
        rise = np.maximum(az, bz)
        keep = (rise > 0) & (near < BUILDING_RANGE) & (np.arctan2(rise, near) > MIN_ANGLE)
        ax, ay, az, bx, by, bz = (v[keep].astype(float) for v in (ax, ay, az, bx, by, bz))

        az_a = np.degrees(np.arctan2(ax, ay)) % 360
        az_b = np.degrees(np.arctan2(bx, by)) % 360
        delta = (az_b - az_a + 540) % 360 - 180
        lo = np.where(delta > 0, az_a, az_b)
        first = np.ceil(lo - 0.5).astype(np.int64)
        count = np.floor(lo + np.abs(delta) - 0.5).astype(np.int64) - first + 1
        has = count > 0
        if not has.any():
            return
        e = np.repeat(np.nonzero(has)[0], count[has])
        k = np.repeat(first[has], count[has]) + (np.arange(len(e)) - np.repeat(np.cumsum(count[has]) - count[has], count[has]))
        k %= BINS
        de, dn = self.dir_e[k], self.dir_n[k]
        ex, ey = bx[e] - ax[e], by[e] - ay[e]
        denom = de * ey - dn * ex
        ok = np.abs(denom) > 1e-12
        safe = np.where(ok, denom, 1.0)
        dist = (ax[e] * ey - ay[e] * ex) / safe  # along the ray
        s = (ax[e] * dn - ay[e] * de) / safe  # along the edge
        ok &= (dist > 0) & (s >= -1e-9) & (s <= 1 + 1e-9)
        height = az[e] + (bz[e] - az[e]) * s
        np.maximum.at(sky, k[ok], np.arctan2(height[ok], dist[ok]))


def encode(sky):
    """One byte per bin, round(angle in degrees × 2), as base64 for cafes.json."""
    steps = np.clip(np.round(np.degrees(np.maximum(sky, 0)) * STEPS_PER_DEGREE), 0, 255).astype(np.uint8)
    return base64.b64encode(steps.tobytes()).decode()


def encode_delta(sky):
    """360 bytes (one per degree): modular delta of round(angle in degrees × 2), for cafes.sky.bin."""
    steps = np.clip(np.round(np.degrees(np.maximum(sky, 0)) * STEPS_PER_DEGREE), 0, 255).astype(np.uint8)
    delta = np.empty_like(steps)
    delta[0] = steps[0]
    delta[1:] = (steps[1:].astype(np.int16) - steps[:-1].astype(np.int16)) & 255
    return delta.tobytes()
