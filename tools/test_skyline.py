"""Skylines of a made-up gabled house: python3 -m unittest discover -s tools"""
import math
import struct
import unittest

import numpy as np

from common import Terrain
from skyline import EYE, Skylines

FLAT = Terrain(-20000, -20000, 1000, 41, 41, [0.0] * (41 * 41))
# 20 m wide (x), 10 m deep (y), eaves 6 m, ridge 12 m along x at y = 5; the terrace is 5 m south of the wall.
HOUSE = [[(-10, 0), (10, 0), (10, 10), (-10, 10)]]


def gabled(x0=0, y0=0):
    v = [(-10, 0, 0), (10, 0, 0), (-10, 0, 6), (10, 0, 6), (-10, 5, 12), (10, 5, 12)]  # south wall and south roof
    tris = [0, 1, 3, 0, 3, 2, 2, 3, 5, 2, 5, 4]
    pos = [round(c * 10) for x, y, z in v for c in (x, z, -y)]
    data = struct.pack(f"<{len(pos)}h", *pos) + struct.pack(f"<{len(tris)}H", *tris)
    return [(x0, y0, len(v), len(tris) // 3, 16, 0, data)]


class SkylineTest(unittest.TestCase):
    def north(self, sky):
        return math.degrees((sky[0] + sky[359]) / 2)

    def test_prism(self):
        sky = Skylines([HOUSE], [12], FLAT).of(0, -5, 0)
        self.assertAlmostEqual(self.north(sky), math.degrees(math.atan2(12 - EYE, 5)), delta=0.1)

    def test_real_roof(self):
        sky = Skylines([HOUSE], [12], FLAT, ["0_0"], {"0_0"}, lambda key: gabled()).of(0, -5, 0)
        want = max(math.atan2(6 - EYE, 5), math.atan2(12 - EYE, 10))  # eaves or ridge
        self.assertAlmostEqual(self.north(sky), math.degrees(want), delta=0.1)

    def test_far_house_is_a_prism(self):
        sky = Skylines([HOUSE], [12], FLAT, ["0_0"], {"0_0"}, lambda key: self.fail("tile not needed")).of(0, -1100, 0)
        self.assertAlmostEqual(self.north(sky), math.degrees(math.atan2(12 - EYE, 1100)), delta=0.1)

    def test_landmark_only_with_its_real_roof(self):
        sky = Skylines([HOUSE], [12], FLAT, [None], {"5_5"}, None, gabled()).of(0, -5, 0)
        self.assertLess(self.north(sky), 48)
        self.assertTrue(np.all(sky >= 0))


if __name__ == "__main__":
    unittest.main()
