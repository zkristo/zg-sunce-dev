"""Terraces drawn in OpenStreetMap, matched to cafés: python3 -m unittest discover -s tools"""
import unittest

from build_cafes import match_terraces, ring_distance, ring_spot
from common import Index

SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]


class Terraces(unittest.TestCase):
    def test_distance_is_zero_inside_and_measured_to_the_edge_outside(self):
        self.assertEqual(ring_distance(5, 5, SQUARE), 0)
        self.assertEqual(ring_distance(13, 5, SQUARE), 3)
        self.assertEqual(ring_distance(3, 4, [(0, 0)]), 5)

    def test_a_terrace_goes_to_the_closest_place_only(self):
        self.assertEqual(match_terraces([(15, 5), (12, 5)], [SQUARE]), {1: SQUARE})

    def test_a_place_keeps_its_closest_terrace(self):
        far = [(x + 20, y) for x, y in SQUARE]
        self.assertEqual(match_terraces([(12, 5)], [far, SQUARE]), {0: SQUARE})

    def test_too_far_away(self):
        self.assertEqual(match_terraces([(36, 5)], [SQUARE]), {})

    def test_spot_is_the_middle_of_an_open_terrace(self):
        index = Index([[[(-20, -20), (-2, -20), (-2, 30), (-20, 30)]]])
        self.assertEqual(ring_spot(index, SQUARE), (5, 5))

    def test_spot_is_in_the_open_part_of_the_terrace(self):
        index = Index([[[(-20, -20), (6, -20), (6, 30), (-20, 30)]]])
        x, y = ring_spot(index, SQUARE)
        self.assertGreater(x, 9)
        self.assertTrue(0 < y < 10)

    def test_no_spot_under_a_building(self):
        index = Index([[[(-20, -20), (30, -20), (30, 30), (-20, 30)]]])
        self.assertIsNone(ring_spot(index, SQUARE))


if __name__ == "__main__":
    unittest.main()
