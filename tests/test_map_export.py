import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as S
from rl.map_export import save_occupancy_map


class MapExportTest(unittest.TestCase):
    def test_occupancy_orientation_and_metadata(self):
        g = S(data=[0, 100, -1, 0], info=S(width=2, height=2, resolution=.05,
              origin=S(position=S(x=-1., y=2.), orientation=S(x=0,y=0,z=0,w=1))))
        with tempfile.TemporaryDirectory() as directory:
            image, metadata = save_occupancy_map(g, Path(directory)/'room')
            self.assertEqual(image.read_bytes(), b'P5\n2 2\n255\n' + bytes([205,254,254,0]))
            text = metadata.read_text()
            self.assertIn('resolution: 0.05', text)
            self.assertIn('origin: [-1.0, 2.0, 0.0]', text)

    def test_rejects_inconsistent_grid_shape(self):
        g = S(data=[0], info=S(width=2, height=2))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_occupancy_map(g, Path(directory)/'bad')
