import unittest
from types import SimpleNamespace as S
import numpy as np
from rl.features import scan_features, known_keys, local_patch


def grid(data, w, h, x=0, y=0, q=None):
    return S(data=data, info=S(width=w, height=h, resolution=1., origin=S(
        position=S(x=x, y=y), orientation=q or S(x=0,y=0,z=0,w=1))))


class FeaturesTest(unittest.TestCase):
    def test_scan_invalid_and_infinite(self):
        rays = [float('inf')]*181
        rays[50] = float('nan')
        rays[80] = .1
        sectors, minimum = scan_features(rays, .15, 2.)
        self.assertEqual(sectors.shape, (36,))
        self.assertTrue(np.isfinite(sectors).all())
        self.assertEqual(minimum, 0.)
        self.assertEqual(sectors.max(), 1.)

    def test_map_resize_does_not_reward_old_cells(self):
        old = grid([0,100],2,1)
        grown = grid([-1,0,100],3,1,x=-1)
        self.assertEqual(known_keys(old), known_keys(grown))
        self.assertEqual(len(known_keys(grid([0,0,100],3,1,x=-1))-known_keys(old)), 1)

    def test_rotation(self):
        rotated = grid([0],1,1,q=S(x=0,y=0,z=1,w=0))
        self.assertEqual(known_keys(rotated), {(-1,-1)})

    def test_patch_and_bounds(self):
        g = grid([0,-1,100,0],2,2)
        self.assertEqual(local_patch(g,.5,.5,0,size=1)[0], -1.)
        self.assertEqual(local_patch(g,1.5,.5,0,size=1)[0], 0.)
        self.assertEqual(local_patch(g,.5,1.5,0,size=1)[0], 1.)
        self.assertEqual(local_patch(g,10.,10.,0,size=1)[0], 0.)


if __name__ == '__main__':
    unittest.main()
