import unittest

from audit import audit, last_input
from held_keys import KeyHistory


class TimingTests(unittest.TestCase):
    def test_replacement_on_grid(self):
        steps = [{'duration_ms':ms,'keys':keys} for ms, keys in
                 [(70,['a']),(40,[]),(70,['d']),(40,[]),(1600,['z']),(0,[])]]
        self.assertEqual(last_input(steps), (4,1600))
        row = dict(tool='sequence',params=dict(steps=steps),mode='ctl',applied_frame=12)
        skip = dict(tool='skip',applied_frame=16)
        self.assertEqual(audit([row,dict(row,applied_frame=16)])['controller_long'],1)
        self.assertNotIn('preempted',audit([row,skip,dict(row,applied_frame=20)]))

    def setUp(self):
        self.state = KeyHistory()

    def observe(self, frame, keys=('z',), **receipt):
        step = dict(keys=keys,end_frame=frame+32)
        self.state.observe(frame,step,[step],dict(ok=True,**receipt))
        return self.state.reminder(20)

    def test_continuity_and_cooldown(self):
        alerts = [t for t in range(0,1601,4) if self.observe(t)]
        self.assertEqual(alerts,[400,1600])
        self.assertFalse(self.observe(1604,()))
        self.assertEqual([t for t in range(1608,2012,4) if self.observe(t)], [2008])

    def test_gap_and_reset(self):
        for t in range(0,385,32):
            self.assertFalse(self.observe(t))
        self.assertFalse(self.observe(420))
        self.assertEqual(self.state.active['z'][0],420)
        self.observe(424,dropped=[{'code':'reload'}])
        self.assertFalse(self.state.active)
        self.observe(428)
        self.observe(4)
        self.assertFalse(self.state.active)


if __name__ == '__main__':
    unittest.main()
