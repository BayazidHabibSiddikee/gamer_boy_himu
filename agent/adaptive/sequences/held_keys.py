"""Track keys observed down across consecutive input programs."""


class KeyHistory:
    def __init__(self):
        self.reset()

    def reset(self):
        self.active = {}
        self.frame = -1
        self.reminded = {}

    def observe(self, frame, held, program, receipt):
        if (frame is None or frame <= self.frame or receipt.get('dropped')
                or not receipt.get('ok') or not program):
            self.reset()
            return
        self.frame = frame
        # The first program step is the one currently applied. If its end
        # equals the next observation frame, that release can be replaced
        # at the grid boundary without ever lifting the key.
        step = program[0]
        active = {}
        for key in set(held.get('keys', ())).intersection(step.get('keys', ())):
            start, until = self.active.get(key, (frame, frame))
            if until < frame:
                start = frame
            active[key] = (start, step['end_frame'])
        self.active = active
        self.reminded = {k:t for k,t in self.reminded.items()
                         if k in active and t >= active[k][0]}

    def reminder(self, fps):
        rows = []
        for key, (start, _) in sorted(self.active.items()):
            seconds = (self.frame-start) / fps
            if seconds < 20 or (key in self.reminded and
                                self.frame-self.reminded[key] < 60*fps):
                continue
            self.reminded[key] = self.frame
            rows.append(f'{key} for {seconds:.0f}s')
        if not rows:
            return ''
        return ('Observed continuous key holds: ' + ', '.join(rows) + '. '
                'Keeping a key down across commands sends no new press. '
                'Check the controls and visible progress. For a fresh press, release '
                'the key for a frame first. Keep intentional holds if they are working.')
