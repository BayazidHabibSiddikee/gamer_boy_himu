"""Additional control logic for the V2 notebook, after its QwenAgent cell."""
from collections import Counter
from gga.protocol import validate as validate_input


class GroundedCompiler(Compiler):
    """Use the native drag if the current tool schema supports it."""

    def single(self, op):
        if op['op'] == 'drag' and {'x', 'y', 'x2', 'y2'} <= self.t.props('drag'):
            x, y = self.pix(op['xy'])
            self.px, self.py = self.pix(op['xy2'])
            return Action('drag', dict(x=x, y=y, x2=self.px, y2=self.py))
        return super().single(op)

    def compile(self, ops, use_sequence):
        action = super().compile(ops, use_sequence)
        try:
            validate_input(action.tool, action.params, self.W, self.H)
            return action
        except ValueError:
            self.committed_ms = 0
            if ops:
                first = self.fallback(ops[0])
                try:
                    validate_input(first.tool, first.params, self.W, self.H)
                    return first
                except ValueError:
                    pass
            return Action('skip')


def _target_changed(old, now, xy, box, width, height):
    """Compare the two unannotated screen patches at a proposed pointer target."""
    x0, y0, x1, y1 = box or (0, 0, width, height)
    x = round((x0 + xy[0] * (x1 - x0) / 999) * (now.shape[1] - 1) / width)
    y = round((y0 + xy[1] * (y1 - y0) / 999) * (now.shape[0] - 1) / height)
    patch = np.abs(old - now)[max(0, y-2):y+3, max(0, x-3):x+4]
    return patch.size > 0 and patch.mean() > 0.105 and (patch > 0.09).mean() > 0.33


class AdaptiveQwen(QwenAgent):
    compiler_cls = GroundedCompiler
    adaptive = True

    def _new_game(self):
        super()._new_game()
        self.events = Counter()
        self.plan_screen = None
        self.plan_box = None
        self.feedback = ''
        self.recent_states = deque(maxlen=24)
        self.width, self.height = 1, 1
        self.drag_active = False
        self.held_text = ''

    def _step(self, obs, tools):
        info = obs.info or {}
        receipt = obs.last_action or {}
        # An observation shows the screen immediately BEFORE applying the
        # last reply. Do not credit a rejected reply with the following change.
        if _refusal(receipt) or receipt.get('dropped'):
            self.next_entry = None
            self.run_entry = None
            self.commit_until = -1
            self.drag_active = False
            self.events['lost_input'] += 1
        held = obs.held or {}
        self.held_text = f"keys={held.get('keys', [])}, buttons={held.get('buttons', [])}"
        if self.drag_active:
            # Native drags run for multiple grid points. Interrupting one
            # releases the mouse at the wrong square.
            if (receipt.get('ok', True) and held.get('buttons')
                    and (obs.program_left_s or 0) > 0):
                self.events['drag_kept'] += 1
                return Action('skip'), 0.0
            self.drag_active = False
        self.width, self.height = int(info.get('width') or 1), int(info.get('height') or 1)
        return super()._step(obs, tools)

    def _plan_request(self, info, el, refused):
        self.plan_screen = self.prev_small.copy()
        self.plan_box = self.box
        req = list(super()._plan_request(info, el, refused))
        req[2] += (
            '\nUse the objective in the brief to distinguish progress from animation. '
            'Compare the current HUD with the last attempt. If stuck, choose a different '
            'route or control and specify the visual result to look for. If a controller '
            'is missing the target, adjust its lead using the observed response delay. '
            'After a loss, use the last successful tactic and change the failed step.'
        )
        return tuple(req)

    def _read_advice(self, out, el, *, allow_actions=True):
        if not allow_actions:
            # Advice for a different scene must not start a new turn or
            # overwrite the actor's instructions with stale coordinates.
            self.events['scene_changed'] += 1
            self._invalidate_plan()
            return
        super()._read_advice(out, el, allow_actions=True)

    def _invalidate_plan(self):
        self.turn_hold, self.turn_ops, self.turn_until = False, None, None
        self.notes = ''
        self.plan_t = None
        self.feedback = 'The screen changed while planning. Re-read the current view before targeting.'

    def _turn_advice(self, fields):
        super()._turn_advice(fields)
        if self.turn_ops and self.plan_screen is not None:
            stale = self.plan_box != self.box
            for op in self.turn_ops:
                for key in ('xy', 'xy2'):
                    if op.get(key) is not None:
                        stale |= _target_changed(self.plan_screen, self.prev_small,
                                                 op[key], self.box, self.width, self.height)
            if stale:
                self.events['stale_pointer'] += 1
                self._invalidate_plan()
            else:
                self.feedback = ''

    def _cycle(self):
        # Require the same state AND the same outgoing action at least
        # three times. Constant steering with changing scenery is normal.
        rows = list(self.recent_states)
        for period in (2, 3, 4):
            if len(rows) < period * 3 or rows[-1][0] - rows[-period * 3][0] < 2.0:
                continue
            tail = rows[-period * 3:]
            if len({r[1] for r in tail}) < 2:
                continue
            if all(a[1] == b[1] and np.abs(a[2] - b[2]).mean() < 0.012
                   for a, b in zip(tail, tail[period:])):
                return ' / '.join(r[1] for r in tail[-period:])
        return ''

    def _looping(self):
        return super()._looping() or bool(self._cycle())

    def _warnings(self, refused, skey):
        rows = [super()._warnings(refused, skey)]
        cycle = self._cycle()
        if cycle:
            rows.append(f'Repeated route back to the same view: {cycle}. Try a different exit or target.')
        if self.feedback:
            rows.append(self.feedback)
        return '\n'.join(filter(None, rows))

    def _brief(self, info):
        return (super()._brief(info) +
                f'\nCurrent input: {self.held_text}. Estimated delay to effect: {self.lat_est:.2f}s. '
                'Aim ahead of moving targets. Use only the advertised controls.')

    def _send(self, ops, W, H, el, skey):
        if self.mode == 'act':
            self.feedback = ''
        # The protocol cannot put a wheel event inside a sequence. Send
        # the prefix, then let the next decision use an updated view.
        for index, op in enumerate(ops):
            if op['op'] == 'scroll':
                ops = ops[:index] if index else ops[:1]
                break
        if self.mode == 'repeat' and (self._looping() or any(o.get('xy') for o in ops)):
            # An unparsable actor response is weak evidence for repeating a
            # click or a drag. Let the current program finish instead.
            self.events['unsafe_repeat_avoided'] += 1
            return Action('skip')
        if self.mode in ('act', 'repeat', 'turn') and ops:
            small = self.prev_small[::3, ::3].copy()
            self.recent_states.append((el, fmt_program(ops)[:90], small))
            if self._cycle():
                self.events['cycle'] += 1
        action = super()._send(ops, W, H, el, skey)
        if action.tool == 'drag':
            self.drag_active = True
        if action.tool == 'skip':
            self.next_entry = None
        return action
