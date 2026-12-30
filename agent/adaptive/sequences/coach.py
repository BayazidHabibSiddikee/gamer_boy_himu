"""V4 changes only the planner message when an input stays down."""
from collections import Counter


class HoldAwareQwen(QwenAgent):
    def _new_game(self):
        super()._new_game()
        self.key_history = KeyHistory()
        self.events = Counter()
        self.reminder_times = []

    def _step(self, obs, tools):
        self.key_history.observe(obs.frame, obs.held or {}, obs.program, obs.last_action or {})
        return super()._step(obs, tools)

    def _plan_request(self, info, el, refused):
        request = list(super()._plan_request(info, el, refused))
        message = self.key_history.reminder(info.get('fps') or 20)
        if message:
            request[2] += '\n' + message + '\nControls: ' + str(info.get('controls', ''))
            self.events['hold_reminders'] += 1
            self.reminder_times.append(el)
        return tuple(request)
