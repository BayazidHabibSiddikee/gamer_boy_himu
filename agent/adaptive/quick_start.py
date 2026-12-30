"""V3 opening policy, loaded after the original Agent wrapper."""


class QuickStartAgent(Agent):
    """Bound the start attempts, then let Qwen handle menus."""

    def _menu_state(self, obs, scene):
        # A click-first sweep reaches the center on the sixth attempt.
        # For key-first openings keep three attempts. A probe is sent every
        # two steps and only the second following frame can show its effect.
        click_first = self.candidates and self.candidates[0].kind == 'click'
        limit = 6 if click_first else 3
        handoff_step = 2 * (limit + 1)
        # Once the model has taken over, even a similar-looking screen may
        # be a board or a running drag. Never insert another automatic click.
        if self.gemma.steps or self.steps >= handoff_step or obs.elapsed_s >= handoff_step / 5:
            self.on_menu = False
            self.menu_now = None
            return
        super()._menu_state(obs, scene)
