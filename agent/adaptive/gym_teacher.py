from gga.protocol import Action
import numpy as np

PROBE_OPEN_S = 15.0


def coach_reads_menu(notes):
    # The Gym teacher never produces coach notes.
    return False


class GymPlayer:
    def __init__(self):
        self.reset_game()

    def reset_game(self):
        self.steps = 0
        self.last_action = 'none'
        self.player = Teacher()

    def step(self, obs, tools):
        self.steps += 1
        action = self.player.step(obs, tools)
        self.last_action = action.tool
        return action
