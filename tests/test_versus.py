"""versus.py: how good is a 2v2 agent? It plays matches against random buttons."""
import numpy as np

import versus


class CountingGame:
    """Two matches of 5 moves. Pressing 1 earns your team a point and costs the other team one."""

    num_envs = 8

    class action_space:
        sample = staticmethod(lambda: 0)  # "random" players always press 0 here, so the result is exact

    def reset(self):
        self.moves = 0
        return np.zeros((8, 1))

    def step(self, buttons):
        self.moves += 1
        pressed = np.asarray(buttons).reshape(2, 4)
        lead = pressed[:, 0] + pressed[:, 2] - pressed[:, 1] - pressed[:, 3]
        points = np.stack([lead, -lead, lead, -lead], axis=1).reshape(-1)
        return np.zeros((8, 1)), points, np.full(8, self.moves % 5 == 0), [{}] * 8


class AlwaysPressesOne:
    def predict(self, pictures):
        return np.ones(len(pictures), int), None


def test_the_agent_gets_its_own_points_whichever_team_it_plays_for():
    assert versus.play_off(CountingGame(), AlwaysPressesOne()).tolist() == [10, 10]  # 2 players x 5 moves
