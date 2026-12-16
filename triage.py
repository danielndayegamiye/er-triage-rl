"""Single-server queue simulation adapted from the ER triage course project.
Synthetic experiment only. Not for patient care.
"""
import numpy as np


ESI_ARRIVAL_PROBS = {
    1: 0.0402,
    2: 0.1680,
    3: 0.3615,
    4: 0.2878,
    5: 0.1425,
}

TRANSITION_PROBS = {
    #  ESI : (P_lwbs_lama_deceased)
    1:0.0829,
    2:0.0295,
    3:0.0794,
    4:0.1202,
    5:0.0969,
}

# ESI target door-to-doctor wait times in minutes (upper bound of acceptable range)
ESI_TARGET_WAIT = {
    1: 0,    # immediate
    2: 14,
    3: 60,
    4: 120,
    5: 1440, # up to 24 hours
}

# Approximate service time (treatment duration) in minutes
ESI_SERVICE_TIME = {
    1: 90,
    2: 75,
    3: 60,
    4: 45,
    5: 30,
}

# Weight by simulated acuity
ESI_CLINICAL_VALUE = {
    1: 10.0,
    2: 7.0,
    3: 4.0,
    4: 2.0,
    5: 1.0,
}

CAPACITY = 20


class Shift:
    """Decision epochs occur when the server is available and the queue is nonempty."""

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.clock = 0.0
        self.queue = []
        self.stats = dict(weighted_wait=0., urgent=0, late=0, treated=0,
                          reward=0., overflow=0, left=0, fallback=0)
        # Generate the same exogenous arrivals and service draws for each policy.
        self.events = []
        t = self.rng.exponential(10.)
        while t < 480:
            level = int(self.rng.choice(list(ESI_ARRIVAL_PROBS), p=list(ESI_ARRIVAL_PROBS.values())))
            duration = max(10., ESI_SERVICE_TIME[level] + self.rng.normal(0, 5))
            self.events.append((level, t, duration))
            t += self.rng.exponential(10.)
        self.events.reverse()
        self.advance()
        return self.observe()

    def advance(self):
        while self.clock < 480:
            if not self.queue:
                if not self.events:
                    self.clock = 480.
                    return
                self.clock = max(self.clock, self.events[-1][1])
            while self.events and self.events[-1][1] <= self.clock:
                if len(self.queue) < CAPACITY:
                    self.queue.append(self.events.pop())
                else:
                    self.events.pop()
                    self.stats['overflow'] += 1
            staying = []
            for item in self.queue:
                level, arrival, _ = item
                target = ESI_TARGET_WAIT[level]
                overtime = self.clock - arrival - target
                prob = TRANSITION_PROBS[level] / (1 + np.exp(-.03 * (overtime - target)))
                if overtime > 0 and self.rng.random() < prob:
                    self.stats['left'] += 1
                else:
                    staying.append(item)
            self.queue = staying
            if staying:
                return

    def observe(self):
        obs = np.zeros(61, dtype=np.float32)
        for i, (level, arrival, _) in enumerate(self.queue):
            obs[3*i:3*i+3] = ((level-1)/4, min(1., (self.clock-arrival)/480), 1.)
        obs[-1] = self.clock >= 480
        return obs

    def step(self, index):
        if self.clock >= 480:
            return self.observe(), 0., True
        if not 0 <= index < len(self.queue):
            self.stats['fallback'] += 1
            index = min(range(len(self.queue)), key=lambda i: self.queue[i][0])
        level, arrival, duration = self.queue.pop(index)
        wait = self.clock - arrival
        self.stats['treated'] += 1
        self.stats['weighted_wait'] += wait * ESI_CLINICAL_VALUE[level]
        if level <= 2:
            self.stats['urgent'] += 1
            self.stats['late'] += int(wait > ESI_TARGET_WAIT[level])
        reward = 0.
        for k, start, _ in self.queue:
            delay = self.clock - start
            risk = TRANSITION_PROBS[k] / (1 + np.exp(-.03 * (delay - ESI_TARGET_WAIT[k])))
            reward -= risk + .01 * delay
        self.stats['reward'] += reward
        self.clock += duration
        self.advance()
        return self.observe(), float(reward), self.clock >= 480


def evaluate(policy, episodes=100, seed=123):
    rows = []
    for n in range(episodes):
        shift = Shift()
        obs = shift.reset(seed+n)
        while shift.clock < 480:
            obs, _, _ = shift.step(policy(obs))
        rows.append(shift.stats)
    result = {k: round(float(np.mean([row[k] for row in rows])), 3) for k in rows[0]}
    urgent = sum(row['urgent'] for row in rows)
    result['late_fraction'] = round(sum(row['late'] for row in rows)/urgent, 4) if urgent else None
    return result


def highest(obs):
    slots = obs[:-1].reshape(-1, 3)
    return int(np.argmin(np.where(slots[:, 2], slots[:, 0], 2.)))


def longest(obs):
    return 0  # Queue stays in arrival order.


if __name__ == '__main__':
    for rule in (highest, longest):
        print(rule.__name__, evaluate(rule))
