"""Functional sufficiency (F) check, exact enumeration.

Model: hidden state x in {G, B}. Observation S in {0, 1} is produced from x by a channel
that is either noiseless (S = 1 if x = B else 0) or ambiguous (S = 0 for both x).
Action u in {0, 1}. Correct action: u = 1 if x = B else 0. Outcome a(x, u) = 1 if u is correct, else 0.

Guaranteed (worst-case over the states compatible with the observation) achievable value:
  - x-policy  pi: x -> u   (full information)
  - S-policy  pi: S -> u   (observation only)
Guaranteed profile of a policy = min over x in X of a(x, pi(observation(x))).

F (functional sufficiency of S) := the set of guaranteed achievable profiles using S
equals the set using x.

Output: for each channel, the two guaranteed sets and whether F holds.
"""

from itertools import product

X = ["G", "B"]


def correct(x):
    return 1 if x == "B" else 0


def a(x, u):
    return 1 if u == correct(x) else 0


def channel_noiseless(x):
    return 1 if x == "B" else 0


def channel_ambiguous(x):
    return 0  # S carries no information


def guaranteed_set(obs_map, policies_on_obs):
    """Set of guaranteed profiles (single coordinate here: worst-case correctness)."""
    profiles = set()
    for pol in policies_on_obs:
        vals = []
        for x in X:
            s = obs_map(x)
            u = pol[s]
            vals.append(a(x, u))
        profiles.add(min(vals))
    return profiles


def all_policies_on_obs():
    # policy = (u for S=0, u for S=1)
    return [dict(zip((0, 1), bits)) for bits in product((0, 1), repeat=2)]


def x_policies():
    # policy = u for x in X; x-policy defined on the true state directly
    return [dict(zip(X, bits)) for bits in product((0, 1), repeat=2)]


def guaranteed_x():
    profiles = set()
    for pol in x_policies():
        profiles.add(min(a(x, pol[x]) for x in X))
    return profiles


Gx = guaranteed_x()
for name, ch in [("noiseless", channel_noiseless), ("ambiguous", channel_ambiguous)]:
    Gs = guaranteed_set(ch, all_policies_on_obs())
    print(
        f"{name}: guaranteed(S) = {sorted(Gs)}, guaranteed(x) = {sorted(Gx)}, F holds: {Gs == Gx}"
    )
