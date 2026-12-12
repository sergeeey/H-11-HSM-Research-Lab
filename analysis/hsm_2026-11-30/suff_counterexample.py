"""Sufficiency counterexample, exact (Fractions). Finite model.
Hidden state x in {G,B}, prior P(B)=1/2. Action u in {0,1} (0 = keep, 1 = diagnose-and-repair).
Loss Y: x=B and u=0 -> loss 1 (damage unrepaired); x=G and u=1 -> loss 1/2 (unnecessary cost); else 0.
Candidate feature S = logged action (what the operator chose), observed in the archive.
Logging policy (passive data): u = x with probability 1 (operator always acted on the true state).
Predictive sufficiency (P): E[Y | S] under logging equals E[Y | x, S] -> S predicts Y as well as x does.
Control sufficiency (U): an optimal policy that uses only S achieves the optimal value over all policies (x-based).
Functional sufficiency (F): the set of achievable outcomes using S equals the one using x.
Evaluate each under (i) the logging regime and (ii) the interventional regime (u chosen by the controller).
"""
from fractions import Fraction as Fr
from itertools import product

PB = Fr(1, 2)
X = ['G', 'B']
def loss(x, u):
    if x == 'B' and u == 0:
        return Fr(1)
    if x == 'G' and u == 1:
        return Fr(1, 2)
    return Fr(0)

# (i) logging regime: u = x deterministically
def E_loss_logged_given_S(s):
    # S = u = x under logging, so conditional on S=s the state is s
    x = 'B' if s == 1 else 'G'
    return loss(x, s)
def E_loss_logged_given_X(x):
    return loss(x, 1 if x == 'B' else 0)

# P check under logging: does S carry the same predictive information as x for Y?
P_ok = all(E_loss_logged_given_S(s) == E_loss_logged_given_X(('B' if s == 1 else 'G')) for s in (0, 1))
print("P (logging, S=u): E[Y|S] equals E[Y|x] for S=0,1 :", P_ok)

# U: best value using S = u under interventional regime
# Interventional regime: controller chooses u without seeing x -> S carries no info about x
def value_policy_given(f):  # f maps observation -> action; observation = x (full) or S (use u only)
    return sum(PB if x == 'B' else 1 - PB for x in ['G']) and None

# Full-information optimal: choose u=1 if x=B else 0 (loss 0)
full_value = sum((PB if x == 'B' else 1 - PB) * loss(x, 1 if x == 'B' else 0) for x in X)
# S-only policy in the intervened world: S = u, chooses u independently of x. Best constant u:
best_const = min(
    sum((PB if x == 'B' else 1 - PB) * loss(x, u) for x in X) for u in (0, 1))
print("full-information expected loss:", full_value)
print("best S-only (constant) expected loss (interventional):", best_const)
U_ok = (best_const == full_value)
print("U (interventional, S = logged action only): sufficient?", U_ok)

# Predictive sufficiency did not require that S is a policy-free state; it is a passive-data statement.
print("Gap P-to-U:", best_const - full_value)
