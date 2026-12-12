"""Event-based diagnosis for the family (02.12.2026).
Family (s, alpha, beta, gD): G stays s; G->D1 (1-s); D1->G alpha p; D1->D2 beta p; D1 stays; D2->D1 gD p^2; D2 stays.
Event E_T: first return to G after the initial exit, within horizon T. Limit (T=u/p): Q(u) = alpha/(alpha+beta) (1-exp(-(alpha+beta) u)).
Checks:
 (Q) exact Q_T(p) from D1 with absorbing G (matches the limit; reproduces 0.43232558 and 0.31675365 at p=1e-4, T=1e4)
 (KL) per-step KL from D1 and D2 under beta->lam beta, gD->lam gD: D_A = beta p (lam-1-ln lam), D_B = gD p^2 (lam-1-ln lam)
 (N,L) two-sample detection of lam=2 with a binary event: N ~ 4 Q(1-Q)/dQ^2 (2-sigma convention used earlier),
       total duration L = N * E[min(tau, T)] from D1 (tau = absorption time), versus the single-time protocol L ~ 59/p^2
 (LB) chain-rule information: K_traj = E[sum_{t<min(tau,T)} D_{X_t}] and the Omega(1/p) lower bound on total duration
      L >= c/(K_traj/E[len]) with c = 2 (2-sigma convention): ratio L/L_lower reported
"""

import numpy as np

s = 0.5


def chain(p, al, be, ga, lam=1.0):
    bb = lam * be
    gg = lam * ga
    return np.array(
        [[s, 1 - s, 0.0], [al * p, 1 - (al + bb) * p, bb * p], [0.0, gg * p * p, 1 - gg * p * p]]
    )


def Q_exact(p, T, al, be, ga):
    """Probability that from D1 the chain hits G within T steps (absorbing G)."""
    M = chain(p, al, be, ga)
    v = np.array([0.0, 1.0, 0.0])  # start in D1
    hit = 0.0
    for _ in range(T):
        new = v @ M
        hit += new[0]
        v = np.array([0.0, new[1], new[2]])  # remove mass that hit G
    return hit


def Q_limit(u, al, be):
    return al / (al + be) * (1 - np.exp(-(al + be) * u))


print("(Q) limit vs exact at p=1e-4, T=1e4 (u=1):")
for al, be, ga in [(1.0, 1.0, 1.0), (1.0, 2.0, 1.0), (1.0, 2.0, 2.0)]:
    q = Q_exact(1e-4, 10000, al, be, ga)
    print(f"   alpha={al}, beta={be}, gD={ga}: exact={q:.8f}, limit={Q_limit(1.0, al, be):.8f}")

print("(KL) per-step divergence check (lam=2, p=0.01):")
p, lam = 0.01, 2.0
be = 1.0
ga = 1.0
al = 1.0
PA = np.array([al * p, 1 - (al + be) * p, be * p])
QA = np.array([al * p, 1 - (al + lam * be) * p, lam * be * p])
kl_A = float(np.sum(PA * np.log(PA / QA)))
print(f"   KL_A={kl_A:.6e} vs beta p (lam-1-ln lam)={be * p * (lam - 1 - np.log(lam)):.6e}")
PB = np.array([ga * p * p, 1 - ga * p * p])
QB = np.array([lam * ga * p * p, 1 - lam * ga * p * p])
kl_B = float(np.sum(PB * np.log(PB / QB)))
print(f"   KL_B={kl_B:.6e} vs gD p^2 (lam-1-ln lam)={ga * p * p * (lam - 1 - np.log(lam)):.6e}")


def event_stats(p, T, al, be, ga, lam=1.0):
    """Expected duration E[min(tau,T)] and expected occupation of A and B until absorption/horizon, from D1."""
    M = chain(p, al, be, ga)
    Mbase = M.copy()
    # transient part: states D1, D2 (G absorbing for the event)
    Mt = M[1:, 1:]
    v = np.array([1.0, 0.0])  # start D1
    dur = 0.0
    occA = 0.0
    occB = 0.0
    for _ in range(T):
        dur += v.sum()
        occA += v[0]
        occB += v[1]
        v = v @ Mt
    return dur, occA, occB


def KL_stopped(p, T, al, be, ga, lam=2.0):
    """Expected KL accumulated before the event under the null (lam=1) for the lam=2 alternative."""
    dur, occA, occB = event_stats(p, T, al, be, ga)
    dA = be * p * (lam - 1 - np.log(lam))
    dB = ga * p * p * (lam - 1 - np.log(lam))
    return dur, dA * occA + dB * occB


print(
    "(N,L,LB) event protocol vs lower bound (lam=2, al=1, be=1, ga=1), T = u/p with u=1 (horizon 1/p) and u=3:"
)
for u in (1.0, 3.0):
    for p in (1e-2, 1e-3, 1e-4):
        T = int(round(u / p))
        q1 = Q_limit(u, al, be)
        q2 = Q_limit(u, al, 2 * be)
        dQ = q1 - q2
        N = 4 * (q1 * (1 - q1) + q2 * (1 - q2)) / 2 / dQ**2
        dur, Kst = KL_stopped(p, T, al, be, ga)
        L_event = N * dur
        K_per_traj = Kst
        # chain-rule lower bound: need total KL >= 2 (2-sigma) => N_LB = 2/K_per_traj, L_LB = N_LB * dur
        L_LB = (2.0 / K_per_traj) * dur
        print(
            f"   u={u}, p={p:.0e}, T={T}: dQ={dQ:.4f}, N_event={N:.1f}, E[len]={dur:.1f}, L_event={L_event:.3e}, "
            f"KL/traj={K_per_traj:.3e}, L_LB={L_LB:.3e}, ratio={L_event / L_LB:.3f}, L_event*p={L_event * p:.3e}"
        )
