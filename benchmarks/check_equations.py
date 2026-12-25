"""Which equations does the lattice Boltzmann kernel solve? Exact algebra, no simulation.

Rebuilds the lattice, equilibrium and collision of shaders/lattice.glsl and step.comp
symbolically and derives the macroscopic equations (Chapman-Enskog, first order).
Needs sympy. Exits with 1 if a check fails.
"""
import re, sys, itertools
from pathlib import Path
import sympy as sp

src = (Path(__file__).parent.parent / "shaders" / "lattice.glsl").read_text(encoding="utf-8")
# The velocity set is read from the shader itself, so a typo there fails here.
body = re.search(r"const ivec3 C\[19\].*?;", src, re.S).group(0)
C = [tuple(int(v) for v in m) for m in re.findall(r"ivec3\(\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\)", body)]
R = sp.Rational
W = [R(1, 3) if c == (0, 0, 0) else R(1, 18) if sum(map(abs, c)) == 1 else R(1, 36) for c in C]
cs2 = R(1, 3)
rho, ux, uy, uz, tau = sp.symbols("rho u_x u_y u_z tau", positive=True)
u = (ux, uy, uz)
X = range(3)
d = lambda a, b: 1 if a == b else 0
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")


def mom(f, *ix):
    return sp.expand(sum(f[q] * sp.prod([C[q][i] for i in ix]) for q in range(19)))


print("Lattice")
check("19 distinct velocities, i+1 opposite to i for odd i",
      len(set(C)) == 19 and all(tuple(-v for v in C[i]) == C[i + 1] for i in range(1, 19, 2)))
check("weights sum to 1, odd moments vanish", sum(W) == 1 and all(mom(W, a) == 0 for a in X)
      and all(mom(W, a, b, c) == 0 for a, b, c in itertools.product(X, repeat=3)))
check("second moment cs^2 delta, cs^2 = 1/3", all(mom(W, a, b) == cs2 * d(a, b) for a in X for b in X))
check("fourth moment isotropic", all(mom(W, a, b, c, e) == cs2**2 * (d(a, b) * d(c, e) + d(a, c) * d(b, e) + d(a, e) * d(b, c))
                                     for a, b, c, e in itertools.product(X, repeat=4)))


def hermite3(c):
    c2 = [v * v - cs2 for v in c]
    x, y, z = c
    xxy, yzz, xzz, xyy, yyz, xxz = y * c2[0], y * c2[2], x * c2[2], x * c2[1], z * c2[1], z * c2[0]
    return (xxy + yzz, xzz + xyy, yyz + xxz), (xxy - yzz, xzz - xyy, yyz - xxz)


def combos(a):  # a(i, j, k): symmetric tensor
    p = (a(0, 0, 1), a(0, 2, 2), a(1, 1, 2)); m = (a(1, 2, 2), a(0, 1, 1), a(0, 0, 2))
    return [p[i] + m[i] for i in X], [p[i] - m[i] for i in X]


def third(q, a):
    hp, hm = hermite3(C[q])
    ap, am = combos(a)
    return R(27, 2) * sum(h * v for h, v in zip(hp, ap)) + R(9, 2) * sum(h * v for h, v in zip(hm, am))


uu = sum(v * v for v in u)
feq = []
for q in range(19):
    cu = sum(c * v for c, v in zip(C[q], u))
    feq.append(W[q] * (rho * (1 + 3 * cu + R(9, 2) * cu**2 - R(3, 2) * uu) + third(q, lambda i, j, k: rho * u[i] * u[j] * u[k])))

print("Equilibrium")
check("mass and momentum exact", mom(feq) == rho and all(sp.expand(mom(feq, a) - rho * u[a]) == 0 for a in X))
check("momentum flux rho u u + p I exactly, p = rho/3 (isothermal ideal gas)",
      all(sp.expand(mom(feq, a, b) - rho * u[a] * u[b] - rho * cs2 * d(a, b)) == 0 for a in X for b in X))
defect = {}
for a, b, c in itertools.combinations_with_replacement(X, 3):
    exact = rho * u[a] * u[b] * u[c] + cs2 * rho * (u[a] * d(b, c) + u[b] * d(a, c) + u[c] * d(a, b))
    e = sp.expand(mom(feq, a, b, c) - exact)
    if e != 0:
        defect[(a, b, c)] = e
names = "xyz"
print("        third moment, terms that differ from Maxwell-Boltzmann:")
for k, v in defect.items():
    print(f"          Q_{''.join(names[i] for i in k)}: {v}")
check("the only errors are cubic in u: Q_aaa and Q_xyz (D3Q19 cannot carry them)",
      set(defect) == {(0, 0, 0), (1, 1, 1), (2, 2, 2), (0, 1, 2)}
      and all(sp.expand(v + rho * sp.prod([u[i] for i in k])) == 0 for k, v in defect.items()))

print("Collision")
P = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"P_{names[min(i, j)]}{names[max(i, j)]}"))
f1 = []
for q in range(19):
    h2 = sum((C[q][i] * C[q][j] - cs2 * d(i, j)) * P[i, j] for i in X for j in X)
    f1.append(W[q] * (R(9, 2) * h2 + third(q, lambda i, j, k: u[i] * P[j, k] + u[j] * P[i, k] + u[k] * P[i, j])))
check("rebuilt non-equilibrium part carries no mass or momentum",
      mom(f1) == 0 and all(mom(f1, a) == 0 for a in X))
check("and exactly the stress it was given", all(sp.expand(mom(f1, a, b) - P[a, b]) == 0 for a in X for b in X))

print("Macroscopic equations (Chapman-Enskog)")
# Stress P1 = -tau [d_t Peq_ab + d_c Q_abc], time derivatives from the Euler equations.
x = sp.symbols("x y z")
r = sp.Function("rho")(*x)
U = [sp.Function(f"u_{n}")(*x) for n in names]
D = lambda f, i: sp.diff(f, x[i])
rt = -sum(D(r * U[i], i) for i in X)
Ut = [-sum(U[i] * D(U[a], i) for i in X) - cs2 * D(r, a) / r for a in X]
sub = dict(zip((rho, *u), (r, *U)))
res = {}
for a, b in itertools.combinations_with_replacement(X, 2):
    dt = rt * U[a] * U[b] + r * (Ut[a] * U[b] + U[a] * Ut[b]) + cs2 * d(a, b) * rt
    s = -tau * (dt + sum(D(mom(feq, a, b, c).subs(sub, simultaneous=True), c) for c in X))
    newton = -tau * cs2 * r * (D(U[a], b) + D(U[b], a))
    cubic = -tau * sum(D(defect[tuple(sorted((a, b, c)))].subs(sub, simultaneous=True), c)
                       for c in X if tuple(sorted((a, b, c))) in defect)
    res[(a, b)] = sp.simplify(sp.expand(s - newton - cubic))
check("viscous stress = rho nu (grad u + grad u^T), nu = (tau - 1/2)/3, plus d(rho u u u) from the defect above",
      all(v == 0 for v in res.values()))
# grad u + grad u^T has trace 2 div u; a monatomic gas removes it (Stokes' hypothesis).
print("        no -2/3 div u term: bulk viscosity 2/3 rho nu, not the zero of Stokes' hypothesis")
t0, C2, Q = sp.symbols("tau_0 C2 Q", positive=True)
S = Q / (2 * rho * cs2 * tau)
root = (t0 + sp.sqrt(t0**2 + 18 * sp.sqrt(2) * C2 * Q / rho)) / 2
check("Smagorinsky closure: tau solves tau = tau0 + 3 C^2 sqrt(2 S:S)",
      sp.simplify((root - t0) - (3 * C2 * sp.sqrt(2) * S).subs(tau, root)) == 0)
check("its constant in the shader (25.45584412)", abs(float(18 * sp.sqrt(2)) - 25.45584412) < 1e-7)

print("""
Result: continuity and momentum (Navier-Stokes) with p = rho/3 at constant temperature.
There is no energy equation, so no heating, no gamma = 1.4 gas and no true shock waves.
Errors grow as Mach^2 (pressure-density coupling) and Mach^3 (stress defect).""")
print("EQUATIONS CHECKED" if ok else "EQUATION CHECK FAILED")
sys.exit(0 if ok else 1)
