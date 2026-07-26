import numpy as np

from pathlib import Path

SEED = 39
N_BALL = 39
K_DRAW = 7
HAMMING_MAX = 2 * (SEED % 5 + 1)
EPS0 = 1e-8
# gusti Dirac eigh samo ako |V|+|E| stane
DIRAC_MAX = 4000

DATA = Path(__file__).resolve().parents[1] / "data"
CSV_LOTO = DATA / "loto7_4656_k59_loto_2950.csv"
CSV_PLUS = DATA / "loto7_4656_k59_loto_plus_1706.csv"
CSV_PATHS = (("LOTO", CSV_LOTO), ("PLUS", CSV_PLUS))

print("--------------------------------")
print("topology_v26")
print("Dirac — next = weighted edge-component + freq + seen")
print(f"SEED = {SEED}")
print(f"HAMMING_MAX = {HAMMING_MAX}")
print(f"DIRAC_MAX = {DIRAC_MAX}")
print("--------------------------------")

def draws_to_point_cloud(draws):
    point_cloud = np.zeros((draws.shape[0], N_BALL), dtype=float)
    for i, row in enumerate(draws):
        point_cloud[i, row - 1] = 1.0
    return point_cloud

def hamming_adjacency(point_cloud, hamming_max):
    gram = point_cloud @ point_cloud.T
    diff = (2 * K_DRAW) - 2.0 * gram
    A = ((diff > 0) & (diff <= hamming_max)).astype(float)
    deg = A.sum(axis=1)
    n_edges = int(A.sum() // 2)
    return A, deg, n_edges

def oriented_incidence(A):
    n = A.shape[0]
    src, dst = np.where(np.triu(A, k=1) > 0)
    m = src.size
    B = np.zeros((n, m), dtype=float)
    if m:
        B[src, np.arange(m)] = -1.0
        B[dst, np.arange(m)] = 1.0
    return B, m

def dim_ker(evals, eps=EPS0):
    return int(np.sum(np.abs(evals) <= eps))

def number_cooccurrence_matrix(draws):
    C = np.zeros((N_BALL, N_BALL), dtype=float)
    for row in draws:
        idx = row - 1
        for a in range(K_DRAW):
            for b in range(a + 1, K_DRAW):
                i, j = int(idx[a]), int(idx[b])
                C[i, j] += 1.0
                C[j, i] += 1.0
    return C

def next_from_dirac_numbers(draws):
    """
    Dirac na TEŽINSKOM grafu brojeva (težina = broj ko-pojavljivanja).
    B_e = ±sqrt(w); D = [[0,B],[Bᵀ,0]].
    skor = ivicna komponenta (√w · |ψ_e|) + frekvencija broja (CSV-specifično).
    Opsezi [1..33]..[7..39]. Seen-izbegavanje. Bez A[last] hybrid.
    """
    C = number_cooccurrence_matrix(draws)
    freq = np.zeros(N_BALL, dtype=float)
    for row in draws:
        for x in row:
            freq[int(x) - 1] += 1.0
    freq = freq / max(freq.max(), 1.0)

    src, dst = np.where(np.triu(C, k=1) > 0)
    m = src.size
    n = N_BALL
    if m == 0:
        score = freq.copy()
    else:
        w = C[src, dst]
        sw = np.sqrt(w)
        B = np.zeros((n, m), dtype=float)
        B[src, np.arange(m)] = -sw
        B[dst, np.arange(m)] = sw
        D = np.block(
            [
                [np.zeros((n, n)), B],
                [B.T, np.zeros((m, m))],
            ]
        )
        evals, evecs = np.linalg.eigh(D, UPLO="L")
        abs_e = np.abs(evals)
        order = np.argsort(abs_e)
        idx = None
        for j in order:
            if abs_e[j] > EPS0:
                idx = j
                break
        if idx is None:
            score = freq.copy()
        else:
            # skor iz IVIČNE komponente Dirac moda (√w · |ψ_e|) — Part 6 specifikum
            v_edge = evecs[n:, idx]
            score = np.zeros(n, dtype=float)
            for e in range(m):
                u = int(src[e])
                v = int(dst[e])
                contrib = abs(v_edge[e]) * float(sw[e])
                score[u] += contrib
                score[v] += contrib
            if score.max() > 0:
                score = score / score.max()
            score = score + (SEED % 10) / 100.0 * freq

    seen = {tuple(sorted(int(x) for x in row)) for row in draws}
    chosen, used = [], set()
    for pos in range(K_DRAW):
        lo, hi = pos + 1, 33 + pos
        cands = [num for num in range(lo, hi + 1) if num not in used]
        cands.sort(key=lambda num: (score[num - 1], num), reverse=True)
        pick = cands[0]
        chosen.append(pick)
        used.add(pick)

    ticket = tuple(sorted(chosen))
    if ticket in seen:
        for pos in range(K_DRAW - 1, -1, -1):
            lo, hi = pos + 1, 33 + pos
            cands = [
                num
                for num in range(lo, hi + 1)
                if num not in (set(chosen) - {chosen[pos]})
            ]
            cands.sort(key=lambda num: (score[num - 1], num), reverse=True)
            for alt in cands:
                if alt == chosen[pos]:
                    continue
                trial = list(chosen)
                trial[pos] = alt
                trial_t = tuple(sorted(trial))
                if len(set(trial_t)) == K_DRAW and trial_t not in seen:
                    chosen = list(trial_t)
                    ticket = trial_t
                    break
            if ticket not in seen:
                break
    return [int(x) for x in ticket]

for label, csv_path in CSV_PATHS:
    print()
    print("================================")
    print(f"{label}: {csv_path.name}")
    print("================================")

    draws = np.loadtxt(csv_path, delimiter=",", dtype=int)
    if draws.ndim == 1:
        draws = draws.reshape(1, -1)
    assert draws.shape[1] == K_DRAW, draws.shape

    point_cloud = draws_to_point_cloud(draws)
    n = point_cloud.shape[0]
    print(f"podskup čvorova (kola): {n}")
    print(f"dimenzija:              {point_cloud.shape[1]}")

    A, deg, n_edges = hamming_adjacency(point_cloud, HAMMING_MAX)
    print(f"ivica: {n_edges}")

    # L0 = D - A  (= B Bᵀ) — uvek
    L0 = np.diag(deg) - A
    evals_L0 = np.sort(np.linalg.eigh(L0, UPLO="L")[0])
    beta0 = dim_ker(evals_L0)
    beta1_euler = n_edges - n + beta0
    print(f"β₀ (ker L0): {beta0}")
    print(f"β₁ (Euler |E|-|V|+β₀): {beta1_euler}")
    print(f"L0 λ_min/λ_max: {evals_L0[0]:.6e} / {evals_L0[-1]:.6e}")

    dirac_dim = n + n_edges
    if n_edges == 0:
        print("Dirac: nema ivica")
    elif dirac_dim <= DIRAC_MAX:
        B, m = oriented_incidence(A)
        D = np.block(
            [
                [np.zeros((n, n)), B],
                [B.T, np.zeros((m, m))],
            ]
        )
        evals_D = np.sort(np.linalg.eigh(D, UPLO="L")[0])
        ker_D = dim_ker(evals_D)

        # D² blokovi
        D2 = D @ D
        L0_from_D2 = D2[:n, :n]
        L1_from_D2 = D2[n:, n:]
        evals_L0_D2 = np.sort(np.linalg.eigh(L0_from_D2, UPLO="L")[0])
        evals_L1_D2 = np.sort(np.linalg.eigh(L1_from_D2, UPLO="L")[0])
        beta0_D2 = dim_ker(evals_L0_D2)
        beta1_D2 = dim_ker(evals_L1_D2)

        # provera: L0 ≈ B Bᵀ
        err_L0 = float(np.max(np.abs(L0_from_D2 - (B @ B.T))))
        err_L1 = float(np.max(np.abs(L1_from_D2 - (B.T @ B))))

        print(f"Dirac dim = {dirac_dim}")
        print(f"dim ker Dirac: {ker_D}  (očekivano ≈ β₀+β₁ = {beta0 + beta1_euler})")
        print(f"Dirac λ opseg: [{evals_D[0]:.6e}, {evals_D[-1]:.6e}]")
        print(f"D² → β₀={beta0_D2}, β₁={beta1_D2}")
        print(f"max|D²_L0 - BBᵀ| = {err_L0:.3e}")
        print(f"max|D²_L1 - BᵀB| = {err_L1:.3e}")
        k = min(8, evals_D.size)
        print("prvih λ(D):", np.array2string(evals_D[:k], precision=6, separator=", "))
    else:
        # bez gustog D: samo odnos D² ↔ Laplasijani preko B kada stane B,
        # inače samo Euler + L0
        print(f"Dirac eigh: preskočen (dim={dirac_dim} > {DIRAC_MAX})")
        print("D² blokovi: L0 = BBᵀ (već), L1 = BᵀB (preskočen ako m veliko)")
        if n_edges <= DIRAC_MAX:
            B, m = oriented_incidence(A)
            L1 = B.T @ B
            evals_L1 = np.sort(np.linalg.eigh(L1, UPLO="L")[0])
            beta1 = dim_ker(evals_L1)
            print(f"β₁ (ker L1=BᵀB): {beta1}")
            print(f"L1 λ_min/λ_max: {evals_L1[0]:.6e} / {evals_L1[-1]:.6e}")

    next_ticket = next_from_dirac_numbers(draws)
    print(f"next_{label.lower()}: {next_ticket}")



"""
--------------------------------
topology_v26
Dirac — next = weighted edge-component + freq + seen
SEED = 39
HAMMING_MAX = 10
DIRAC_MAX = 4000
--------------------------------

================================
LOTO: loto7_4656_k59_loto_2950.csv
================================
podskup čvorova (kola): 2950
dimenzija:              39
ivica: 1605288
β₀ (ker L0): 1
β₁ (Euler |E|-|V|+β₀): 1602339
L0 λ_min/λ_max: -6.636761e-12 / 1.186841e+03
Dirac eigh: preskočen (dim=1608238 > 4000)
D² blokovi: L0 = BBᵀ (već), L1 = BᵀB (preskočen ako m veliko)
next_loto: [4, 18, 20, 27, 30, 32, 36]

================================
PLUS: loto7_4656_k59_loto_plus_1706.csv
================================
podskup čvorova (kola): 1706
dimenzija:              39
ivica: 536740
β₀ (ker L0): 1
β₁ (Euler |E|-|V|+β₀): 535035
L0 λ_min/λ_max: 6.553153e-13 / 7.069556e+02
Dirac eigh: preskočen (dim=538446 > 4000)
D² blokovi: L0 = BBᵀ (već), L1 = BᵀB (preskočen ako m veliko)
next_plus: [12, 15, 17, 22, 25, 32, 34]
"""
