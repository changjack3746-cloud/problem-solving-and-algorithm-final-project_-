import time
import numpy as np
import matplotlib.pyplot as plt
from decoders import (
    PlanarSurfaceCode,
    repetition_syndrome,
    decode_repetition_majority,
    decode_repetition_bruteforce,
)


def verify_small_inputs():
    print("=== [1] Small Input Verification (vs. Exhaustive Brute Force) ===")
    for d_rep in [3, 5, 7]:
        agree = 0
        total = 1 << d_rep
        for mask in range(total):
            err = [(mask >> i) & 1 for i in range(d_rep)]
            syn = repetition_syndrome(err)
            maj = decode_repetition_majority(syn)
            bf = decode_repetition_bruteforce(syn)
            if sum(maj) == sum(bf) and repetition_syndrome(maj) == syn:
                agree += 1
        print(f"Repetition Code (d={d_rep}): {agree}/{total} ({agree / total * 100:.1f}%)")

    sc3 = PlanarSurfaceCode(d=3)
    min_weight_for_syn = sc3.decode_bruteforce_table()

    w1_tot = w1_mwpm = w1_greedy = 0
    w2_tot = w2_mwpm = w2_greedy = 0
    all_tot = all_mwpm = all_greedy = 0

    for mask in range(1 << sc3.num_qubits):
        err = [(mask >> i) & 1 for i in range(sc3.num_qubits)]
        w = sum(err)
        syn = sc3.get_syndrome(err)
        opt_w = min_weight_for_syn[tuple(syn)]

        mwpm = sc3.decode_exact_mwpm(syn)
        greedy = sc3.decode_greedy_matching(syn)

        mwpm_ok = (sum(mwpm) == opt_w) and (sc3.get_syndrome(mwpm) == syn)
        greedy_ok = (sum(greedy) == opt_w) and (sc3.get_syndrome(greedy) == syn)

        all_tot += 1
        all_mwpm += int(mwpm_ok)
        all_greedy += int(greedy_ok)

        if w <= 1:
            w1_tot += 1
            w1_mwpm += int(mwpm_ok)
            w1_greedy += int(greedy_ok)
        if w <= 2:
            w2_tot += 1
            w2_mwpm += int(mwpm_ok)
            w2_greedy += int(greedy_ok)

    print(f"Surface Code (d=3, weight<=1): {w1_tot} cases | MWPM={w1_mwpm}/{w1_tot} | Greedy={w1_greedy}/{w1_tot}")
    print(f"Surface Code (d=3, weight<=2): {w2_tot} cases | MWPM={w2_mwpm}/{w2_tot} | Greedy={w2_greedy}/{w2_tot}")
    print(f"Surface Code (d=3, all 2^13):  {all_tot} cases | MWPM={all_mwpm}/{all_tot} | Greedy={all_greedy}/{all_tot}")


def measure_runtime_scaling():
    print("\n=== [2] Runtime Scaling Across Code Distances (p = 0.05) ===")
    rng = np.random.default_rng(42)
    distances = [3, 5, 7, 9, 11, 13, 15]
    p_test = 0.05
    trials = 400

    rep_times, greedy_times, mwpm_times = [], [], []
    qubit_counts, mwpm_qubits = [], []

    for d in distances:
        sc = PlanarSurfaceCode(d)
        N = sc.num_qubits
        qubit_counts.append(N)

        # Algorithm 1: Repetition Code Majority Vote
        rep_errs = (rng.random((trials, N)) < p_test).astype(int).tolist()
        rep_syns = [repetition_syndrome(e) for e in rep_errs]
        t0 = time.perf_counter()
        for syn in rep_syns:
            decode_repetition_majority(syn)
        t_rep = (time.perf_counter() - t0) / trials * 1000
        rep_times.append(t_rep)

        # Algorithm 2: Surface Code Greedy Matching
        sc_errs = (rng.random((trials, N)) < p_test).astype(int).tolist()
        sc_syns = [sc.get_syndrome(e) for e in sc_errs]
        t0 = time.perf_counter()
        for syn in sc_syns:
            sc.decode_greedy_matching(syn)
        t_greedy = (time.perf_counter() - t0) / trials * 1000
        greedy_times.append(t_greedy)

        # Algorithm 3: Surface Code Exact MWPM (d <= 9)
        t_mwpm_str = "-"
        if d <= 9:
            t0 = time.perf_counter()
            for syn in sc_syns[:150]:
                sc.decode_exact_mwpm(syn)
            t_mwpm = (time.perf_counter() - t0) / 150 * 1000
            mwpm_times.append(t_mwpm)
            mwpm_qubits.append(N)
            t_mwpm_str = f"{t_mwpm:.4f}"

        print(f"d={d:2d}, N={N:3d} | Rep={t_rep:.4f} ms | Greedy={t_greedy:.4f} ms | MWPM={t_mwpm_str} ms")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    axes[0].plot(qubit_counts, rep_times, "o-", color="#1f77b4", linewidth=2, label="Repetition Code (Majority Vote)")
    axes[0].plot(qubit_counts, greedy_times, "s-", color="#d95f02", linewidth=2, label="Surface Code (Dijkstra + Greedy)")
    axes[0].set_title("(a) Runtime Scaling vs. Number of Data Qubits (p = 0.05)", fontsize=10.5)
    axes[0].set_xlabel("Number of Data Qubits (N)", fontsize=10)
    axes[0].set_ylabel("Average Decoding Time per Shot (ms)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    axes[1].plot(mwpm_qubits, mwpm_times, "^-", color="#7570b3", linewidth=2, label="Surface Code (Bitmask-DP Exact MWPM)")
    axes[1].plot(qubit_counts[:4], greedy_times[:4], "s--", color="#d95f02", linewidth=1.8, label="Surface Code (Greedy Matching)")
    axes[1].set_title("(b) Exact MWPM vs. Greedy Matching Runtime (d = 3..9)", fontsize=10.5)
    axes[1].set_xlabel("Number of Data Qubits (N)", fontsize=10)
    axes[1].set_ylabel("Average Decoding Time per Shot (ms)", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("runtime_scaling.png", dpi=300)
    plt.close()
    print("Saved -> runtime_scaling.png")


def measure_decoding_accuracy():
    print("\n=== [3] Decoding Accuracy & Threshold Analysis ===")
    rng = np.random.default_rng(123)
    error_rates = np.linspace(0.01, 0.16, 16)
    shots = 2000

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))

    # (a) 1D Repetition Code
    for d in [3, 5, 7, 9]:
        logical_err_rates = []
        for p in error_rates:
            errs = (rng.random((shots, d)) < p).astype(int).tolist()
            failures = 0
            for e in errs:
                syn = repetition_syndrome(e)
                corr = decode_repetition_majority(syn)
                if any(e[i] ^ corr[i] for i in range(d)):
                    failures += 1
            logical_err_rates.append(failures / shots)
        axes[0].plot(error_rates, logical_err_rates, "o-", markersize=4, linewidth=1.8, label=f"d = {d}")

    axes[0].plot(error_rates, error_rates, "k--", alpha=0.55, label="Unencoded (P_L = p)")
    axes[0].set_title("(a) 1D Repetition Code (Majority Vote)", fontsize=10.5)
    axes[0].set_xlabel("Physical Bit-Flip Error Rate (p)", fontsize=10)
    axes[0].set_ylabel("Logical Error Rate (P_L)", fontsize=10)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(fontsize=8.5)

    # (b) 2D Planar Surface Code
    colors = {3: "#1b9e77", 5: "#d95f02", 7: "#7570b3"}
    for d in [3, 5, 7]:
        sc = PlanarSurfaceCode(d)
        greedy_ler, mwpm_ler = [], []
        for p in error_rates:
            errs = (rng.random((shots, sc.num_qubits)) < p).astype(int).tolist()
            fail_g = fail_m = 0
            for e in errs:
                syn = sc.get_syndrome(e)
                corr_g = sc.decode_greedy_matching(syn)
                corr_m = sc.decode_exact_mwpm(syn)
                if sc.has_logical_error([e[q] ^ corr_g[q] for q in range(sc.num_qubits)]):
                    fail_g += 1
                if sc.has_logical_error([e[q] ^ corr_m[q] for q in range(sc.num_qubits)]):
                    fail_m += 1
            greedy_ler.append(fail_g / shots)
            mwpm_ler.append(fail_m / shots)

        axes[1].plot(error_rates, mwpm_ler, "o-", color=colors[d], markersize=4, linewidth=1.8, label=f"Exact MWPM (d={d})")
        axes[1].plot(error_rates, greedy_ler, "s--", color=colors[d], markersize=3.5, linewidth=1.3, alpha=0.75, label=f"Greedy (d={d})")

    axes[1].axvline(0.095, color="gray", linestyle=":", alpha=0.8, label="Approx. Threshold (~9.5%)")
    axes[1].set_title("(b) 2D Planar Surface Code (Exact MWPM vs. Greedy)", fontsize=10.5)
    axes[1].set_xlabel("Physical Bit-Flip Error Rate (p)", fontsize=10)
    axes[1].set_ylabel("Logical Error Rate (P_L)", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(fontsize=7.8, ncol=2)

    plt.tight_layout()
    plt.savefig("decoding_accuracy.png", dpi=300)
    plt.close()
    print("Saved -> decoding_accuracy.png")


if __name__ == "__main__":
    verify_small_inputs()
    measure_runtime_scaling()
    measure_decoding_accuracy()