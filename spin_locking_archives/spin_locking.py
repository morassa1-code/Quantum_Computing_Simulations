"""
Spin locking of the coupled transmon pair (Coupled_Transmons), reproducing the
experiments of Sivan & Kfir, "Spin-Locking Transmon Qubits for Local Autonomy:
Suppressing ZZ Crosstalk in Simultaneous Operation", with the model of
spin_locking_tools.SpinLockedPair. The paper's pair: qA1 ~ our target (stays at
its sweet spot), qA2 ~ our control (flux-pulsed for the CZ).

Drive strengths that the paper sets relative to its |zeta_ZZ|/2pi = 139 kHz
(the matched sweep) are rescaled by |zeta_ZZ| of this pair.
"""
import numpy as np

from scqubits_tools import Coupled_Transmons, save_output
from spin_locking_tools import (PAPER_ZZ, QUBITS, SpinLockedPair, conditional_phase_table,
                                plot_busy_spectator, plot_conditional_phase, plot_decoupling_comparison,
                                plot_dressed_gates, plot_idle_experiments, plot_matched_sweep,
                                plot_t1rho_vs_omega)


def run(system=None, flux_cz=None, t_cz=None):
    """All the experiments, their figures and a text report. Returns the report."""
    system = system if system is not None else Coupled_Transmons()
    if flux_cz is None:
        flux_cz, t_cz = system.calibrate_cz()
    pair = SpinLockedPair(system)
    zz = abs(pair.zz)
    lines = [f'|zeta_ZZ|/2pi = {zz * 1e6:.1f} kHz (paper: {PAPER_ZZ * 1e6:.0f} kHz); '
             f'f01: control {pair.f01["control"]:.4f}, target {pair.f01["target"]:.4f} GHz',
             f'noise models: ' + ', '.join(f'{q} T1 = {pair.noise[q].t1_expected / 1e3:.1f} us, '
                                           f'T_phi = {pair.noise[q].t_phi / 1e3:.0f} us' for q in QUBITS), '']

    # Figs. 9, 10: T1, Ramsey and echo, sequential and simultaneous
    times = np.linspace(0, 120e3, 481)
    idle = pair.idle_experiments(times)
    plot_idle_experiments(times, idle, pair.zz)
    lines.append('idle-time decays (T in us; f = oscillation in kHz):')
    for key in idle:
        lines.append(f'  {key:11s} ' + ', '.join(
            f'{q} T = {idle[key][q]["fit"]["T"] / 1e3:5.1f}'
            + (f' f = {idle[key][q]["fit"]["f"] * 1e6:5.1f}' if idle[key][q]['fit']['f'] else '') for q in QUBITS))

    # Fig. 2: SL against identical and staggered XY4, both qubits at once
    omegas = {'target': 0.00454, 'control': 0.00546}
    sl = pair.t1rho(times, omegas)
    dd = pair.decoupling(times)
    plot_decoupling_comparison(times, sl, dd, idle, omegas)
    lines += ['', 'both qubits in parallel (Fig. 2), T2 in us:']
    for q in QUBITS:
        t1 = idle['t1'][q]['fit']['T']
        lines.append(f'  {q}: SL ({omegas[q] * 1e3:.2f} MHz) T1rho = {sl[q]["fit"]["T"] / 1e3:.1f} '
                     f'({sl[q]["fit"]["T"] / (2 * t1):.3f} of 2T1), staggered XY4 {dd["staggered"][q]["fit"]["T"] / 1e3:.1f} '
                     f'(n = {dd["staggered"][q]["fit"]["n"]:.2f}), XY4 {dd["xy4"][q]["fit"]["T"] / 1e3:.1f} '
                     f'(f = {dd["xy4"][q]["fit"]["f"] * 1e6:.1f} kHz)')

    # Fig. 4: matched amplitude sweep, Omega from 0.4 to 23 |zeta| as in the paper
    paper_weak = np.linspace(0.05, 0.53, 10) * 1e-3
    paper_strong = np.array([1.05, 1.58, 2.11, 2.63, 3.16]) * 1e-3
    sweep_omegas = np.concatenate([paper_weak, paper_strong]) * zz / PAPER_ZZ
    sweep_times = np.linspace(0, 100e3, 1001)
    sweep = pair.matched_sweep(sweep_omegas, sweep_times)
    plot_matched_sweep(sweep, sweep_times, pair)
    lines += ['', 'matched sweep (Fig. 4): Omega/|zeta|, fitted oscillation f (kHz) and amplitude, '
                  'mean-detuning model, for target | control:']
    for k, omega in enumerate(sweep_omegas):
        f_m, a_m = pair.mean_detuning_model(omega)
        fits = [sweep[q][k]['fit'] for q in ('target', 'control')]
        lines.append(f'  {omega * 1e3:6.3f} MHz ({omega / zz:5.1f} |zeta|): '
                     + ' | '.join(f'f = {f["f"] * 1e6:6.1f}, amp = {f["amp"]:.4f}' for f in fits)
                     + f' | model f = {f_m * 1e6:6.1f}, amp = {a_m:.4f}')

    # Fig. 3: target next to a spectator that runs random gates
    busy_times = np.linspace(400, 30e3, 16)
    busy = pair.busy_spectator(busy_times)
    plot_busy_spectator(busy_times, busy)
    lines += ['', 'busy spectator (Fig. 3): T2 (us) with the spectator in |0> / running gates, '
                  'extra rate Gamma_busy (1/ms):']
    lines += [f'  {name:14s} {d["quiet"]["fit"]["T"] / 1e3:5.1f} / {d["gates"]["fit"]["T"] / 1e3:5.1f}, '
              f'Gamma_busy = {d["busy_rate"] * 1e6:6.1f}' for name, d in busy.items()]

    # Fig. 7: conditional phase with and without a CZ
    cp_times = np.linspace(0, 1000, 201)
    cphase = {omega: pair.conditional_phase(cp_times, omega, flux_cz, t_cz) for omega in (0.00181, 0.00521)}
    plot_conditional_phase(cphase)
    lines += ['', f'CZ: flux = {flux_cz:.4f}, t = {t_cz:.2f} ns'] + conditional_phase_table(cphase, pair)

    # Fig. 6: virtual gates in the dressed frame
    dg = pair.dressed_gates(0.00521)
    plot_dressed_gates(dg)
    cp = dg['checkpoint']
    lines += ['', f'dressed-frame gates (Fig. 6), SL period {dg["period"]:.1f} ns: mean / final state fidelity '
              + ', '.join(f'{q} {np.mean(dg["fidelity"][q][cp]):.4f} / {dg["fidelity"][q][-1]:.4f}' for q in QUBITS)]

    # T1rho against Omega, with T1 and Ramsey for comparison
    t1rho_omegas = np.geomspace(0.25e-3, 8e-3, 8)
    t1rho_times = np.linspace(0, 120e3, 481)
    t1rho = pair.t1rho_sweep(t1rho_omegas, t1rho_times)
    plot_t1rho_vs_omega(t1rho_omegas, t1rho, idle)
    lines += ['', 'T1rho (us) against Omega: alone | with the neighbour locked at 1.25 Omega']
    for k, omega in enumerate(t1rho_omegas):
        lines.append(f'  {omega * 1e3:5.2f} MHz: ' + '; '.join(
            f'{q} {t1rho["alone"][q][k] / 1e3:5.1f} | {t1rho["both"][q][k] / 1e3:5.1f}' for q in QUBITS))

    report = '\n'.join(lines)
    print(report)
    print('report saved to', save_output('spin_lock_report', text=report))
    return report


if __name__ == '__main__':


    run()
