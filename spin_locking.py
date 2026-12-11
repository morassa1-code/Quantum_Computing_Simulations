"""
Spin locking of the target transmon in the coupled pair (Coupled_Transmons in
scqubits_tools): Y_pi/2, a lock drive along x for a time t, Y_-pi/2. A locked
state decays with T1rho. It is measured with the control in |0> and in |1>
(the ZZ coupling detunes the lock drive in the second case), and against the
lock amplitude.
"""
import numpy as np

from scqubits_tools import Coupled_Transmons, save_output


if __name__ == '__main__':
    system = Coupled_Transmons()
    target = system.qubit_noise('target')

    omega = 0.005  # lock Rabi frequency, GHz
    t1rho_0, t1rho_1 = system.plot_spin_lock(omega)

    omegas = np.geomspace(0.0005, 0.02, 7)  # GHz
    sweep_0, sweep_1 = system.plot_spin_lock_vs_amplitude(omegas)

    report = '\n'.join([
        f'target: f01 = {system.target_frequency(0):.5f} GHz (control in |0>), '
        f'{system.target_frequency(1):.5f} GHz (control in |1>)',
        f'static ZZ = {system.static_zz * 1e3:.3f} MHz, so the lock is detuned by '
        f'{(system.target_frequency(1) - system.target_frequency(0)) * 1e3:.3f} MHz with the control in |1>',
        f'target noise models: T1 = {target.t1_expected / 1e3:.1f} us, T_phi = {target.t_phi / 1e3:.1f} us, '
        f'T2 = {target.t2_expected / 1e3:.1f} us',
        '',
        f'T1rho at Omega/2pi = {omega * 1e3:.1f} MHz: control |0> {t1rho_0 / 1e3:.2f} us, '
        f'control |1> {t1rho_1 / 1e3:.2f} us',
        '',
        'T1rho (us) against the lock Rabi frequency:',
        '  Omega/2pi (MHz)   control |0>   control |1>',
        *[f'  {w * 1e3:15.2f}   {a / 1e3:10.2f}   {b / 1e3:10.2f}' for w, a, b in zip(omegas, sweep_0, sweep_1)],
    ])
    print(report)
    print('report saved to', save_output('spin_lock_report', text=report))
