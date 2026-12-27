"""
The flux-tuned CZ gate between two coupled transmons, following the preparatory
report "Entangling Two Transmons" (Gilboa pair qB3 = control, qB1 = target).
The model is Coupled_Transmons in scqubits_tools.
"""
import numpy as np

from scqubits_tools import Coupled_Transmons, save_output

COUPLED_QUBITS = {
    "qB3": {
        "role": "control",
        "f01": 5.27, 'anharmonicity': -0.29525, 'f_res': 5.9161, 'chi': -0.000425, 'kappa': 487.030e-6,
           'flux': -0.002, 't1_measured': 56.81, 't2_ramsey_measured': 22.73, 't2_echo_measured': 37.4},
    "qB1": {
        "role": "target",
        "f01": 5.117234118, 'anharmonicity': -0.29975, 'f_res': 6.0004, 'chi': -0.000250, 'kappa': 441.758e-6,
           'flux': -0.002, 't1_measured': 46.31, 't2_ramsey_measured': 6.63, 't2_echo_measured': 26.5},
    "J": 0.002 * 2 * np.pi,  # coupling strength in GHz
}

if __name__ == '__main__':
    system = Coupled_Transmons(f_control=COUPLED_QUBITS["qB3"]["f01"], anharmonicity_control=COUPLED_QUBITS["qB3"]["anharmonicity"],
                                f_target=COUPLED_QUBITS["qB1"]["f01"], anharmonicity_target=COUPLED_QUBITS["qB1"]["anharmonicity"],
                                g=COUPLED_QUBITS["J"] , f_res_control=COUPLED_QUBITS["qB3"]["f_res"], f_res_target=COUPLED_QUBITS["qB1"]["f_res"],
                                chi_control=COUPLED_QUBITS["qB3"]["chi"], chi_target=COUPLED_QUBITS["qB1"]["chi"], kappa_control=COUPLED_QUBITS["qB3"]["kappa"], kappa_target=COUPLED_QUBITS["qB1"]["kappa"],
                                flux_control=COUPLED_QUBITS["qB3"]["flux"], flux_target=COUPLED_QUBITS["qB1"]["flux"],
                                kappa_res_control=COUPLED_QUBITS["qB3"]["kappa"], kappa_res_target=COUPLED_QUBITS["qB1"]["kappa"])
    flux_cz, t_cz = system.calibrate_cz()
    phases = system.plot_phase_compensation(flux_cz, t_cz)

    G = system.flux_pulse_channel(flux_cz, t_cz)
    phi_minus = np.array([1, 0, 0, -1]) / np.sqrt(2)
    bell_fidelity = lambda ph: np.real(phi_minus @ system.bell_state(flux_cz, t_cz, ph) @ phi_minus)
    coherence = []
    for label, qubit, flux in [('control idle', 'control', 0.0), ('control in CZ', 'control', flux_cz),
                               ('target', 'target', 0.0)]:
        noise = system.qubit_noise(qubit, flux)
        coherence.append(f'{label}: T1 = {noise.t1_expected / 1e3:.1f} us, T_phi = {noise.t_phi / 1e3:.1f} us')

    report = '\n'.join([
        f'control: EJmax = {system.ej_control:.3f} GHz, EC = {system.ec_control:.4f} GHz, '
        f'f01 = {system.f_control:.3f} GHz',
        f'target:  EJmax = {system.ej_target:.3f} GHz, EC = {system.ec_target:.4f} GHz, '
        f'f01 = {system.f_target:.3f} GHz',
        f'g/2pi = {system.g * 1e3:.2f} MHz, J/2pi = {system.j * 1e3:.2f} MHz, '
        f'static ZZ at idle = {system.static_zz * 1e3:.3f} MHz',
        f'analytic CZ point: flux = {system.cz_flux:.4f}, '
        f'control shift = {(system.f_control - system.control_levels(system.cz_flux)[1]) * 1e3:.0f} MHz, '
        f't = {system.cz_duration:.1f} ns',
        f'calibrated CZ:     flux = {flux_cz:.4f}, t = {t_cz:.2f} ns',
        *coherence,
        f'conditional phase = {system.conditional_phase(G) / np.pi:.4f} pi',
        f'virtual Z: control {phases[0]:.4f} turns, target {phases[1]:.4f} turns',
        f'population of |11> lost from the computational states = {1 - np.real(np.trace(G[3, 3])):.2e}',
        f'CZ average gate fidelity = {system.gate_fidelity(system.cz_gate(flux_cz, t_cz, phases)):.5f}',
        f'Bell |Phi-> fidelity: {bell_fidelity(phases):.5f} with virtual Z, '
        f'{bell_fidelity((0, 0)):.5f} without',
    ])
    print(report)
    save_output('cz_report', text=report)

    system.plot_spectrum()
    system.plot_cz_evolution(flux_cz, t_cz)
    system.plot_chevron(flux_cz, t_cz)
    path = system.plot_bell(flux_cz, t_cz, phases)
    system.plot_locking_vs_ramsey()
    system.plot_pair_locking()
    system.plot_decoupling()   
    system.plot_drive_strength()
    system.plot_busy_neighbour()
    system.plot_locking_cz(flux_cz, t_cz)
    print('figures saved next to', path)

