"""
The flux-tuned CZ gate between two coupled transmons, following the preparatory
report "Entangling Two Transmons" (Gilboa pair qB3 = control, qB1 = target).
The model is Coupled_Transmons in scqubits_tools.
"""
import numpy as np
import matplotlib.pyplot as plt

from scqubits_tools import Coupled_Transmons, fit_phase, save_output


def plot_spectrum(system):
    """Transition frequencies vs flux, and the |11>-|20> avoided crossing."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))

    fluxes = np.linspace(0, 0.26, 150)
    levels = np.array([system.control_levels(f) for f in fluxes])
    left.plot(fluxes, levels[:, 1], 'C0', label='control 0-1')
    left.plot(fluxes, levels[:, 2] - levels[:, 1], 'C0--', label='control 1-2')
    left.axhline(system.f_target, color='C3', label='target 0-1')
    left.axhline(system.e_target[2] - system.e_target[1], color='C3', ls='--', label='target 1-2')
    left.plot(system.cz_flux, system.f_target, '*', color='C1', ms=14, label='CZ point |11>-|20>')
    left.set(xlabel='flux on control (flux quanta)', ylabel='transition frequency (GHz)')
    left.legend(fontsize=8)

    detunings, pairs = [], []
    for flux in np.linspace(system.cz_flux - 0.015, system.cz_flux + 0.015, 150):
        evals, evecs = np.linalg.eigh(system.hamiltonian(flux))
        weight = sum(np.abs(evecs[system._index(*s)]) ** 2 for s in [(1, 1), (2, 0)])
        e11_bare = system.control_levels(flux)[1] + system.f_target
        detunings.append(system.cz_detuning(flux) * 1e3)
        pairs.append((np.sort(evals[np.argsort(weight)[-2:]]) - e11_bare) * 1e3)
    right.plot(detunings, pairs, 'C4')
    right.set(xlabel='detuning of |20> from |11> (MHz)', ylabel='E - E11 bare (MHz)',
              title=f'avoided crossing, gap 2J = {2e3 * system.j:.1f} MHz')
    fig.tight_layout()
    return save_output('spectrum')


def plot_chevron(system, flux_cz, t_cz):
    fluxes = np.linspace(system.cz_flux - 0.012, system.cz_flux + 0.012, 101)
    times = np.linspace(0, 110, 221)
    plt.figure(figsize=(8, 5))
    plt.pcolormesh(times, fluxes, system.chevron(fluxes, times), shading='auto')
    plt.colorbar(label='P(target = 1)')
    plt.plot(t_cz, flux_cz, 'r*', ms=14, label=f'CZ: flux {flux_cz:.4f}, {t_cz:.1f} ns')
    plt.xlabel('flux pulse duration (ns)')
    plt.ylabel('flux on control (flux quanta)')
    plt.title('chevron: |11> <-> |20>')
    plt.legend()
    return save_output('chevron')


def plot_phase_compensation(system, flux, t):
    """Run both Ramsey sweeps, fit and plot them. Returns (phi_control, phi_target) in turns."""
    phis = np.linspace(0, 1, 61)
    phases = []
    plt.figure(figsize=(8, 4.5))
    for qubit, color in [('control', 'C0'), ('target', 'C3')]:
        p = system.phase_compensation(flux, t, qubit, phis)
        phi, amplitude = fit_phase(phis, p)
        phases.append(phi)
        plt.plot(phis, p, color=color, label=f'{qubit}: phi* = {phi:.3f} turns, A = {amplitude:.3f}')
        plt.axvline(phi, color=color, ls=':')
    plt.xlabel('virtual Z phase (turns)')
    plt.ylabel('P(1)')
    plt.title('phase compensation')
    plt.legend()
    save_output('phase_compensation')
    return tuple(phases)


def plot_bell(system, flux, t, phases):
    x = np.arange(4)
    plt.figure(figsize=(7, 4.5))
    for offset, ph, label in [(-0.2, (0, 0), 'no phase correction'), (0.2, phases, 'with virtual Z')]:
        plt.bar(x + offset, np.abs(system.bell_state(flux, t, ph)) ** 2, width=0.4, label=label)
    plt.xticks(x, ['00', '01', '10', '11'])
    plt.xlabel('|control target>')
    plt.ylabel('population')
    plt.title('Bell state')
    plt.legend()
    return save_output('bell_state')


if __name__ == '__main__':
    system = Coupled_Transmons()
    flux_cz, t_cz = system.calibrate_cz()
    phases = plot_phase_compensation(system, flux_cz, t_cz)

    M = system.flux_pulse_matrix(flux_cz, t_cz)
    phi_minus = np.array([1, 0, 0, -1]) / np.sqrt(2)
    bell_fidelity = lambda ph: abs(np.vdot(phi_minus, system.bell_state(flux_cz, t_cz, ph))) ** 2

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
        f'conditional phase = {system.conditional_phase(M) / np.pi:.4f} pi',
        f'virtual Z: control {phases[0]:.4f} turns, target {phases[1]:.4f} turns',
        f'leakage from |11> = {1 - np.sum(np.abs(M[:, 3]) ** 2):.2e}',
        f'CZ average gate fidelity = {system.gate_fidelity(system.cz_gate(flux_cz, t_cz, phases)):.5f}',
        f'Bell |Phi-> fidelity: {bell_fidelity(phases):.5f} with virtual Z, '
        f'{bell_fidelity((0, 0)):.5f} without',
    ])
    print(report)
    save_output('cz_report', text=report)

    plot_spectrum(system)
    plot_chevron(system, flux_cz, t_cz)
    path = plot_bell(system, flux_cz, t_cz, phases)
    print('figures saved next to', path)
