from scqubits_tools import *

Qubits = {
    'Q1': {'f01': 5.270233915, 'anharmonicity': -0.29525, 'f_res': 5.9161, 'chi': -0.000425, 'kappa': 487.030e-6,
           'flux': -0.002, 't1_measured': 56.81, 't2_ramsey_measured': 22.73, 't2_echo_measured': 37.4},
    'Q2': {'f01': 5.117234118, 'anharmonicity': -0.29975, 'f_res': 6.0004, 'chi': -0.000250, 'kappa': 441.758e-6,
           'flux': -0.002, 't1_measured': 46.31, 't2_ramsey_measured': 6.63, 't2_echo_measured': 26.5},
    'Q3': {'f01': 5.056248021, 'anharmonicity': -0.29800, 'f_res': 6.0866, 'chi': -0.000300, 'kappa': 472.287e-6,
           'flux': -0.002, 't1_measured': 73.68, 't2_ramsey_measured': 19.83, 't2_echo_measured': 35.5},
    'Q4': {'f01': 5.048155418, 'anharmonicity': -0.29950, 'f_res': 6.4031, 'chi': -0.000200, 'kappa': 430.510e-6,
           'flux': -0.002, 't1_measured': 59.56, 't2_ramsey_measured': 30.44, 't2_echo_measured': 31.4},
    'Q5': {'f01': 5.097456990, 'anharmonicity': -0.29380, 'f_res': 6.3024, 'chi': -0.000250, 'kappa': 437.282e-6,
           'flux': -0.002, 't1_measured': 61.07, 't2_ramsey_measured': 27.3, 't2_echo_measured': 34.5},
    'Q6': {'f01': 5.092567586, 'anharmonicity': -0.29465, 'f_res': 6.2067, 'chi': -0.000275, 'kappa': 440.835e-6,
           'flux': -0.002, 't1_measured': 69.71, 't2_ramsey_measured': 28.2, 't2_echo_measured': 62.91}

}

rise_fall = {'t_rise': 10.0, 't_fall': 10.0} # ns

if __name__ == '__main__':
    # IQCC calibration data, qubit Q1 (GHz)
    qubit_name = 'Q1'
    qubit = Qubits[qubit_name]
    # f01 = 5.27             # qubit 0-1 frequency
    # anharmonicity = -0.2155    # f12 - f01 (listed as +215.5 MHz, negative for a transmon)
    # f_res = 5.9148           # resonator frequency
    # chi = -0.000525            # dispersive shift
    # kappa = 0.65e-3 / TWO_PI    # MHz       # resonator linewidth
    # # measured times (us), q_cap and a_cc are chosen to match T1 and T2 Ramsey
    # t1_measured = 61.07
    # t2_ramsey_measured = 21.15
    # t2_echo_measured = 62.91

    detuning_factor = 0.00002

    # bare parameters that reproduce the measured values once qubit and resonator are coupled
    f_res_bare, g, f01_bare = resonator_params(qubit['f01'], qubit['anharmonicity'], qubit['f_res'], qubit['chi'])
    ej, ec = transmon_params(f01_bare, qubit['anharmonicity'])

    tmon = make_transmon(ej, ec, flux=qubit['flux'])
    resonator = make_resonator(f_res=f_res_bare)
    # pure dephasing from the measured times: 1/T_phi = 1/T2 - 1/(2 T1)
    t_phi_measured = 1.0 / (1.0 / qubit['t2_ramsey_measured'] - 0.5 / qubit['t1_measured'])

    # Q_cap that gives the measured T1 together with the Purcell decay
    # (the capacitive T1 is proportional to Q_cap)
    print("Fitting Q_cap and A_cc to match the measured T1 and T_phi...")
    purcell_t1 = Transmon_Resonator_Dynamics(tmon, resonator=resonator, g=g, kappa=qubit['kappa']).purcell_t1()
    rate_cap = 1.0 / (qubit['t1_measured'] * 1e3) - 1.0 / purcell_t1  # 1/ns
    if rate_cap <= 0:
        raise ValueError('the measured T1 is above the Purcell limit, no Q_cap can give it')
    q_cap = 1e6 / (rate_cap * tmon.t1_capacitive(Q_cap=1e6))

    # critical-current noise amplitude that gives the measured T_phi together with the
    # flux and charge noise (the dephasing rate is proportional to the amplitude)
    rate_other = 1.0 / tmon.tphi_1_over_f_flux() + 1.0 / tmon.tphi_1_over_f_ng()
    rate_cc = 1.0 / (t_phi_measured * 1e3) - rate_other
    a_cc = 1e-7 * rate_cc * tmon.tphi_1_over_f_cc(A_noise=1e-7)

    dyn = Transmon_Resonator_Dynamics(tmon, resonator=resonator, g=g, kappa=qubit['kappa'],
                                      q_cap=q_cap, a_cc=a_cc)
    readout = dyn.readout_summary()
    disp = readout['jc']

    x_gate = XGate(np.pi, sigma=5.0, **rise_fall)
    print(f"Simulating T1 for {qubit_name}...")
    t1_fit, t_t1, p_t1, fit_t1 = dyn.measure_t1(**rise_fall, pulse=x_gate)
    print(f"Simulating T2 Ramsey for {qubit_name}...")
    t2_fit, t_t2, p_t2, fit_t2, env_t2 = dyn.measure_t2(**rise_fall, detuning=dyn.f01 * detuning_factor)

    t_pulse, traj = dyn.apply_gate(x_gate)
    pops = dyn.populations(traj)
    # x_gate.frequency_spectrum(omega_q=dyn.f01*TWO_PI, save_as='x_pi_frequency_spectrum')
    # x_gate.plot_bloch_trajectory()

    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    axes[0].plot(t_pulse, pops[:, :3])
    axes[0].set(xlabel='t (ns)', ylabel='population', title='pi pulse')
    axes[0].legend(['|0>', '|1>', '|2>'])
    axes[1].plot(t_t1 / 1e3, p_t1, label='simulation')
    axes[1].plot(t_t1 / 1e3, fit_t1, 'k--', label=f'fit: T1 = {t1_fit / 1e3:.2f} us')
    axes[1].set(xlabel='t (us)', ylabel='P(|1>)', title='T1 decay')
    axes[1].legend()
    axes[2].plot(t_t2 / 1e3, p_t2, label='simulation')
    axes[2].plot(t_t2 / 1e3, fit_t2, 'k--', lw=0.8, label='fit')
    axes[2].plot(t_t2 / 1e3, env_t2[0], 'r-', label=f'envelope: T2 = {t2_fit / 1e3:.2f} us')
    axes[2].plot(t_t2 / 1e3, env_t2[1], 'r-')
    axes[2].set(xlabel='t (us)', ylabel='P(|1>)', title='Ramsey')
    axes[2].legend()
    fft = dyn.ramsey_fft
    f_mhz = fft['freqs'] * 1e3  # GHz -> MHz
    axes[3].plot(f_mhz, fft['spectrum'], label='FFT of Ramsey P(|1>)')
    axes[3].plot([], [], ' ', label=f'f01 dressed = {fft["f01_dressed"]:.6f} GHz')
    axes[3].plot([], [], ' ', label=f'drive frequency = {fft["f_drive"]:.6f} GHz')
    axes[3].axvline(fft['detuning'] * 1e3, color='g', ls=':', lw=2,
                    label=f'detuning (drive - f01 dressed) = {fft["detuning"] * 1e3:.4f} MHz')
    axes[3].axvline(fft['f_peak'] * 1e3, color='orange', ls='--',
                    label=f'FFT peak = {fft["f_peak"] * 1e3:.4f} MHz')
    axes[3].axvline(fft['f_fit'] * 1e3, color='r', ls='-', lw=0.8,
                    label=f'fitted = {fft["f_fit"] * 1e3:.4f} MHz')
    axes[3].set(xlim=(0, 5 * fft['detuning'] * 1e3), xlabel='fringe frequency (MHz)',
                ylabel='normalized |FFT|', title='Ramsey spectrum (frame of the drive)')
    axes[3].legend(fontsize=7)
    plt.tight_layout()
    fig_path = save_output(f'transmon_resonator_times_{qubit_name}')

    report ='\n'.join([
        f'IQCC {qubit_name}, input: f01 = {qubit["f01"]:.6f} GHz,anharmonicity = {qubit["anharmonicity"] * 1e3:.1f} MHz,',
        f'  f_res = {qubit["f_res"]:.6f} GHz, |chi| = {abs(qubit["chi"]) * 1e3:.3f} MHz, kappa = {qubit["kappa"] * 1e3:.3f} MHz',
        '',
        'Measured vs simulated (us):',
        f'  T1          measured {qubit["t1_measured"]:7.2f}   simulated {t1_fit / 1e3:7.2f}',
        f'  T2 Ramsey   measured {qubit["t2_ramsey_measured"]:7.2f}   simulated {t2_fit / 1e3:7.2f}',
        f'  T_phi       measured {t_phi_measured:7.2f}   noise models {dyn.t_phi / 1e3:7.2f}',
        f'  T2 echo     measured {qubit["t2_echo_measured"]:7.2f}   (echo is not simulated)',
        f'  fitted noise constants: Q_cap = {q_cap:.3g}, A_cc = {a_cc:.3g} (scqubits default 1e-7)',
        '',
        f'Transmon (bare, fitted): EJ = {ej:.3f} GHz, EC = {ec:.4f} GHz (EJ/EC = {ej / ec:.0f})',
        f'  f01 = {dyn.f01:.4f} GHz, anharmonicity = {dyn.anharmonicity * 1e3:.1f} MHz',
        '',
        'Coherence (scqubits noise models):',
        f'  T1 = {dyn.t1 / 1e3:.2f} us, T_phi = {dyn.t_phi / 1e3:.2f} us, '
        f'T2 = {dyn.t2 / 1e3:.2f} us',
        f'  with Purcell decay (expected): T1 = {dyn.t1_expected / 1e3:.2f} us, '
        f'T2 = {dyn.t2_expected / 1e3:.2f} us',
        f'  simulated fits (transmon + resonator): T1 = {t1_fit / 1e3:.2f} us, T2 = {t2_fit / 1e3:.2f} us',
        '',
        'Ramsey fringe frequency (the qubit seen from the frame rotating at the drive):',
        f'  drive = {fft["f_drive"]:.6f} GHz, dressed f01 = {fft["f01_dressed"]:.6f} GHz, '
        f'set detuning = {fft["detuning"] * 1e3:.4f} MHz',
        f'  FFT peak = {fft["f_peak"] * 1e3:.4f} MHz, fitted = {fft["f_fit"] * 1e3:.4f} MHz '
        f'(fitted - set = {(fft["f_fit"] - fft["detuning"]) * 1e6:.2f} kHz)',
        f'  => qubit frequency seen by the Ramsey = drive - fitted = {fft["f_drive"] - fft["f_fit"]:.6f} GHz',
        '',
        *dyn.noise_channel_report(),
        '',
        'pi pulse final populations |0>,|1>,|2>,...:',
        f'  {np.round(pops[-1], 5)}',
        '',
        f'Resonator (bare, fitted): f_res = {f_res_bare:.6f} GHz, g = {g * 1e3:.1f} MHz '
        f'(0-1 coupling {dyn.g01 * 1e3:.1f} MHz), '
        f'kappa = {qubit["kappa"] * 1e3:.3f} MHz',
        f'  detuning = {dyn.tr_detuning * 1e3:.0f} MHz, dressed f01 = {disp["f01"]:.4f} GHz',
        f'  f_res(|0>) = {disp["f_res_0"]:.5f} GHz, f_res(|1>) = {disp["f_res_1"]:.5f} GHz',
        f'  dispersive shift chi: exact JC = {disp["chi"] * 1e3:.3f} MHz, '
        f'H_disp = {readout["disp"]["chi"] * 1e3:.3f} MHz, '
        f'analytic chi_0 - chi_1/2 = {readout["analytic"]["chi"] * 1e3:.3f} MHz',
        f'  critical photon number n_crit = Delta^2/(4 g01^2) = {readout["n_crit"]:.0f}',
        f'  Purcell-limited T1 = {dyn.purcell_t1() / 1e3:.1f} us',
        '      Purcell decay: the qubit is slightly hybridized with the resonator, so it',
        '      leaks energy out through the resonator\'s output line at kappa (g01/delta)^2.',
        '      Not a scqubits noise channel; the simulation gets it from the resonator',
        '      decay sqrt(2 pi kappa) a, see "with Purcell decay" above.',
        ''])
    print(report)
    print('report saved to', save_output(f'transmon_resonator_times_{qubit_name}', text=report))
    print('figure saved to', fig_path)
