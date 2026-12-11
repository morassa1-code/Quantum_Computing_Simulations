import copy
import os

import numpy as np
import qutip as qt
import scqubits as scq
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.optimize import brentq, curve_fit, fsolve, minimize

from simulation_tools import (TWO_PI, TransmonQubit, XGate, YGate, ZGate, fft_peak, get_output_dir,
                              sinusoid_amp_phase, t2_theory, transmon_collapse_ops)

scq.settings.PROGRESSBAR_DISABLED = False
scq.settings.T1_DEFAULT_WARNING = False
scq.set_units('GHz')  # energies/frequencies in GHz, coherence times in ns

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

T1_CHANNEL_INFO = {
    't1_capacitive':
        'dielectric loss: the qubit\'s electric field reaches lossy materials (surface oxides,\n'
        '      substrate, two-level-system defects in the interfaces), which absorb its energy.\n'
        '      Set by the capacitor\'s quality factor Q_cap (scqubits default ~1e6).',
    't1_charge_impedance':
        'loss into a 50 Ohm charge line: the qubit\'s charge couples to the impedance of a\n'
        '      drive/charge line and emits photons into it. scqubits assumes direct coupling\n'
        '      to the line, which gives an unphysically short T1 for a transmon\n'
        '      (real lines are coupled through a tiny capacitance).',
    't1_flux_bias_line':
        'loss into the flux bias line: the qubit\'s SQUID loop is inductively coupled to the\n'
        '      on-chip line that sets the flux, so the qubit emits photons into the line\'s\n'
        '      impedance. Grows with the flux sensitivity of f01 (zero at the flux sweet spot\n'
        '      for a symmetric SQUID); set by the mutual inductance M and line impedance\n'
        '      (scqubits default Z = 50 Ohm, M = 400).',
}

T_PHI_CHANNEL_INFO = {
    'tphi_1_over_f_flux':
        '1/f dephasing time (or rate) due to flux noise: fluctuating magnetic flux in the\n'
        '      SQUID loop (surface spins) shifts EJ and so f01 in proportion to df01/dflux.\n'
        '      Dominant dephasing away from the flux sweet spot (flux = 0 or 0.5).\n',
    'tphi_1_over_f_cc':
        '1/f dephasing time (or rate) due to critical current noise.\n',
    'tphi_1_over_f_ng':
        '1/f dephasing time (or rate) due to charge noise\n'
}


def make_transmon(ej=20.0, ec=0.25, ng=0.0, ncut=30, n_levels=4, flux=0.0, d=0.0):
    """
    scqubits TunableTransmon (flux-tunable, asymmetric SQUID, charge basis):
        EJ(flux) = EJmax sqrt(cos^2(pi flux) + d^2 sin^2(pi flux))
    ej : float
        Maximum Josephson energy EJmax in GHz (the value at flux = 0).
    ec : float
        Charging energy in GHz.
    ng : float
        Offset charge (0 = the charge-insensitive sweet spot).
    ncut : int
        Truncation level for the charge basis.
    n_levels : int
        Number of energy levels to consider.
    flux : float
        External flux through the SQUID loop in units of the flux quantum
        (0 = the top sweet spot, EJ = EJmax; 0.5 = the bottom, EJ = d EJmax).
    d : float
        SQUID junction asymmetry, d = (EJ2 - EJ1) / (EJ1 + EJ2) (0 = symmetric).
    """
    return scq.TunableTransmon(EJmax=ej, EC=ec, d=d, flux=flux, ng=ng, ncut=ncut,
                               truncated_dim=n_levels)


def make_resonator(f_res=5.0, n_res=12):
    """
    scqubits Oscillator: a harmonic readout resonator, H = f_res a†a.
    f_res : float
        Resonator frequency in GHz.
    n_res : int
        Fock-space truncation (number of photon levels kept).
    """
    return scq.Oscillator(E_osc=f_res, truncated_dim=n_res)


class Transmon_Resonator_Dynamics(TransmonQubit):
    """
    A scqubits TunableTransmon coupled to a readout resonator (scqubits Oscillator),
    as a simulation_tools TransmonQubit, so the pulses there (DrivePulse,
    XGate, YGate, RabiDrive) and apply_gate, fit_rabi, ... work on it
    unchanged. Every operator lives in the joint transmon ⊗ resonator space
    (dims [[n_levels, n_res], [n_levels, n_res]]), in the lab frame and in
    angular units (rad/ns, times in ns):

        H0       = 2 pi * readout_hamiltonian()      multilevel Jaynes-Cummings
        drive_op = (n / |<0|n|1>|) ⊗ 1               the drive acts on the transmon

    n is the transmon charge operator in its eigenbasis, normalized so a
    pulse's area is still its rotation angle on 0<->1. The pulses are tuned
    to the dressed qubit frequency f01_dressed (bare f01 + Lamb shift).

    Lindblad operators (c_ops): the transmon T1 and pure dephasing (from the
    scqubits noise models, see `coherence_times`) ⊗ 1, and the resonator
    decay sqrt(2 pi kappa) 1 ⊗ a. The qubit is slightly hybridized with the
    resonator, so the resonator decay also relaxes the qubit: Purcell decay
    appears in the simulation by itself (compare with `purcell_t1`).

    `populations` returns the transmon level populations with the resonator
    traced out, `resonator_populations` the photon-number distribution.
    """

    # ------------------------------------------------------------------ setup

    def __init__(self, tmon, resonator, g, kappa=None, noise_channels=None, q_cap=None,
                 a_cc=None):
        """
        tmon : scqubits.TunableTransmon (truncated_dim = number of transmon levels).
        resonator : scqubits.Oscillator (E_osc = f_res in GHz, truncated_dim =
            number of photon states).
        g, kappa : qubit-resonator coupling and resonator linewidth (GHz).
            kappa=None: no resonator decay.
        noise_channels : scqubits noise-channel names to include (default: all
            the transmon supports, see tmon.supported_noise_channels()).
        q_cap : fixed dielectric quality factor for t1_capacitive. None keeps the
            scqubits default, 1e6 (6 GHz / f01)^0.7 (Smith et al. 2020).
        a_cc : 1/f critical-current noise amplitude for tphi_1_over_f_cc. None
            keeps the scqubits default, 1e-7.
        """
        self.q_cap = q_cap
        self.a_cc = a_cc
        n = tmon.truncated_dim
        e = tmon.eigenvals(n)
        self.tmon = tmon
        self.resonator = resonator
        self.f_res = self.resonator.E_osc
        self.g = g
        self.kappa = kappa
        self.n_res = resonator.truncated_dim
        self.f01 = e[1] - e[0]  # GHz
        self.anharmonicity = (e[2] - e[1]) - self.f01  # GHz
        self.noise_channels = self._select_channels(noise_channels)
        self.t1, self.t_phi, self.t2 = self.coherence_times()

        c_ops = transmon_collapse_ops(n, self.t1, self.t_phi)
        super().__init__(omega_q=TWO_PI * self.f01, alpha=TWO_PI * self.anharmonicity,
                         n_levels=n, c_ops=c_ops)
        self.transmon_H0 = self.tmon.hamiltonian()
        # self.resonator_H0 = self.resonator.hamiltonian() no such command - do something else
        # charge operator <i|n|j> in the transmon eigenbasis (n x n numpy array)
        self.tmon_n_mat = tmon.matrixelement_table('n_operator', evals_count=n)
        self.tr_detuning = self.f01 - self.f_res
        _, _, chi_j = self.ladder_couplings()
        self.f_res_0 = self.f_res - chi_j[0]
        self.f_res_1 = self.f_res + chi_j[0] - (chi_j[1] if len(chi_j) > 1 else 0.0)

        # ---- joint transmon ⊗ resonator system, angular units (rad/ns)
        id_q, id_r = qt.qeye(n), qt.qeye(self.n_res)
        a = qt.Qobj(resonator.annihilation_operator())
        self._H0 = TWO_PI * self.readout_hamiltonian()
        # normalized so <0|drive_op|1> = 1: a pulse's area is then its rotation angle
        self._drive_op = qt.tensor(qt.Qobj(self.tmon_n_mat / abs(self.tmon_n_mat[0, 1])), id_r)
        self.c_ops = [qt.tensor(c, id_r) for c in c_ops]
        if kappa:
            self.c_ops.append(np.sqrt(TWO_PI * kappa) * qt.tensor(id_q, a))
        # total excitation number; the JC coupling conserves it (see free_evolution)
        self.n_total = qt.tensor(qt.num(n), id_r) + qt.tensor(id_q, a.dag() * a)
        # drive the qubit at its dressed frequency (bare f01 + Lamb shift)
        self.f01_dressed = self.dressed_frequencies(self.readout_hamiltonian())['f01']
        self.omega_q = TWO_PI * self.f01_dressed

    @property
    def H0(self):
        return self._H0

    @property
    def drive_op(self):
        return self._drive_op

    @property
    def ground_state(self):
        """|0>_transmon ⊗ |0>_resonator (an exact eigenstate of the RWA JC model)."""
        return qt.tensor(qt.basis(self.n_levels, 0), qt.basis(self.n_res, 0))

    def _diagonals(self, psi_traj):
        """Joint-basis populations at each step, shape (n_steps, n_levels, n_res)."""
        psi_traj = np.asarray(psi_traj)
        if psi_traj.ndim == 3:  # density matrices
            d = np.real(np.diagonal(psi_traj, axis1=1, axis2=2))
        else:  # kets
            d = np.abs(psi_traj.reshape(len(psi_traj), -1)) ** 2
        return d.reshape(len(d), self.n_levels, self.n_res)

    def populations(self, psi_traj):
        """Transmon level populations, resonator traced out (shape (n_steps, n_q))."""
        return self._diagonals(psi_traj).sum(axis=2)

    def resonator_populations(self, psi_traj):
        """Photon-number populations, transmon traced out (shape (n_steps, n_res))."""
        return self._diagonals(psi_traj).sum(axis=1)

    # -------------------------------------------------------------- coherence

    def _select_channels(self, noise_channels):
        supported = self.tmon.supported_noise_channels()
        if noise_channels is None:  # scqubits' default: every channel but t1_charge_impedance
            return [c for c in supported if c != 't1_charge_impedance']
        return [c for c in noise_channels if c in supported]

    def _noise_options(self, channel):
        """Keyword arguments for a scqubits noise channel (Q_cap and the critical-current amplitude)."""
        if channel == 't1_capacitive' and self.q_cap:
            return {'Q_cap': self.q_cap}
        if channel == 'tphi_1_over_f_cc' and self.a_cc:
            return {'A_noise': self.a_cc}
        return {}

    def coherence_times(self):
        """
        (T1, T_phi, T2) in ns of the 0<->1 transition from the scqubits noise
        models selected at construction (np.inf if no channel contributes);
        1/T2 = 1/(2 T1) + 1/T_phi.
        """
        t1_channels = [c for c in self.noise_channels if c.startswith('t1')]
        tphi_channels = [c for c in self.noise_channels if c.startswith('tphi')]
        t1_channels = [(c, self._noise_options(c)) if self._noise_options(c) else c for c in t1_channels]
        t1 = self.tmon.t1_effective(noise_channels=t1_channels) if t1_channels else np.inf
        rate_phi = sum(1.0 / getattr(self.tmon, c)(**self._noise_options(c)) for c in tphi_channels)
        t_phi = 1.0 / rate_phi if rate_phi else np.inf
        return t1, t_phi, t2_theory(t1, t_phi)

    def noise_channel_report(self):
        """Report lines: T1 of every scqubits T1 channel, its physical cause and whether it is included."""
        lines = ['T1 noise channels (1/T1 = sum of the included rates):']
        for c in (c for c in self.tmon.supported_noise_channels() if c.startswith('t1')):
            status = 'included' if c in self.noise_channels else 'excluded'
            lines.append(f'  {c}: T1 = {getattr(self.tmon, c)(**self._noise_options(c)) / 1e3:.4g} us ({status})')
            lines.append(f'      {T1_CHANNEL_INFO.get(c, "no description")}')
        for c in (c for c in self.tmon.supported_noise_channels() if c.startswith('tphi')):
            status = 'included' if c in self.noise_channels else 'excluded'
            lines.append(f'  {c}: T_phi = {getattr(self.tmon, c)(**self._noise_options(c)) / 1e3:.4g} us ({status})')
            lines.append(f'      {T_PHI_CHANNEL_INFO.get(c, "no description")}')
        return lines

    # ---------------------------------------------------------------- readout

    @property
    def chi(self):
        """
        Dispersive shift of the multilevel transmon (GHz):
            chi = (f_res_1 - f_res_0) / 2 = chi_0 - chi_1 / 2,   chi_j = g_j^2 / detuning_j
        (see ladder_couplings). The chi_1 term is the push of the |1>-|2>
        transition on the resonator; with g_1 = sqrt(2) g this is Koch et al.'s
        g^2 alpha / (Delta (Delta + alpha)). For n_levels = 2, or
        |Delta| >> |alpha|, it reduces to the two-level g^2 / Delta.
        """
        return 0.5 * (self.f_res_1 - self.f_res_0)

    @property
    def n_crit(self):
        """n_crit = detuning_qr^2 / (4 g01^2): the dispersive approximation needs n << n_crit."""
        return self.tr_detuning ** 2 / (4 * self.g01 ** 2)

    @property
    def g01(self):
        """Coupling of the 0<->1 transition to the resonator, g |<0|n|1>| (GHz)."""
        return self.g * abs(self.tmon_n_mat[0, 1])

    def ladder_couplings(self):
        """
        Nearest-neighbour data of the transmon ladder, for j = 0 .. n_levels-2:
            g_j     = g |<j|n|j+1>|                  coupling of j <-> j+1 (g_0 = g01)
            detuning_j = (E_{j+1} - E_j) - f_r          detuning of j <-> j+1 from the resonator
            chi_j   = g_j^2 / detuning_j                partial dispersive shift
        All in GHz. For a transmon g_j ~ sqrt(j+1) g, like a harmonic oscillator.
        """
        n_mat = self.tmon_n_mat
        e = self.tmon.eigenvals(self.n_levels)
        j = np.arange(self.n_levels - 1)
        # g_j = self.g * np.abs(n_mat[j, j + 1]) / abs(n_mat[0, 1])
        g_j = self.g * np.abs(n_mat[j, j + 1])
        detuning_j = np.diff(e) - self.f_res
        chi_j = g_j ** 2 / detuning_j
        return g_j, detuning_j, chi_j

    def readout_hamiltonian(self, dispersive=False):
        """
        Multilevel transmon ⊗ resonator Hamiltonian (qutip, GHz, hbar = 1),
        keeping all `n_levels` transmon levels; basis(n_levels, j) = |j>.

        Generalized Jaynes-Cummings (dispersive=False, rotating-wave approx.):
            H = sum_j E_j |j><j| + f_r a†a
                + sum_j g_j (a† |j><j+1| + a |j+1><j|)
        with E_j = E_j - E_0 and g_j, detuning_j, chi_j from `ladder_couplings`.
        Each photon can only move the transmon one rung (j <-> j+1). For
        n_levels = 2 this is the usual two-level JC model.

        Dispersive (second order in g_j / detuning_j): |j, n> is pushed by its two
        neighbours |j+1, n-1> (shift -n chi_j) and |j-1, n+1> (shift
        +(n+1) chi_{j-1}), which gives the diagonal Hamiltonian
            H = sum_j [E_j + chi_{j-1}] |j><j| + sum_j (f_r + chi_{j-1} - chi_j) |j><j| a†a
        (chi_{-1} = 0). Level j only sets the resonator frequency
        f_r + chi_{j-1} - chi_j; the 0/1 readout shift is
        (f_res_1 - f_res_0) / 2 = chi_0 - chi_1 / 2, Koch et al.'s chi.
        Valid for g_j sqrt(n+1) << |detuning_j|. The top level has no j+1 in the
        truncated space, so its shift is a truncation artefact; keep it unused.
        """
        n_q = self.tmon.truncated_dim
        n_r = self.resonator.truncated_dim

        g_j, _, chi_j = self.ladder_couplings()
        e = self.tmon.eigenvals(n_q)
        e = e - e[0]
        # scqubits returns operators as numpy arrays; wrap as Qobj for qutip
        a = qt.Qobj(self.resonator.annihilation_operator())
        n_op = a.dag() * a
        id_r = qt.qeye(n_r)
        proj = lambda j, k: qt.basis(n_q, j) * qt.basis(n_q, k).dag()  # |j><k|

        if dispersive:
            chi_below = np.concatenate([[0.0], chi_j])        # chi_{j-1}
            chi_above = np.concatenate([chi_j, [0.0]])        # chi_j (0 for the top level)
            H = 0
            for j in range(n_q):
                H += qt.tensor(proj(j, j), (e[j] + chi_below[j]) * id_r
                               + (self.f_res + chi_below[j] - chi_above[j]) * n_op)
            return H

        H = qt.tensor(qt.Qobj(np.diag(e)), id_r) + qt.tensor(qt.qeye(n_q), self.f_res * n_op)
        for j, gj in enumerate(g_j):
            H += gj * (qt.tensor(proj(j, j + 1), a.dag()) + qt.tensor(proj(j + 1, j), a))
        return H

    @staticmethod
    def dressed_frequencies(H):
        """
        Dressed frequencies (GHz) from the eigenstates of a qubit ⊗ resonator
        Hamiltonian `H`, labelled by their largest overlap with the bare
        |qubit level j, photon number k>: 'f01' (resonator in |0>), 'f_res_0' /
        'f_res_1' (resonator frequency with the qubit in level 0 / 1) and the
        dispersive shift 'chi' = (f_res_1 - f_res_0) / 2.
        """
        n_q, n_r = H.dims[0]
        evals, evecs = H.eigenstates()

        def dressed(j, k):
            bare = qt.tensor(qt.basis(n_q, j), qt.basis(n_r, k))
            return evals[int(np.argmax([abs(bare.overlap(v)) for v in evecs]))] # largest overlap with the bare state |j, k>

        e00, e10, e01, e11 = dressed(0, 0), dressed(1, 0), dressed(0, 1), dressed(1, 1)
        f_res_0, f_res_1 = e01 - e00, e11 - e10
        return {'f01': e10 - e00, 'f_res_0': f_res_0, 'f_res_1': f_res_1,
                'chi': 0.5 * (f_res_1 - f_res_0)}

    def readout_summary(self):
        """
        Dressed frequencies of the exact Jaynes-Cummings model ('jc'), of the
        dispersive Hamiltonian ('disp') and of the full multilevel transmon
        ('transmon', see transmon_readout_hamiltonian), next to the analytic
        prediction ('analytic': f_r -/+ chi for g/e, f_q + chi for the qubit),
        the multilevel analytic shift 'chi_transmon', and n_crit.
        """
        _, _, chi_j = self.ladder_couplings()
        return {'jc': self.dressed_frequencies(self.readout_hamiltonian()),
                'transmon': self.dressed_frequencies(self.readout_hamiltonian()),
                'chi_transmon': self.chi,
                'disp': self.dressed_frequencies(self.readout_hamiltonian(dispersive=True)),
                'analytic': {'f01': self.f01 + self.chi, 'f_res_0': self.f_res - self.chi,
                             'f_res_1': self.f_res + self.chi, 'chi': self.chi},
                'n_crit': self.n_crit}

    def purcell_t1(self):
        """
        Purcell-limited T1 (ns): gamma = kappa (g01/detuning)^2 (angular units, kappa
        in GHz as a rate/2pi), valid in the dispersive regime |detuning| >> g01.
        """
        return 1.0 / (TWO_PI * self.kappa * (self.g01 / self.tr_detuning) ** 2)

    @property
    def t1_expected(self):
        """T1 (ns) expected in the simulation: scqubits channels + Purcell, 1/T1 = 1/T1_scq + 1/T1_purcell."""
        purcell_rate = 1.0 / self.purcell_t1() if self.kappa else 0.0
        return 1.0 / (1.0 / self.t1 + purcell_rate)

    @property
    def t2_expected(self):
        """T2 (ns) expected in the simulation: 1/T2 = 1/(2 T1_expected) + 1/T_phi."""
        return t2_theory(self.t1_expected, self.t_phi)

    # --------------------------------------------------------------- dynamics

    def free_evolution(self, rho0, times, f_frame=None):
        """
        Undriven Lindblad evolution of transmon ⊗ resonator from rho0, returned
        at `times` (uniformly spaced; rho0 is the state at times[0]), in the
        frame rotating at f_frame (GHz, default f01_dressed):
            H = H0 - 2 pi f_frame N_tot,    N_tot = transmon level + photon number.
        The JC coupling conserves N_tot, so this frame is exact and H stays
        time-independent. The qubit-resonator detuning still makes GHz
        oscillations, which would force an ODE solver into ~1e7 steps over
        microseconds; instead the Liouvillian propagator exp(L dt) is
        computed once and applied step by step (exact, any length of time).
        """
        f_frame = self.f01_dressed if f_frame is None else f_frame
        times = np.asarray(times, dtype=float)
        dt = times[1] - times[0]
        if not np.allclose(np.diff(times), dt):
            raise ValueError('free_evolution needs uniformly spaced times')
        H = self.H0 - TWO_PI * f_frame * self.n_total
        # H = self.H0
        step = expm(qt.liouvillian(H, self.c_ops).full() * dt)
        dim = rho0.shape[0]
        vec = rho0.full().ravel(order='F')  # column stacking, as qutip's superoperators
        states = []
        for _ in times:
            states.append(qt.Qobj(vec.reshape(dim, dim, order='F'), dims=rho0.dims))
            vec = step @ vec
        return states

    def measure_t1(self, pulse=None, t_max=None, n_points=60, **kwargs):
        """
        Excite |0, 0 photons> with `pulse` (default XGate(pi)), decay freely
        and fit the transmon P1 = a exp(-t/T1). Includes the Purcell decay
        through the resonator, so compare with t1_expected. `t_max` in ns.
        Returns (t1_fit [ns], t [ns], p1, fit curve on t).
        """
        pulse = XGate(np.pi, sigma=2.0, **kwargs) if pulse is None else pulse
        _, traj = self.apply_gate(pulse, psi0=qt.ket2dm(self.ground_state))
        t = np.linspace(0, t_max or 3 * self.t1_expected, n_points)
        states = self.free_evolution(qt.Qobj(traj[-1], dims=self.H0.dims), t)
        p1 = self.populations([s.full() for s in states])[:, 1]
        model = lambda x, tau, a: a * np.exp(-x / tau)
        popt, _ = curve_fit(model, t, p1, p0=[self.t1_expected, p1[0]])
        return popt[0], t, p1, model(t, *popt)

    def measure_t2(self, pulse=None, t_max=None, detuning=None, n_points=1000, **kwargs):
        """
        Ramsey: pulse - wait t - pulse, with `pulse` (default XGate(pi/2))
        driven `detuning` GHz above f01_dressed (default: 20 fringes over the
        window); `t_max` in ns. The pulse is simulated once, in the lab frame,
        as a unitary U on transmon ⊗ resonator (decoherence during the ~tens of
        ns pulse is neglected: a superoperator of the joint space would be
        (n_levels n_res)^2 wide and very slow to compute). The wait is free
        evolution with decoherence in the frame rotating at the drive
        frequency, where the second pulse acts like the first (up to
        counter-rotating terms), so
            P1(t) = Tr_res <1| U ( W(t)[ R U |0,0><0,0| U^dag R^dag ] ) U^dag |1>,
        with R moving the state after the first pulse into that frame.
        Fits P1 = b + a exp(-t/T2) cos(2 pi detuning t + phi) and returns
        (t2_fit [ns], t [ns], p1, fit curve on t, (lower, upper) decay
        envelope b -/+ |a| exp(-t/T2)).
        """
        t_max = t_max or 3 * self.t2_expected
        detuning = detuning or 20.0 / t_max
        pulse = XGate(np.pi / 2, **kwargs) if pulse is None else copy.copy(pulse)
        f_drive = self.f01_dressed + detuning
        pulse.drive_frequency = TWO_PI * f_drive

        # pulse on [0, duration], so the drive carrier and the frame agree at t = 0
        H, t_pulse = self.driven_hamiltonian(pulse, t0=pulse.n_sigma * pulse.sigma)
        # propagator evolves every joint basis state, including high ones like
        # |3, n_res-1> whose lab-frame phase spins at ~2 pi (E_3 + (n_res-1) f_res),
        # so it needs far more ODE steps than evolving a single state
        U = qt.propagator(qt.QobjEvo(H, tlist=t_pulse), t_pulse[-1],
                          options={'nsteps': 10 ** 7})

        def apply_s(rho):
            return U * rho * U.dag()

        R = (1j * TWO_PI * f_drive * t_pulse[-1] * self.n_total).expm()
        rho1 = R * apply_s(qt.ket2dm(self.ground_state)) * R.dag()
        # Nyquist needs > 2 samples per fringe; 4 keeps the fit and the drawn curve faithful
        n_points = max(n_points, int(4 * detuning * t_max))
        t = np.linspace(0, t_max, n_points)
        states = self.free_evolution(rho1, t, f_frame=f_drive)
        p1 = self.populations([apply_s(s).full() for s in states])[:, 1]
        # fringe frequency left free (the Lamb shift / pulse detuning can move it
        # slightly); start from the FFT peak, phase from a linear least squares
        f0, freqs, spec = fft_peak(p1 - p1.mean(), t[1] - t[0], 8 * len(t))
        amplitude, phase = sinusoid_amp_phase(t, p1 - p1.mean(), f0)
        fit = lambda x, tau, a, b, phi, f: b + a * np.exp(-x / tau) * np.cos(TWO_PI * f * x + phi)
        popt, _ = curve_fit(fit, t, p1, p0=[t_max / 3, amplitude, p1.mean(), phase, f0])
        tau, a, b = popt[:3]
        # kept for inspection: the FFT the fit starts from, next to the drive
        self.ramsey_fft = {'freqs': freqs, 'spectrum': spec / spec.max(), 'f_peak': f0, 'f_fit': abs(popt[4]),
                           'detuning': detuning, 'f_drive': f_drive, 'f01_dressed': self.f01_dressed}
        decay = abs(a) * np.exp(-t / tau)
        return abs(tau), t, p1, fit(t, *popt), (b - decay, b + decay)


def transmon_params(f01, anharmonicity):
    """(EJmax, EC) in GHz that give make_transmon the requested f01 and f12 - f01 at flux = 0."""
    def mismatch(x):
        e = make_transmon(ej=x[0], ec=x[1]).eigenvals(3)
        return [e[1] - e[0] - f01, (e[2] - e[1]) - (e[1] - e[0]) - anharmonicity]

    ec = -anharmonicity  # transmon limit: alpha ~ -EC, f01 ~ sqrt(8 EJ EC) - EC
    return tuple(fsolve(mismatch, [(f01 + ec) ** 2 / (8 * ec), ec]))


def resonator_params(f01, anharmonicity, f_res, chi, n_levels=4, n_res=12):
    """
    The resonator counterpart of transmon_params: bare parameters that make the
    coupled Transmon_Resonator_Dynamics reproduce the measured (dressed) values.

    f01 : measured qubit frequency, GHz.
    anharmonicity : measured f12 - f01, GHz (negative).
    f_res : measured resonator frequency with the qubit in |0>, GHz.
    chi : dispersive shift (f_res_1 - f_res_0) / 2, GHz. Only its magnitude is
        used, the sign follows from the detuning.

    Returns (f_res_bare, g, f01_bare) in GHz: f_res_bare goes to make_resonator,
    g to Transmon_Resonator_Dynamics, and f01_bare (f01 without the Lamb shift)
    to transmon_params. g multiplies the charge matrix elements (see
    ladder_couplings), so the 0-1 coupling is g |<0|n|1>|.
    """
    def mismatch(x):
        f01_bare, f_res_bare, g = x
        tmon = make_transmon(*transmon_params(f01_bare, anharmonicity), n_levels=n_levels)
        # one noise channel: it does not affect the frequencies, and coherence_times needs one
        dyn = Transmon_Resonator_Dynamics(tmon, make_resonator(f_res_bare, n_res), g=g,
                                          noise_channels=['t1_capacitive'])
        d = dyn.dressed_frequencies(dyn.readout_hamiltonian())
        return [d['f01'] - f01, d['f_res_0'] - f_res, abs(d['chi']) - abs(chi)]

    # initial guess from the dispersive formula chi = g01^2 alpha / (delta (delta + alpha))
    delta = f01 - f_res
    shift = delta * (delta + anharmonicity) / anharmonicity
    g01 = np.sqrt(abs(chi * shift))
    tmon = make_transmon(*transmon_params(f01, anharmonicity))
    n01 = abs(tmon.matrixelement_table('n_operator', evals_count=2)[0, 1])
    guess = [f01 - g01 ** 2 / delta, f_res + np.copysign(chi, shift), g01 / n01]

    solution = fsolve(mismatch, guess, epsfcn=1e-10)
    error = np.max(np.abs(mismatch(solution)))
    if error > 1e-6:  # 1 kHz
        raise ValueError(f'resonator_params did not converge (off by {error * 1e6:.1f} kHz); '
                         'check that the values are in the dispersive regime and in GHz')
    f01_bare, f_res_bare, g = solution
    return f_res_bare, abs(g), f01_bare


def fit_phase(phis, p):
    """
    Linear least squares of P(phi) = a + c cos(2 pi phi) + s sin(2 pi phi)
    = a + A cos(2 pi (phi - phi*)). Returns (phi* in turns, A).
    """
    phis = np.asarray(phis)
    basis = np.column_stack([np.ones_like(phis), np.cos(TWO_PI * phis), np.sin(TWO_PI * phis)])
    _, c, s = np.linalg.lstsq(basis, p, rcond=None)[0]
    return (np.arctan2(s, c) / TWO_PI) % 1, np.hypot(c, s)


class Coupled_Transmons:
    """
    Two scqubits TunableTransmons (control and target) with a fixed, always-on
    capacitive coupling, and the flux-tuned CZ gate between them:

        H = sum_j E_j^c(flux) |j><j|_c + sum_j E_j^t |j><j|_t + g (b_c† b_t + b_c b_t†)

    b = sum_j r_j |j><j+1|, r_j = |<j|n|j+1>| / |<0|n|1>| (~ sqrt(j+1)), with the
    energies and charge matrix elements from scqubits (rotating-wave approx.).

    A square flux pulse tunes the control down until |11> is resonant with |20>.
    They are coupled with J = g r_1 (~ sqrt(2) g), so after t_CZ = 1 / (2 J) the
    population has swung |11> -> |20> -> |11> and picked up a phase pi.

    States are |n_c n_t>, control first. The computational states are the
    eigenstates at the idle bias (flux = 0) and gates are expressed in the frame
    rotating at the idle qubit frequencies. Frequencies in GHz (J and g are
    divided by 2 pi), times in ns, flux in flux quanta. The pulse edges are
    instantaneous for the coupling and adiabatic for each transmon (its level
    index is kept). Single-qubit rotations are ideal and instantaneous.

    The flux pulse is solved with qutip's master equation (mesolve), with T1 and
    pure dephasing of both transmons from the scqubits noise models (see
    coherence_times; decoherence=False switches them off).

    `populations` (as in simulation_tools.TransmonQubit) gives the population of
    every |n_c n_t> along a trajectory from cz_evolution.
    """

    COMPUTATIONAL = [(0, 0), (0, 1), (1, 0), (1, 1)]
    CZ_IDEAL = np.diag([1, 1, 1, -1]).astype(complex)
    SOLVER_OPTIONS = {'nsteps': 100000, 'atol': 1e-10, 'rtol': 1e-8}

    populations = TransmonQubit.populations

    # ------------------------------------------------------------------ setup

    def __init__(self, f_control=5.787, f_target=5.123, alpha_control=-0.2,
                 alpha_target=-0.2, j_coupling=0.010, n_levels=4, decoherence=True,
                 f_res_control=7.451, f_res_target=7.116,
                 chi_control=0.001, chi_target=0.001,          # PLACEHOLDERS
                 kappa_control=0.001, kappa_target=0.001):     # PLACEHOLDERS
        """
        f_control, f_target : 0-1 frequencies at the idle (sweet-spot) bias, GHz.
        alpha_control, alpha_target : anharmonicities at the idle bias, GHz.
        j_coupling : J/2pi of the |11>-|20> transition in GHz (g = J / r_1).
        n_levels : levels kept per transmon.
        decoherence : include T1 and dephasing in the master equation.
        f_res_control, f_res_target : readout resonator frequencies, GHz.
        chi_control, chi_target : dispersive shifts, GHz (placeholders: replace
            with the measured values).
        kappa_control, kappa_target : resonator linewidths, GHz (placeholders).
            The resonators are not part of the two-qubit Hamiltonian; they only
            shorten T1 through Purcell decay.
        """
        self.n_levels = n_levels
        self.decoherence = decoherence
        # bare resonator and coupling parameters of each qubit, for qubit_noise
        self.readout = {}
        for qubit, f01, alpha, f_res, chi, kappa in [
                ('control', f_control, alpha_control, f_res_control, chi_control, kappa_control),
                ('target', f_target, alpha_target, f_res_target, chi_target, kappa_target)]:
            f_res_bare, g_res, f01_bare = resonator_params(f01, alpha, f_res, chi)
            ej, ec = transmon_params(f01_bare, alpha)
            self.readout[qubit] = dict(ej=ej, ec=ec, f_res=f_res_bare, g=g_res, kappa=kappa)
        self.ej_control, self.ec_control = transmon_params(f_control, alpha_control)
        self.ej_target, self.ec_target = transmon_params(f_target, alpha_target)
        self.e_target, self.b_target = self._ladder(self.ej_target, self.ec_target)
        _, b_idle = self._ladder(self.ej_control, self.ec_control)
        self.g = j_coupling / b_idle[1, 2]

        self.f_target = self.e_target[1]
        self.f_control = self.control_levels(0.0)[1]

        # ---- 1. the CZ point
        # The CZ needs |11> and |20> at the same energy, i.e. f12 of the control =
        # f01 of the target. Flux lowers the control's frequencies, so brentq
        # searches between 0 and 0.4 flux quanta for the zero of cz_detuning.
        self.cz_flux = brentq(self.cz_detuning, 0.0, 0.4)
        # J = <20|H|11> = g * r_1, with r_1 of the control taken at that flux
        # (it sets the gate time, cz_duration = 1 / (2 J)).
        _, b_cz = self._ladder(self.ej_control, self.ec_control, self.cz_flux)
        self.j = self.g * b_cz[1, 2]

        # ---- 2. the states of the idle system
        # The coupling is always on, so the true stationary states at flux = 0 are
        # not exactly the bare |n_c n_t> but have a small admixture of their
        # neighbours ("dressed" states). These are what we use as |00>, |01>, ...
        # Diagonalizing H gives them as the columns of evecs, sorted by energy,
        # so we still have to find which column is which.
        evals, evecs = np.linalg.eigh(self.hamiltonian(0.0))
        self.idle_energies, self.idle_states = {}, {}  # both keyed by (n_c, n_t)
        for n_c in range(n_levels):
            for n_t in range(n_levels):
                bare = self._index(n_c, n_t)  # position of the bare |n_c n_t> in the vector
                # evecs[bare] = how much of |n_c n_t> each eigenvector contains
                i = int(np.argmax(np.abs(evecs[bare])))
                self.idle_energies[n_c, n_t] = evals[i]
                # an eigenvector's overall sign is arbitrary: choose it so that
                # the |n_c n_t> component is positive, or superpositions of these
                # states could pick up random minus signs
                self.idle_states[n_c, n_t] = evecs[:, i] * np.sign(evecs[bare, i].real)

    def _ladder(self, ej, ec, flux=0.0):
        """(level energies above the ground state, lowering operator b) of one transmon."""
        tmon = make_transmon(ej=ej, ec=ec, flux=flux, n_levels=self.n_levels)
        e = tmon.eigenvals(self.n_levels)
        n_mat = np.abs(tmon.matrixelement_table('n_operator', evals_count=self.n_levels))
        return e - e[0], np.diag(np.diagonal(n_mat, 1) / n_mat[0, 1], 1)

    def _index(self, n_c, n_t):
        return n_c * self.n_levels + n_t

    # --------------------------------------------------------------- spectrum

    def control_levels(self, flux):
        """Energies (GHz, above the ground state) of the control at `flux`."""
        return self._ladder(self.ej_control, self.ec_control, flux)[0]

    def cz_detuning(self, flux):
        """Delta = f12 of the control - f01 of the target (GHz), zero at the CZ point."""
        e = self.control_levels(flux)
        return (e[2] - e[1]) - self.f_target

    def hamiltonian(self, flux=0.0):
        """H / h (GHz, numpy array, dimension n_levels^2) with the control at `flux`."""
        e_c, b_c = self._ladder(self.ej_control, self.ec_control, flux)
        identity = np.eye(self.n_levels)
        hop = np.kron(b_c.T, self.b_target)  # b_c† b_t
        return (np.kron(np.diag(e_c), identity) + np.kron(identity, np.diag(self.e_target))
                + self.g * (hop + hop.T))

    @property
    def cz_duration(self):
        """t_CZ = pi / J = 1 / (2 J/2pi), in ns."""
        return 1.0 / (2 * self.j)

    @property
    def static_zz(self):
        """Always-on ZZ shift E11 - E10 - E01 + E00 at idle (GHz), from the fixed coupling."""
        e = self.idle_energies
        return e[1, 1] - e[1, 0] - e[0, 1] + e[0, 0]

    # ------------------------------------------------------------ decoherence

    def qubit_noise(self, qubit, flux=0.0):
        """
        'control' or 'target' at `flux` with its readout resonator, as a
        Transmon_Resonator_Dynamics: gives t1_expected (with Purcell) and t_phi.
        """
        p = self.readout[qubit]
        tmon = make_transmon(ej=p['ej'], ec=p['ec'], flux=flux, n_levels=self.n_levels)
        return Transmon_Resonator_Dynamics(tmon, make_resonator(p['f_res']), g=p['g'], kappa=p['kappa'])

    def collapse_ops(self, flux=0.0):
        """Lindblad operators of both transmons with the control at `flux`."""
        if not self.decoherence:
            return []
        n = self.n_levels
        identity = qt.qeye(n)
        control, target = (
            transmon_collapse_ops(n, q.t1_expected, q.t_phi)
            for q in (self.qubit_noise('control', flux), self.qubit_noise('target')))
        return ([qt.tensor(c, identity) for c in control]
                + [qt.tensor(identity, c) for c in target])

    # --------------------------------------------------------------- dynamics

    def _qobj(self, matrix):
        """numpy operator on both transmons as a two-transmon qutip Qobj."""
        return qt.Qobj(matrix, dims=[[self.n_levels] * 2] * 2)

    def _rotating_hamiltonian(self, flux):
        """
        H in rad/ns in the frame rotating at the target frequency,
        H - f_target * (total excitation number). The coupling conserves that
        number, so the frame is exact, and mesolve no longer has to follow the
        ~5 GHz oscillations.
        """
        levels = np.arange(self.n_levels)
        n_total = np.diag(np.add.outer(levels, levels).ravel())
        return self._qobj(TWO_PI * (self.hamiltonian(flux) - self.f_target * n_total))

    def evolve(self, rho0, flux, times):
        """
        Master-equation evolution during a flux pulse to `flux`: density matrices
        at `times` (rho0 is the state at times[0]), one per time, in the rotating
        frame of _rotating_hamiltonian.
        """
        result = qt.mesolve(self._rotating_hamiltonian(flux), self._qobj(rho0), times,
                            c_ops=self.collapse_ops(flux),
                            options={**self.SOLVER_OPTIONS, 'store_states': True})
        return np.array([state.full() for state in result.states])

    def cz_evolution(self, flux, times, initial=(1, 1)):
        """
        Density matrices over time during the flux pulse, starting in the idle
        state |n_c n_t> = `initial`, written in the idle-state basis, so that
        self.populations(traj)[:, self._index(n_c, n_t)] is the population of |n_c n_t>.
        """
        psi = self.idle_states[initial]
        traj = self.evolve(np.outer(psi, psi.conj()), flux, times)
        # columns ordered like _index
        basis = np.column_stack([self.idle_states[n_c, n_t] for n_c in range(self.n_levels)
                                 for n_t in range(self.n_levels)])
        return basis.conj().T @ traj @ basis

    def chevron(self, fluxes, times):
        """P(target = 1) after preparing |11> and pulsing, shape (len(fluxes), len(times))."""
        target_excited = [self._index(n_c, 1) for n_c in range(self.n_levels)]
        return np.array([self.populations(self.cz_evolution(flux, times))[:, target_excited].sum(axis=1)
                         for flux in fluxes])

    # --------------------------------------------------------------- the gate
    # With decoherence the gate is no longer a matrix but a map between density
    # matrices of the computational states. It is stored as an array G, where
    # G[a, b] is the output for the input |a><b|.

    def flux_pulse_channel(self, flux, t):
        """
        The flux pulse as a map G on the computational states, in the idle
        rotating frame. The Liouvillian is constant during the pulse, so its
        propagator exp(L t) is exact and works for any input, as in
        Transmon_Resonator_Dynamics.free_evolution (qt.propagator takes ~40 s
        per call). Leakage shows up as lost trace.
        """
        liouvillian = qt.liouvillian(self._rotating_hamiltonian(flux), self.collapse_ops(flux))
        S = expm(liouvillian.full() * t)

        n_states = len(self.COMPUTATIONAL)
        basis = np.column_stack([self.idle_states[s] for s in self.COMPUTATIONAL])
        # from the solver's frame to the one rotating at each qubit's idle frequency
        e0 = self.idle_energies[0, 0]
        f_c = self.idle_energies[1, 0] - e0
        f_t = self.idle_energies[0, 1] - e0
        phase = np.array([np.exp(1j * TWO_PI * t * (n_c * f_c + n_t * f_t - (n_c + n_t) * self.f_target))
                          for n_c, n_t in self.COMPUTATIONAL])
        frame = np.outer(phase, phase.conj())

        dim = self.n_levels ** 2
        G = np.empty((n_states,) * 4, dtype=complex)
        for a in range(n_states):
            for b in range(n_states):
                rho_in = np.outer(basis[:, a], basis[:, b].conj())
                rho_out = (S @ rho_in.ravel(order='F')).reshape(dim, dim, order='F')
                G[a, b] = frame * (basis.conj().T @ rho_out @ basis)
        return G

    @staticmethod
    def apply_channel(G, rho):
        """Output density matrix of the map G for the input rho."""
        return np.einsum('ab,abij->ij', rho, G)

    @staticmethod
    def local_phases(G):
        """(control, target) virtual-Z corrections in turns, from the coherences with |00>."""
        phi_c = -np.angle(G[2, 0][2, 0]) / TWO_PI
        phi_t = -np.angle(G[1, 0][1, 0]) / TWO_PI
        return phi_c % 1, phi_t % 1

    @staticmethod
    def conditional_phase(G):
        """Phase of |11> beyond the two single-qubit phases, in radians (pi for a CZ)."""
        return np.angle(G[3, 0][3, 0] / (G[2, 0][2, 0] * G[1, 0][1, 0])) % TWO_PI

    def cz_gate(self, flux, t, phases=None):
        """
        Flux pulse followed by virtual Z on both qubits, as a map G. phases =
        (phi_c, phi_t) in turns; None uses the exact corrections from local_phases.
        """
        G = self.flux_pulse_channel(flux, t)
        phi_c, phi_t = self.local_phases(G) if phases is None else phases
        Z = np.kron(ZGate(TWO_PI * phi_c).unitary(), ZGate(TWO_PI * phi_t).unitary())
        return Z @ G @ Z.conj().T

    def gate_fidelity(self, G):
        """Average gate fidelity of the (possibly leaky) map G with the ideal CZ."""
        n_states = len(self.COMPUTATIONAL)
        u = np.diag(self.CZ_IDEAL)
        overlap = sum(np.conj(u[a]) * u[b] * G[a, b][a, b]
                      for a in range(n_states) for b in range(n_states))
        trace = sum(np.trace(G[a, a]) for a in range(n_states))
        return np.real(overlap + trace) / (n_states * (n_states + 1))

    def calibrate_cz(self):
        """(flux, t) that maximize the CZ fidelity, starting from the analytic CZ point."""
        flux0, t0 = self.cz_flux, self.cz_duration

        def infidelity(x):  # x[0] in units of 1e-4 flux quanta, x[1] in ns
            return 1 - self.gate_fidelity(self.cz_gate(flux0 + 1e-4 * x[0], t0 + x[1]))

        res = minimize(infidelity, [0.0, 0.0], method='Nelder-Mead',
                       options={'initial_simplex': [[0, 0], [5, 0], [0, 3]],
                                'xatol': 1e-2, 'fatol': 1e-7})
        return flux0 + 1e-4 * res.x[0], t0 + res.x[1]

    # ------------------------------------------------------------ experiments

    def phase_compensation(self, flux, t, qubit, phis):
        """
        Ramsey of one qubit ('control' or 'target') with the other left in |0>:
        X_pi/2 - flux pulse - virtual Z(phi) - X_pi/2. Returns P(qubit = 1) for
        each phi (turns); fit_phase gives the correction.
        """
        def on_qubit(u):
            return np.kron(u, np.eye(2)) if qubit == 'control' else np.kron(np.eye(2), u)

        excited = [2, 3] if qubit == 'control' else [1, 3]
        x90 = XGate(np.pi / 2).unitary()
        psi = on_qubit(x90)[:, 0]
        rho = self.apply_channel(self.flux_pulse_channel(flux, t), np.outer(psi, psi.conj()))
        p = []
        for phi in phis:
            U = on_qubit(x90 @ ZGate(TWO_PI * phi).unitary())
            p.append(np.real(np.diag(U @ rho @ U.conj().T))[excited].sum())
        return np.array(p)

    def bell_state(self, flux, t, phases=None):
        """
        Y_pi/2 on both qubits - CZ - Y_-pi/2 on the control, which gives
        |Phi-> = (|00> - |11>)/sqrt(2). Returns the density matrix (basis 00, 01, 10, 11).
        """
        y90 = YGate(np.pi / 2).unitary()
        psi = np.kron(y90, y90)[:, 0]
        rho = self.apply_channel(self.cz_gate(flux, t, phases), np.outer(psi, psi.conj()))
        U = np.kron(YGate(-np.pi / 2).unitary(), np.eye(2))
        return U @ rho @ U.conj().T

    # ------------------------------------------------------------ spin locking

    def _target_rotation(self, gate):
        """
        Ideal single-qubit `gate` on the target as an operator on the two-transmon
        space: it acts on the idle states |n_c 0>, |n_c 1> for every n_c (so it
        does not care what the control is doing) and leaves the other levels alone.
        """
        n = self.n_levels
        u = np.eye(n, dtype=complex)
        u[:2, :2] = gate.unitary()
        basis = np.column_stack([self.idle_states[n_c, n_t] for n_c in range(n) for n_t in range(n)])
        return basis @ np.kron(np.eye(n), u) @ basis.conj().T

    def target_frequency(self, spectator=0):
        """0-1 frequency (GHz) of the target with the control in |spectator> (dressed by the coupling)."""
        return self.idle_energies[spectator, 1] - self.idle_energies[spectator, 0]

    def spin_lock(self, omega, spectator=0, t_max=None, n_points=None):
        """
        Spin locking of the target qubit, with the control idling in |spectator>:
        Y_pi/2 (puts the target on +x) - lock drive along x for time t - Y_-pi/2.
        The drive is resonant with the target when the control is in |0>, so with
        the control in |1> it is detuned by the ZZ shift, which tilts the lock axis.

        The drive is applied in the frame rotating at that frequency (RWA), with
        Rabi frequency `omega` (GHz, the 0-1 transition: the other levels follow
        the ladder operator b of the target). Both transmons decay and dephase as
        in the CZ (collapse_ops). The lock is exact for any t from the Liouvillian
        propagator, like Transmon_Resonator_Dynamics.free_evolution; the pulses are
        ideal and instantaneous.

        t_max : ns, default 3 T2 of the target. n_points : default 4 samples per
        period of the fastest oscillation sqrt(omega^2 + detuning^2).
        Returns (t [ns], P(target = 1) after the last pulse). A locked state ends
        at P1 = 0, and decays to 1/2.
        """
        n = self.n_levels
        if t_max is None:
            if not self.decoherence:
                raise ValueError('without decoherence there is no natural t_max: pass it')
            t_max = 3 * self.qubit_noise('target').t2_expected
        f_drive = self.target_frequency(0)
        detuning = self.target_frequency(spectator) - f_drive
        if n_points is None:
            n_points = max(60, int(4 * np.hypot(omega, detuning) * t_max) + 1)
        t = np.linspace(0, t_max, n_points)

        levels = np.arange(n)
        n_total = np.diag(np.add.outer(levels, levels).ravel())
        lock = np.kron(np.eye(n), self.b_target + self.b_target.T)
        H = self._qobj(TWO_PI * (self.hamiltonian(0.0) - f_drive * n_total + 0.5 * omega * lock))
        step = expm(qt.liouvillian(H, self.collapse_ops(0.0)).full() * (t[1] - t[0]))

        # P(target = 1) after the closing pulse: tr(M rho), with M in the idle basis
        basis = np.column_stack([self.idle_states[n_c, n_t] for n_c in range(n) for n_t in range(n)])
        target_excited = basis @ np.diag([float(n_t == 1) for _ in range(n) for n_t in range(n)]) @ basis.conj().T
        close = self._target_rotation(YGate(-np.pi / 2))
        readout = (close.conj().T @ target_excited @ close).ravel()  # row-major: tr(M rho) = sum M[j, i] rho[i, j]

        psi = self.idle_states[spectator, 0]
        start = self._target_rotation(YGate(np.pi / 2)) @ psi
        vec = np.outer(start, start.conj()).ravel(order='F')  # column stacking, as qutip
        p1 = []
        for _ in t:
            p1.append(np.real(readout @ vec))
            vec = step @ vec
        return t, np.array(p1)

    def spin_lock_t1rho(self, omega, spectator=0, **kwargs):
        """
        Fit P1 = b + a exp(-t/T1rho) cos(2 pi f t + phi) to spin_lock (the cosine
        is the tilt of the lock axis when the drive is detuned, f = 0 if resonant).
        Returns (T1rho [ns], t, P1, fit curve on t).
        """
        t, p1 = self.spin_lock(omega, spectator, **kwargs)
        t_max = t[-1]
        model = lambda x, tau, a, b, phi, f: b + a * np.exp(-x / tau) * np.cos(TWO_PI * f * x + phi)

        # plain exponential first: the decay of a lock axis that is not tilted
        popt, _ = curve_fit(lambda x, tau, a, b: b + a * np.exp(-x / tau), t, p1,
                            p0=[t_max / 3, p1[0] - p1[-1], p1[-1]])
        best = np.array([popt[0], popt[1], popt[2], 0.0, 0.0])
        rms = np.sqrt(np.mean((model(t, *best) - p1) ** 2))

        # a tilted axis (detuned drive) adds an oscillation: try it, keep it only if it fits clearly better
        if rms > 1e-3:
            residual = p1 - model(t, *best)
            spec = np.abs(np.fft.rfft(residual, n=8 * len(t)))
            f0 = np.fft.rfftfreq(8 * len(t), t[1] - t[0])[np.argmax(spec)]
            try:
                full, _ = curve_fit(model, t, p1, p0=[best[0], best[1], best[2], 0.0, f0])
                if np.sqrt(np.mean((model(t, *full) - p1) ** 2)) < rms / 2:
                    best = full
            except RuntimeError:
                pass
        return abs(best[0]), t, p1, model(t, *best)

    def spin_lock_sweep(self, omegas, spectator=0, **kwargs):
        """T1rho (ns) for each lock Rabi frequency in `omegas` (GHz)."""
        return np.array([self.spin_lock_t1rho(omega, spectator, **kwargs)[0] for omega in omegas])

    # ------------------------------------------------------------------ plots
    # each one saves a .png to the run folder (see save_output)

    def plot_spectrum(self):
        """Transition frequencies vs flux, and the |11>-|20> avoided crossing. Returns the path."""
        fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))

        fluxes = np.linspace(0, 0.26, 150)
        levels = np.array([self.control_levels(f) for f in fluxes])
        left.plot(fluxes, levels[:, 1], 'C0', label='control 0-1')
        left.plot(fluxes, levels[:, 2] - levels[:, 1], 'C0--', label='control 1-2')
        left.axhline(self.f_target, color='C3', label='target 0-1')
        left.axhline(self.e_target[2] - self.e_target[1], color='C3', ls='--', label='target 1-2')
        left.plot(self.cz_flux, self.f_target, '*', color='C1', ms=14, label='CZ point |11>-|20>')
        left.set(xlabel='flux on control (flux quanta)', ylabel='transition frequency (GHz)')
        left.legend(fontsize=8)

        detunings, pairs = [], []
        for flux in np.linspace(self.cz_flux - 0.015, self.cz_flux + 0.015, 150):
            evals, evecs = np.linalg.eigh(self.hamiltonian(flux))
            weight = sum(np.abs(evecs[self._index(*s)]) ** 2 for s in [(1, 1), (2, 0)])
            e11_bare = self.control_levels(flux)[1] + self.f_target
            detunings.append(self.cz_detuning(flux) * 1e3)
            pairs.append((np.sort(evals[np.argsort(weight)[-2:]]) - e11_bare) * 1e3)
        right.plot(detunings, pairs, 'C4')
        right.set(xlabel='detuning of |20> from |11> (MHz)', ylabel='E - E11 bare (MHz)',
                  title=f'avoided crossing, gap 2J = {2e3 * self.j:.1f} MHz')
        fig.tight_layout()
        return save_output('spectrum')

    def plot_cz_evolution(self, flux, t, initial=(1, 1)):
        """Populations over time during the CZ pulse, starting in |n_c n_t> = `initial`. Returns the path."""
        times = np.linspace(0, t, 201)
        p = self.populations(self.cz_evolution(flux, times, initial))
        shown = dict.fromkeys([initial, (1, 1), (2, 0)])  # without repeats
        plt.figure(figsize=(8, 4.5))
        for n_c, n_t in shown:
            plt.plot(times, p[:, self._index(n_c, n_t)], label=f'|{n_c}{n_t}>')
        others = p.sum(axis=1) - sum(p[:, self._index(*s)] for s in shown)
        plt.plot(times, others, 'k--', label='all other states')
        plt.xlabel('time during the flux pulse (ns)')
        plt.ylabel('population')
        plt.title(f'state evolution during the CZ, starting in |{initial[0]}{initial[1]}>')
        plt.legend()
        plt.grid()
        return save_output('cz_evolution')

    def plot_chevron(self, flux_cz, t_cz):
        """Chevron around the CZ point, with (flux_cz, t_cz) marked. Returns the path."""
        fluxes = np.linspace(self.cz_flux - 0.012, self.cz_flux + 0.012, 101)
        times = np.linspace(0, 110, 221)
        plt.figure(figsize=(8, 5))
        plt.pcolormesh(times, fluxes, self.chevron(fluxes, times), shading='auto')
        plt.colorbar(label='P(target = 1)')
        plt.plot(t_cz, flux_cz, 'r*', ms=14, label=f'CZ: flux {flux_cz:.4f}, {t_cz:.1f} ns')
        plt.xlabel('flux pulse duration (ns)')
        plt.ylabel('flux on control (flux quanta)')
        plt.title('chevron: |11> <-> |20>')
        plt.legend()
        return save_output('chevron')

    def plot_phase_compensation(self, flux, t):
        """Run both Ramsey sweeps, fit and plot them. Returns (phi_control, phi_target) in turns."""
        phis = np.linspace(0, 1, 61)
        phases = []
        plt.figure(figsize=(8, 4.5))
        for qubit, color in [('control', 'C0'), ('target', 'C3')]:
            p = self.phase_compensation(flux, t, qubit, phis)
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

    def plot_spin_lock(self, omega):
        """Spin-lock decay of the target with the control in |0> and in |1>, with fits. Returns (T1rho_0, T1rho_1) in ns."""
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        times = []
        for ax, spectator in zip(axes, (0, 1)):
            tau, t, p1, fit = self.spin_lock_t1rho(omega, spectator)
            times.append(tau)
            ax.plot(t / 1e3, p1, label='simulation')
            ax.plot(t / 1e3, fit, 'k--', lw=0.8, label=f'fit: T1rho = {tau / 1e3:.2f} us')
            ax.set(xlabel='lock time (us)', title=f'control in |{spectator}>, lock detuned by '
                   f'{(self.target_frequency(spectator) - self.target_frequency(0)) * 1e3:.3f} MHz')
            ax.legend()
        axes[0].set_ylabel('P(target = 1) after the closing pulse')
        fig.suptitle(f'spin locking of the target, Omega/2pi = {omega * 1e3:.2f} MHz')
        fig.tight_layout()
        save_output('spin_lock')
        return tuple(times)

    def plot_spin_lock_vs_amplitude(self, omegas):
        """T1rho of the target against the lock Rabi frequency, control in |0> and |1>. Returns the two arrays (ns)."""
        t1rho = [self.spin_lock_sweep(omegas, spectator) for spectator in (0, 1)]
        noise = self.qubit_noise('target')
        plt.figure(figsize=(8, 4.5))
        for spectator, tau in zip((0, 1), t1rho):
            plt.plot(np.asarray(omegas) * 1e3, tau / 1e3, 'o-', label=f'control in |{spectator}>')
        plt.axhline(noise.t2_expected / 1e3, color='k', ls='--', label='T2 of the target (noise models)')
        plt.xscale('log')
        plt.xlabel('lock Rabi frequency Omega/2pi (MHz)')
        plt.ylabel('T1rho (us)')
        plt.title('spin locking of the target')
        plt.legend()
        plt.grid()
        save_output('spin_lock_vs_amplitude')
        return tuple(t1rho)

    def plot_bell(self, flux, t, phases):
        """Bell-state populations without and with the virtual Z corrections. Returns the path."""
        x = np.arange(len(self.COMPUTATIONAL))
        plt.figure(figsize=(7, 4.5))
        for offset, ph, label in [(-0.2, (0, 0), 'no phase correction'), (0.2, phases, 'with virtual Z')]:
            plt.bar(x + offset, np.real(np.diag(self.bell_state(flux, t, ph))), width=0.4, label=label)
        plt.xticks(x, [f'{n_c}{n_t}' for n_c, n_t in self.COMPUTATIONAL])
        plt.xlabel('|control target>')
        plt.ylabel('population')
        plt.title('Bell state')
        plt.legend()
        return save_output('bell_state')


def save_output(name, text=None, dpi=150):
    """
    Save to the timestamped run folder: `text` as .txt if given, otherwise the
    current matplotlib figure as .png (then closed). Returns the path.
    """
    path = os.path.join(get_output_dir(), name if '.' in name else name + ('.txt' if text is not None else '.png'))
    if text is None:
        plt.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close()
    else:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
    return path
