import copy
import os

import numpy as np
import qutip as qt
import scqubits as scq
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.optimize import brentq, curve_fit, fsolve, minimize

from simulation_tools import (TWO_PI, RabiDrive, TransmonQubit, XGate, YGate, ZGate, fft_peak,
                              get_output_dir, sinusoid_amp_phase, t2_theory, transmon_collapse_ops)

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
        # self._drive_op = qt.tensor(qt.Qobj(self.tmon_n_mat), id_r)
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
        # return self.g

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
    # guess = [f01 - g01 ** 2 / delta, f_res + np.copysign(chi, shift), g01]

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
        _, self.b_control = self._ladder(self.ej_control, self.ec_control)
        self.g = j_coupling / self.b_control[1, 2]

        self.f_target = self.e_target[1]
        self.f_control = self.control_levels(0.0)[1]

        # each transmon on its own (idle bias, no coupling) as a simulation_tools
        # qubit, for single-qubit pulses: self.target.apply_gate(pulse)
        self.control = self._single_qubit('control', self.control_levels(0.0))
        self.target = self._single_qubit('target', self.e_target)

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
        # real 0-1 frequencies of the coupled qubits, each with the other in |0>
        e = self.idle_energies
        self.f_control_idle = e[1, 0] - e[0, 0]
        self.f_target_idle = e[0, 1] - e[0, 0]

    def _ladder(self, ej, ec, flux=0.0):
        """(level energies above the ground state, lowering operator b) of one transmon."""
        tmon = make_transmon(ej=ej, ec=ec, flux=flux, n_levels=self.n_levels)
        e = tmon.eigenvals(self.n_levels)
        n_mat = np.abs(tmon.matrixelement_table('n_operator', evals_count=self.n_levels))
        return e - e[0], np.diag(np.diagonal(n_mat, 1) / n_mat[0, 1], 1)
        # return e - e[0], np.diag(np.diagonal(n_mat, 1), 1)

    def _single_qubit(self, qubit, levels):
        """TransmonQubit (rad/ns) with the f01, anharmonicity, T1 and T_phi of 'control' or 'target'."""
        c_ops = []
        if self.decoherence:
            noise = self.qubit_noise(qubit)
            c_ops = transmon_collapse_ops(self.n_levels, noise.t1_expected, noise.t_phi)
        return TransmonQubit(omega_q=TWO_PI * levels[1], alpha=TWO_PI * (levels[2] - 2 * levels[1]),
                             n_levels=self.n_levels, c_ops=c_ops)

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

    def _rotating_hamiltonian(self, flux, omega_target=0.0):
        """
        H in rad/ns in the frame rotating at the target frequency,
        H - f_target * (total excitation number). The coupling conserves that
        number, so the frame is exact, and mesolve no longer has to follow the
        ~5 GHz oscillations. omega_target adds a drive along x on the target
        (Omega/2pi in GHz, at f_target, RWA), which is constant in this frame.
        """
        levels = np.arange(self.n_levels)
        n_total = np.diag(np.add.outer(levels, levels).ravel())
        drive = 0.5 * omega_target * np.kron(np.eye(self.n_levels), self.b_target + self.b_target.T)
        return self._qobj(TWO_PI * (self.hamiltonian(flux) - self.f_target * n_total + drive))

    def evolve(self, rho0, flux, times, omega_target=0.0):
        """
        Master-equation evolution during a flux pulse to `flux`: density matrices
        at `times` (rho0 is the state at times[0]), one per time, in the rotating
        frame of _rotating_hamiltonian.
        """
        result = qt.mesolve(self._rotating_hamiltonian(flux, omega_target), self._qobj(rho0), times,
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
        f_c, f_t = self.f_control_idle, self.f_target_idle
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

    def spin_locking(self, omega=0.005, t_max=None, n_points=101, sigma=10.0):
        """
        Spin locking of the target: Y_pi/2 - drive along x for a time t - Y_pi/2.
        The first pulse puts the Bloch vector on +x, parallel to the axis of the
        locking drive, so the drive does not rotate it but holds it there. The
        last pulse maps +x to |1>, so P1 starts near 1 and relaxes to 1/2:
            P1(t) = b + a exp(-t/T1rho).

        omega : Rabi frequency of the locking drive (Omega/2pi, GHz).
        t_max : longest locking time in ns (default 3 T2).
        n_points : number of locking times between 0 and t_max.
        sigma : width of the two Gaussian pi/2 pulses in ns.

        Everything is in the frame rotating at the qubit frequency (RWA), where
        the resonant drive is constant; following the ~5 GHz carrier for ~100 us
        would be very slow. The target is alone here: no coupling to the control,
        so no ZZ shift. The noise is white, so 1/T1rho = 1/(2 T1) + 1/T_phi = 1/T2
        for any omega well above 1/T2 and well below the anharmonicity.
        Returns (T1rho [ns], t [ns], p1, fit curve on t).
        """
        if not self.decoherence:
            raise ValueError('spin_locking fits a decay: it needs decoherence=True')
        t_max = t_max or 3 * self.qubit_noise('target').t2_expected
        t, p1 = self.locking_curve(omega, t_max, n_points, sigma)
        model = lambda x, tau, a, b: b + a * np.exp(-x / tau)
        popt, _ = curve_fit(model, t, p1, p0=[t_max / 3, 0.5, 0.5])
        return popt[0], t, p1, model(t, *popt)

    def locking_curve(self, omega, t_max, n_points=101, sigma=10.0, control_state=0,
                      drive_detuning=0.0):
        """
        The sequence of spin_locking without the fit: returns (t [ns], p1).

        omega : as in spin_locking. omega = 0 switches the locking drive off,
            which leaves Y_pi/2 - wait - Y_pi/2: a Ramsey experiment.
        control_state : 0 or 1, the state the control is held in. The pulses are
            calibrated with the control in |0>; with the control in |1> the
            always-on coupling shifts the target by static_zz, so the pulses are
            off resonance by that much. (The control is not simulated: it does
            not decay during the sequence.)
        drive_detuning : drive frequency minus the target frequency (control in
            |0>), in GHz. Applies to both pulses and to the locking drive.
        """
        qubit = self.target
        # The drive frequency is set here: we work in the frame rotating at
        # omega_drive, so H0 keeps only (qubit frequency - drive frequency)
        omega_drive = qubit.omega_q + TWO_PI * drive_detuning
        shift = TWO_PI * self.static_zz * control_state
        H0 = qubit.H0 + (shift - omega_drive) * qt.num(qubit.n_levels)

        def apply(pulse, rho, t0=0.0):
            """apply_gate in the rotating frame, where the carrier frequency is 0."""
            pulse.drive_frequency = 0.0
            return qubit.apply_gate(pulse, psi0=rho, t0=t0, rwa=True, H0=H0)

        # 1. |0> -> |+>
        y90 = YGate(np.pi / 2, sigma=sigma, sample_rate=1.0)
        _, traj = apply(y90, qt.ket2dm(qubit.ground_state))

        # 2. lock along x (phase 0). One long drive gives the state at every locking
        #    time; it lasts a few samples more than t_max so that its switch-off
        #    stays outside the times we keep
        step = t_max / (n_points - 1)
        duration = t_max + 10 * step
        lock = RabiDrive(TWO_PI * omega, duration=duration, phase=0.0, sample_rate=1.0 / step)
        t, locked = apply(lock, qt.Qobj(traj[-1]), t0=duration / 2)  # starts at t = 0
        t, locked = t[:n_points], locked[:n_points]

        # 3. |+> -> |1> after each locking time (the same pulse again), and read P1
        p1 = []
        for rho in locked:
            _, traj = apply(y90, qt.Qobj(rho))
            p1.append(qubit.populations(traj)[-1, 1])
        return t, np.array(p1)

    def _pair_hamiltonian(self):
        """
        (H0, drive_control, drive_target) of the pair at idle, each qubit in the
        frame of its own resonant drive: H / h = H0 + omega_c / 2 drive_control +
        omega_t / 2 drive_target for drives along x (GHz, numpy arrays).
        """
        n = self.n_levels
        # the energy of each state, minus what the two drive frames remove
        levels = np.arange(n)
        frame = np.add.outer(levels * self.f_control_idle, levels * self.f_target_idle).ravel()
        H0 = np.diag(np.array(list(self.idle_energies.values())) - self.idle_energies[0, 0] - frame)
        return (H0, np.kron(self.b_control + self.b_control.T, np.eye(n)),
                np.kron(np.eye(n), self.b_target + self.b_target.T))

    def _pair_pulse(self, axis, angle, qubits, omega_target=0.0, sigma=10.0):
        """
        Evolution operator of the pair during a Gaussian drive pulse: `angle` about
        axis 'X' or 'Y' on 'control', 'target' or 'both', with the coupling on (and
        the target's locking drive, if omega_target > 0) but without decoherence.
        """
        H0, drive_control, drive_target = self._pair_hamiltonian()
        drive_op = {'control': drive_control, 'target': drive_target,
                    'both': drive_control + drive_target}[qubits]
        gate = {'X': XGate, 'Y': YGate}[axis](angle, sigma=sigma, sample_rate=1.0, drive_frequency=0.0)
        H, times = self.target.driven_hamiltonian(
            gate, t0=gate.envelope_duration / 2, rwa=True,
            H0=self._qobj(TWO_PI * (H0 + 0.5 * omega_target * drive_target)), drive_op=self._qobj(drive_op))
        return qt.propagator(qt.QobjEvo(H, tlist=times), times[-1], options={'nsteps': 100000}).full()

    def _pair_wait(self, t, omega_control=0.0, omega_target=0.0):
        """
        exp(L t): a wait of t ns with constant locking drives and decoherence, as a
        matrix acting on the column-stacked density matrix (see _apply_wait).
        """
        H0, drive_control, drive_target = self._pair_hamiltonian()
        H = H0 + 0.5 * omega_control * drive_control + 0.5 * omega_target * drive_target
        return expm(qt.liouvillian(self._qobj(TWO_PI * H), self.collapse_ops()).full() * t)

    @staticmethod
    def _apply_wait(wait, rho):
        """The density matrix rho after a wait from _pair_wait."""
        return (wait @ rho.ravel(order='F')).reshape(rho.shape, order='F')

    def pair_locking_curve(self, omega_control, omega_target, t_max, n_points=101, sigma=10.0):
        """
        The sequence of locking_curve on both qubits at once, with the coupling:
        Y_pi/2 on both - wait t - Y_pi/2 on both. Returns (t [ns], P1 of the
        control, P1 of the target).

        omega_control, omega_target : locking drive of each qubit during the wait
            (Omega/2pi, GHz); 0 leaves that qubit undriven (Ramsey).

        Each qubit is in the frame of its own drive, resonant with it when the
        other qubit is in |0>. The coupling enters through idle_energies, which
        contain the ZZ shift. The drives and the decoherence act as if the idle
        states were the bare ones. The pi/2 pulses are Gaussian drives of width
        sigma (ns), simulated with the coupling and the decoherence on.
        """
        n = self.n_levels
        c_ops = self.collapse_ops()
        # 1. the undriven pair, and what a drive on each qubit acts on
        H0, drive_control, drive_target = self._pair_hamiltonian()

        # 2. the Y_pi/2 pulse, played on both qubits at once. As in locking_curve the
        #    carrier frequency is 0 in the drive frame; apply_gate gets the H0,
        #    drive and decoherence of the pair instead of those of one qubit
        y90 = YGate(np.pi / 2, sigma=sigma, sample_rate=1.0, drive_frequency=0.0)

        def apply_y90(rho):
            _, traj = self.target.apply_gate(y90, psi0=self._qobj(rho), rwa=True,
                                             H0=self._qobj(TWO_PI * H0),
                                             drive_op=self._qobj(drive_control + drive_target),
                                             c_ops=c_ops)
            return traj[-1]

        # 3. the wait, with the constant locking drives along x. H is constant, so
        #    one propagator exp(L dt) takes the state from each time to the next
        #    (as in Transmon_Resonator_Dynamics.free_evolution)
        H_lock = H0 + 0.5 * omega_control * drive_control + 0.5 * omega_target * drive_target
        t = np.linspace(0, t_max, n_points)
        step = expm(qt.liouvillian(self._qobj(TWO_PI * H_lock), c_ops).full() * t[1])

        # 4. the sequence: pulse - wait t - pulse - readout
        ground = np.zeros((n * n, n * n), dtype=complex)
        ground[0, 0] = 1.0
        rho = apply_y90(ground)
        final = []
        for _ in t:
            final.append(apply_y90(rho))
            rho = (step @ rho.ravel(order='F')).reshape(rho.shape, order='F')  # wait dt more
        p = self.populations(np.array(final)).reshape(-1, n, n)  # p[time, n_c, n_t]
        return t, p[:, 1, :].sum(axis=1), p[:, :, 1].sum(axis=1)

    def decoupling_curve(self, pulses=(), omega_control=0.0, omega_target=0.0, t_max=40e3,
                         n_points=81, sigma=10.0):
        """
        As pair_locking_curve, with pi pulses during the wait:
        Y_pi/2 on both - [wait t, with the pulses inside] - Y_pi/2 on both.
        Returns (t [ns], P1 of the control, P1 of the target).

        pulses : list of (eighth, axis, qubits) in time order: a pi pulse about
            axis 'X' or 'Y' on 'control', 'target' or 'both', after eighth/8 of the
            waiting time. [(4, 'X', 'target')] is an echo on the target.
        omega_control, omega_target : locking drives, as in pair_locking_curve.

        Each kind of pulse is a Gaussian drive, simulated once with the coupling on
        and then reused (as in measure_t2); decoherence during the pulses (80 ns
        each for sigma = 10) is neglected, and t does not include their length.
        """
        n = self.n_levels
        y90 = self._pair_pulse('Y', np.pi / 2, 'both', sigma=sigma)
        pi_pulses = {(axis, qubits): self._pair_pulse(axis, np.pi, qubits, sigma=sigma)
                     for axis, qubits in {(axis, qubits) for _, axis, qubits in pulses}}

        # wait for 1/8 of the first time step; its k-th power is 1/8 of the k-th waiting time
        t = np.linspace(0, t_max, n_points)
        first = self._pair_wait(t[1] / 8, omega_control, omega_target)
        eighth_of_t = np.eye(n ** 4, dtype=complex)

        final = []
        for _ in t:
            rho = np.outer(y90[:, 0], y90[:, 0].conj())  # |00> after the first pulse
            for k in range(9):  # k eighths of the waiting time have passed
                for k_pulse, axis, qubits in pulses:
                    if k_pulse == k:
                        U = pi_pulses[axis, qubits]
                        rho = U @ rho @ U.conj().T
                if k < 8:
                    rho = self._apply_wait(eighth_of_t, rho)
            final.append(y90 @ rho @ y90.conj().T)
            eighth_of_t = first @ eighth_of_t
        p = self.populations(np.array(final)).reshape(-1, n, n)  # p[time, n_c, n_t]
        return t, p[:, 1, :].sum(axis=1), p[:, :, 1].sum(axis=1)

    def busy_neighbour_curves(self, omega, t_max=40e3, gate_period=500.0, n_sequences=20,
                              sigma=10.0, seed=1):
        """
        Y_pi/2 - wait t - Y_pi/2 on the target (locked with `omega` during the wait,
        0 = Ramsey) while the control runs random gates: every gate_period ns, one
        of X or Y by +-pi/2 or pi. Returns (t [ns], P1 of the target with the
        control idle in |0>, P1 for each random sequence (n_sequences, n_times)).

        The gates are driven pulses (_pair_pulse), with the target's lock on. Half
        of the decoherence during a gate is applied before it and half after. t is
        a multiple of gate_period and includes the gates.
        """
        n = self.n_levels
        rng = np.random.default_rng(seed)
        y90 = self._pair_pulse('Y', np.pi / 2, 'target', sigma=sigma)
        gates = [self._pair_pulse(axis, angle, 'control', omega, sigma) for axis, angle in
                 [('X', np.pi / 2), ('X', -np.pi / 2), ('Y', np.pi / 2), ('Y', -np.pi / 2),
                  ('X', np.pi), ('Y', np.pi)]]
        t = np.arange(0.0, t_max + gate_period / 2, gate_period)
        t_gate = XGate(sigma=sigma).envelope_duration
        wait_idle = self._pair_wait(gate_period, omega_target=omega)
        wait_busy = self._pair_wait(gate_period - t_gate, omega_target=omega)
        half_decay = expm(qt.liouvillian(self._qobj(np.zeros((n * n, n * n))),
                                         self.collapse_ops()).full() * t_gate / 2)

        def run(sequence):
            """P1 of the target at every t; sequence = one gate per period, None = idle control."""
            rho = np.outer(y90[:, 0], y90[:, 0].conj())
            final = [y90 @ rho @ y90.conj().T]
            for k in range(len(t) - 1):
                if sequence is None:
                    rho = self._apply_wait(wait_idle, rho)
                else:
                    U = gates[sequence[k]]
                    rho = self._apply_wait(half_decay, self._apply_wait(wait_busy, rho))
                    rho = self._apply_wait(half_decay, U @ rho @ U.conj().T)
                final.append(y90 @ rho @ y90.conj().T)
            return self.populations(np.array(final)).reshape(-1, n, n)[:, :, 1].sum(axis=1)

        sequences = rng.integers(len(gates), size=(n_sequences, len(t) - 1))
        return t, run(None), np.array([run(sequence) for sequence in sequences])

    def conditional_phase_curve(self, t_max, flux=None, t_cz=None, omega=0.0, omega_cz=0.0,
                                n_points=101, sigma=10.0):
        """
        How much the control's state changes the phase of the target: control in
        |0> or |1>, Y_pi/2 on the target, optionally a CZ, then wait t. The
        conditional phase is phi(control in |1>) - phi(control in |0>), with phi
        the angle of the target's Bloch vector in the xy plane. Ideally it is 180
        degrees after a CZ, 0 without one, and stays there.

        flux, t_cz : the CZ flux pulse (see calibrate_cz); None = no CZ.
        omega : locking drive on the target during the wait (Omega/2pi, GHz).
        omega_cz : locking drive on the target during the flux pulse (0 = paused).
        Returns (t [ns], conditional phase [degrees], population of the control
        above |1> at the start of the wait for the control prepared in |1>).
        """
        n = self.n_levels
        y90 = self._pair_pulse('Y', np.pi / 2, 'target', sigma=sigma)
        x180 = self._pair_pulse('X', np.pi, 'control', sigma=sigma)
        t = np.linspace(0, t_max, n_points)
        step = self._pair_wait(t[1], omega_target=omega)
        if flux is not None:
            _, phi_t = self.local_phases(self.flux_pulse_channel(flux, t_cz))

        phases = []
        for prepare in (np.eye(n * n), x180):
            psi = (y90 @ prepare)[:, 0]
            rho = np.outer(psi, psi.conj())
            if flux is not None:
                rho = self._pair_cz(rho, flux, t_cz, phi_t, omega_cz)
            leakage = self.populations(rho[None]).reshape(n, n)[2:].sum()
            phase = []
            for _ in t:
                # density matrix of the target alone; its 1-0 element has the phase
                rho_target = np.einsum('iaib->ab', rho.reshape(n, n, n, n))
                phase.append(np.angle(rho_target[1, 0]))
                rho = self._apply_wait(step, rho)
            phases.append(np.array(phase))
        ideal = 0.0 if flux is None else np.pi
        # the difference is only known up to full turns: take the one closest to ideal
        difference = ideal + np.angle(np.exp(1j * (phases[1] - phases[0] - ideal)))
        return t, np.degrees(difference), leakage

    def _pair_cz(self, rho, flux, t, phi_t, omega_target=0.0):
        """
        rho (idle states, frame of the drives) after a CZ flux pulse, with the
        target driven during it if omega_target > 0, and the virtual Z phi_t
        (turns) on the target. The control's virtual Z is left out: it does
        nothing to a control in |0> or |1>, the only states used here.
        """
        n_c, n_t = np.divmod(np.arange(self.n_levels ** 2), self.n_levels)
        # idle states <-> bare states, as in cz_evolution
        basis = np.column_stack(list(self.idle_states.values()))
        rho = self.evolve(basis @ rho @ basis.conj().T, flux, [0, t], omega_target)[-1]
        rho = basis.conj().T @ rho @ basis
        # from the solver's frame to the frame of the drives (as in flux_pulse_channel)
        turns = t * (n_c * self.f_control_idle + n_t * self.f_target_idle - (n_c + n_t) * self.f_target)
        phase = np.exp(1j * TWO_PI * (turns + phi_t * n_t))
        return np.outer(phase, phase.conj()) * rho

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

    def plot_locking_vs_ramsey(self, omega=0.005, t_max=40e3, n_points=201, drive_detuning=0.0002):
        """
        Spin-locking test 1: does the locking drive protect the target from the ZZ
        shift? P1 of the target with the drive off (Ramsey) and on (locked), with
        the control in |0> (left) and in |1> (right). Returns the path.

        drive_detuning : drive minus target frequency (GHz), to get Ramsey fringes
            also with the control in |0>. The fringe frequency is |drive_detuning -
            static_zz * control_state|, so the two panels differ by the ZZ shift.
            Keep it well below omega (or the lock fails) and below half the
            sampling rate, (n_points - 1) / (2 t_max) (or the fringes are aliased).
        """
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for control_state, ax in enumerate(axes):
            for drive, color, label in [(0.0, '#257de0', 'drive off (Ramsey)'),
                                        (omega, '#f47230', f'drive on ({omega * 1e3:g} MHz)')]:
                t, p1 = self.locking_curve(drive, t_max, n_points, control_state=control_state,
                                           drive_detuning=drive_detuning)
                # dashed, so that the curves can be told apart where they overlap
                ax.plot(t / 1e3, p1, color=color, lw=2, ls='--' if drive else '-', label=label)
            offset = (drive_detuning - self.static_zz * control_state) * 1e6
            ax.set(xlabel='time between the two pulses (us)', ylim=(0, 1),
                   title=f'control in |{control_state}>: drive - target = {offset:.0f} kHz')
            ax.grid(color='#e7e7e7')
            ax.legend()
        axes[0].set_ylabel('P(target = 1)')
        fig.tight_layout()
        return save_output('locking_vs_ramsey')

    def plot_drive_strength(self, ratios=(0.25, 0.5, 1, 2, 5), t_max=20e3, n_points=101):
        """
        Spin-locking test 2: how strong must the locking drive be? The target is
        locked with the control in |1>, i.e. with the drive off resonance by the
        ZZ shift, for omega = ratio * |static_zz|. Returns the path.

        The state rotates about the axis (omega, 0, ZZ), which is tilted away from
        x when the drive is weak. For a two-level qubit without decoherence
            P1 = 1 - D/2 (1 - cos(2 pi f t)),
            D = ZZ^2 / (omega^2 + ZZ^2),   f = sqrt(omega^2 + ZZ^2).
        Left: P1(t). Right: the swing D of the oscillation, fitted and from the
        formula. f must stay well below (n_points - 1) / (2 t_max).
        """
        zz = abs(self.static_zz)
        t2 = self.qubit_noise('target').t2_expected
        swing = lambda omega: zz ** 2 / (omega ** 2 + zz ** 2)
        # slow decay of the locked part + decaying oscillation of the rest
        model = lambda x, b, a, tau, c, tau_osc, f: (
            b + a * np.exp(-x / tau) + c * np.exp(-x / tau_osc) * np.cos(TWO_PI * f * x))

        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
        shades = plt.get_cmap('Blues')(np.linspace(0.4, 1.0, len(ratios)))
        fitted = []
        for ratio, color in zip(ratios, shades):
            omega = ratio * zz
            t, p1 = self.locking_curve(omega, t_max, n_points, control_state=1)
            left.plot(t / 1e3, p1, color=color, lw=2, label=f'{ratio:g} x ZZ = {omega * 1e6:.0f} kHz')
            d = swing(omega)
            popt, _ = curve_fit(model, t, p1, maxfev=20000,
                                p0=[0.5, 0.5 * (1 - d), t2, 0.5 * d, t2, np.hypot(omega, zz)])
            fitted.append(2 * popt[3])
        left.set(xlabel='locking time (us)', ylabel='P(target = 1)', ylim=(0, 1),
                 title=f'control in |1>: target shifted by {self.static_zz * 1e6:.0f} kHz')
        left.legend(title='locking drive', loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)

        x = np.geomspace(min(ratios) / 2, max(ratios) * 2, 200)
        right.plot(x, swing(x * zz), color='#666666', lw=2, label='ZZ$^2$ / (omega$^2$ + ZZ$^2$)')
        right.plot(ratios, fitted, 'o', color='#257de0', ms=8, label='simulation (fit)')
        right.set(xscale='log', xlabel='drive strength omega / |ZZ|', ylabel='swing of the oscillation in P1',
                  ylim=(0, 1), title='how much of the ZZ oscillation is left')
        right.set_xticks(ratios, [f'{r:g}' for r in ratios])
        right.minorticks_off()
        right.legend()
        for ax in (left, right):
            ax.grid(color='#e7e7e7')
        fig.tight_layout()
        return save_output('drive_strength')

    def plot_decoupling(self, omega=0.005, t_max=40e3, n_points=81):
        """
        Spin-locking test 4: pi pulses against a locking drive. Both qubits are in
        a superposition; P1 of the target is shown when only the target is
        protected (left) and when both qubits are, at the same time (right).
            echo:  one pi pulse in the middle of the wait
            XY4:   four pi pulses X-Y-X-Y, at 1/8, 3/8, 5/8, 7/8 of the wait
            staggered XY4: the same, with the control's pulses halfway between the
                target's (at 2/8, 4/8, 6/8, 8/8)
        Returns the path.
        """
        echo = lambda qubits: [(4, 'X', qubits)]
        xy4 = lambda qubits, start=1: [(start + 2 * i, axis, qubits) for i, axis in enumerate('XYXY')]
        staggered = sorted(xy4('target') + xy4('control', start=2))
        panels = [('only the target is protected', [
                       ('no protection (Ramsey)', [], 0.0, '#257de0', '-'),
                       ('echo', echo('target'), 0.0, '#f47230', '-'),
                       ('XY4', xy4('target'), 0.0, '#00b894', '--'),
                       ('locked', [], omega, '#191919', ':')]),
                  ('both qubits are protected at once', [
                       ('echo', echo('both'), 0.0, '#f47230', '-'),
                       ('XY4', xy4('both'), 0.0, '#00b894', '--'),
                       ('staggered XY4', staggered, 0.0, '#6a4ce2', '-'),
                       ('locked', [], omega, '#191919', ':')])]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for i, (ax, (title, curves)) in enumerate(zip(axes, panels)):
            for label, pulses, drive, color, style in curves:
                t, _, p1 = self.decoupling_curve(pulses, omega_control=drive if i == 1 else 0.0,
                                                 omega_target=drive, t_max=t_max, n_points=n_points)
                ax.plot(t / 1e3, p1, color=color, lw=2, ls=style, label=label)
            ax.set(xlabel='time between the two Y90 pulses (us)', ylim=(0, 1), title=title)
            ax.grid(color='#e7e7e7')
            ax.legend()
        axes[0].set_ylabel('P(target = 1)')
        fig.tight_layout()
        return save_output('decoupling')

    def plot_busy_neighbour(self, omega=0.005, **kwargs):
        """
        Spin-locking test 5: does the target survive a control that runs random
        gates? P1 of the target without (left) and with (right) the locking drive:
        each random gate sequence (thin), their average (thick), and the control
        idle in |0> (dashed). kwargs go to busy_neighbour_curves. Returns the path.
        """
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for ax, drive, color, title in [(axes[0], 0.0, '#257de0', 'target not driven (Ramsey)'),
                                        (axes[1], omega, '#f47230', f'target locked ({omega * 1e3:g} MHz)')]:
            t, idle, runs = self.busy_neighbour_curves(drive, **kwargs)
            for i, run in enumerate(runs):
                ax.plot(t / 1e3, run, color=color, lw=0.8, alpha=0.35,
                        label='control runs random gates: each run' if i == 0 else None)
            ax.plot(t / 1e3, runs.mean(axis=0), color=color, lw=2.5, label=f'average of the {len(runs)} runs')
            ax.plot(t / 1e3, idle, color='#191919', lw=1.5, ls='--', label='control idle in |0>')
            ax.set(xlabel='time between the two pulses (us)', ylim=(0, 1), title=title)
            ax.grid(color='#e7e7e7')
            ax.legend(loc='lower right', fontsize=8)
        axes[0].set_ylabel('P(target = 1)')
        fig.tight_layout()
        return save_output('busy_neighbour')

    def plot_locking_cz(self, flux, t_cz, omega=0.005, t_max=2000.0):
        """
        Spin-locking test 6: locking together with a CZ, (flux, t_cz) from
        calibrate_cz. Left: the conditional phase while the target waits, with and
        without a CZ before it; the lock is paused during the flux pulse. Right:
        what happens if it is not paused: the population the control loses to |2>
        against the drive strength during the flux pulse. Returns the path.
        """
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
        for cz, style, when in [((flux, t_cz), '-', 'after a CZ'), ((None, None), '--', 'no CZ')]:
            for drive, color, name in [(0.0, '#257de0', 'idle'), (omega, '#f47230', 'locked')]:
                t, phase, _ = self.conditional_phase_curve(t_max, *cz, omega=drive)
                left.plot(t / 1e3, phase, color=color, ls=style, lw=2, label=f'{when}, {name}')
        left.set(xlabel='waiting time (us)', ylabel='conditional phase (degrees)',
                 title='the lock keeps the conditional phase', ylim=(-20, 290), yticks=np.arange(0, 271, 45))
        left.legend(loc='center right', fontsize=8)

        drives = np.linspace(0, omega, 6)
        leakage = [self.conditional_phase_curve(1.0, flux, t_cz, omega_cz=d, n_points=2)[2] for d in drives]
        right.plot(drives * 1e3, 100 * np.array(leakage), 'o-', color='#257de0', lw=2, ms=8)
        right.set(xlabel='locking drive left on during the CZ (MHz)', ylabel='control left in |2> (%)',
                  title='but the drive must be paused during the CZ')
        right.set_ylim(bottom=0)
        for ax in (left, right):
            ax.grid(color='#e7e7e7')
        fig.tight_layout()
        return save_output('locking_cz')

    def plot_pair_locking(self, omega=0.005, t_max=40e3, n_points=101):
        """
        Spin-locking test 3: both qubits are in a superposition at the same time.
        P1 of the target (left) and of the control (right) when neither qubit,
        only the target, or both are locked. The drives are resonant (see
        pair_locking_curve), so every oscillation comes from ZZ. Returns the path.
        """
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
        for omega_c, omega_t, color, style, label in [
                (0.0, 0.0, '#257de0', '-', 'neither locked'),
                (0.0, omega, '#f47230', '-', 'only target locked'),
                (omega, omega, '#00b894', '--', 'both locked')]:
            t, p_control, p_target = self.pair_locking_curve(omega_c, omega_t, t_max, n_points)
            for ax, p1 in zip(axes, (p_target, p_control)):
                ax.plot(t / 1e3, p1, color=color, lw=2, ls=style, label=label)
        for ax, qubit in zip(axes, ('target', 'control')):
            ax.set(xlabel='time between the two pulses (us)', ylabel=f'P({qubit} = 1)', ylim=(0, 1),
                   title=qubit)
            ax.grid(color='#e7e7e7')
            ax.legend()
        fig.suptitle(f'both qubits in a superposition: ZZ = {self.static_zz * 1e6:.0f} kHz, '
                     f'locking drive = {omega * 1e3:g} MHz')
        fig.tight_layout()
        return save_output('pair_locking')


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
