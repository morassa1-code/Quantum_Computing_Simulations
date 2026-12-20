"""
Spin locking (SL) of the two coupled transmons of scqubits_tools.Coupled_Transmons,
following G. Sivan and O. Kfir, "Spin-Locking Transmon Qubits for Local Autonomy:
Suppressing ZZ Crosstalk in Simultaneous Operation".

Model (SpinLockedPair)
----------------------
Both transmons are kept whole (all n_levels of each, the fixed exchange
coupling, and the T1 / T_phi Lindblad operators of Coupled_Transmons), and each
qubit is described in the frame of its own drive: qubit q rotates at its drive
frequency f_d,q, by default its idle 0-1 frequency with the other qubit in |0>
(the drive "calibrated with the spectator in |0>", as in the paper).

Two different frame frequencies would make the bare exchange coupling time
dependent, so the frame is taken in the basis of the dressed idle states
|n_c n_t>~, in which the idle Hamiltonian is diagonal: the coupling is already
inside the energies E_nm, so the always-on ZZ shift, the dispersive shifts and
the |11>-|20> repulsion are all exact. In that frame
  * the idle Hamiltonian is diag(E_nm - n_c f_d,c - n_t f_d,t), constant;
  * a drive on qubit q (Rabi frequency Omega on its 0-1 transition, axis
    cos(phase) x + sin(phase) y) is (Omega/2)(e^{-i phase} B_q + h.c.), where B_q
    is q's lowering operator in the dressed basis, keeping only the part that
    lowers q's own label (rotating-wave approximation: the rest rotates at the
    ~0.66 GHz qubit-qubit detuning). B_q still couples |1> to |2>, so the drive
    Stark shift and leakage are included;
  * each Lindblad operator is split the same way into parts with a definite
    change of the labels (secular approximation).
Every segment with constant drives therefore has a constant Liouvillian L and
is propagated exactly by exp(L t) (Propagator). The microwave pulses are ideal
and instantaneous (the paper's are 48 ns DRAG pulses), and a virtual Z is the Z
rotation itself. The CZ flux pulse is propagated with
Coupled_Transmons.hamiltonian(flux) and converted to this frame (cz_map).

Experiments (each method returns the data; the plot_* functions draw them)
----------------------------------------------------------------------------
  idle_experiments      T1, Ramsey and Hahn echo, sequential and simultaneous (Figs. 9, 10)
  decoupling            identical and staggered XY4 on both qubits (Figs. 2, 11)
  spin_lock             SL of one or both qubits, phase-cycled (Fig. 2)
  matched_sweep         both qubits locked at the same Omega, swept (Fig. 4)
  busy_spectator        idle / echo / SL target next to a spectator running random gates (Fig. 3)
  conditional_phase     Delta phi with and without a CZ, target idle or locked (Fig. 7)
  dressed_gates         virtual pi/2 gates between whole SL periods (Fig. 6)
  t1rho_sweep           T1rho against Omega, alone and with the neighbour locked

Limitations: the noise is Markovian (white), so T1rho does not sample a noise
spectrum as in the experiment: apart from the ZZ tilt, the Stark shift and
leakage it is 1/T1rho = 1/(2 T1) + 1/T_phi for any Omega. There is no 1/f
noise and no two-level systems.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm
from scipy.optimize import curve_fit

from scqubits_tools import Coupled_Transmons, save_output
from simulation_tools import TWO_PI, rotation

QUBITS = ('control', 'target')
OTHER = {'control': 'target', 'target': 'control'}
PAPER_ZZ = 0.139e-3  # |zeta_ZZ|/2pi of the paper's pair (GHz): its drive sweeps are rescaled by |zeta| here
RANDOM_GATES = [(np.pi / 2, 0.0), (-np.pi / 2, 0.0), (np.pi / 2, np.pi / 2), (-np.pi / 2, np.pi / 2),
                (np.pi, 0.0), (np.pi, np.pi / 2)]  # {R_X,Y(+-pi/2), R_X,Y(pi)}, as in Fig. 3


# --------------------------------------------------------------------- helpers

def liouvillian(H, c_ops):
    """Lindblad generator acting on column-stacked vec(rho), for H in rad/ns and collapse operators in 1/sqrt(ns)."""
    d = H.shape[0]
    eye = np.eye(d)
    L = -1j * (np.kron(eye, H) - np.kron(H.T, eye))
    for c in c_ops:
        cdc = c.conj().T @ c
        L += np.kron(c.conj(), c) - 0.5 * (np.kron(eye, cdc) + np.kron(cdc.T, eye))
    return L


def superop(A):
    """vec(A rho A^dagger) = superop(A) vec(rho), column stacking."""
    return np.kron(A.conj(), A)


def to_vec(rho):
    """Column-stacked vectors of one density matrix (d, d) or a stack (k, d, d)."""
    return np.swapaxes(rho, -1, -2).reshape(rho.shape[:-2] + (-1,))


def to_mat(vec, d):
    """Inverse of to_vec."""
    return np.swapaxes(vec.reshape(vec.shape[:-1] + (d, d)), -1, -2)


class Propagator:
    """
    exp(L t) for any t, from an eigendecomposition of L, so that applying it to
    a state costs two matrix-vector products whatever t is. If L is too close
    to defective for that, exp(L t) is computed with expm and cached per t.
    """

    def __init__(self, L):
        self.L = L
        self._cache = {}
        self.eig = False
        w, V = np.linalg.eig(L)
        if np.linalg.cond(V) < 1e8:
            Vinv = np.linalg.inv(V)
            if np.linalg.norm((V * w) @ Vinv - L) < 1e-8 * np.linalg.norm(L):
                self.w, self.V, self.Vinv, self.eig = w, V, Vinv, True

    def _expm(self, t):
        key = round(float(t), 6)
        if key not in self._cache:
            self._cache[key] = expm(self.L * t)
        return self._cache[key]

    def apply(self, vec, t):
        """exp(L t) vec, for one vector."""
        if self.eig:
            return self.V @ (np.exp(self.w * t) * (self.Vinv @ vec))
        return self._expm(t) @ vec

    def apply_each(self, vecs, ts):
        """exp(L t_k) vecs[k] for every k (vecs: shape (k, dim))."""
        if self.eig:
            return (self.V @ (np.exp(np.outer(self.w, ts)) * (self.Vinv @ vecs.T))).T
        return np.array([self._expm(t) @ v for v, t in zip(vecs, ts)])

    def trajectory(self, vec, times):
        """exp(L t) vec for every t in times, shape (len(times), dim)."""
        if self.eig:
            return (self.V @ (np.exp(np.outer(self.w, times)) * (self.Vinv @ vec)[:, None])).T
        return np.array([self._expm(t) @ vec for t in times])


def fit_decay(t, y, model='exp', p_inf=None):
    """
    Least-squares fit of y(t) = P_inf + a g(t), as in Appendix D1 of the paper:
        'exp'         g = exp(-t/T)
        'osc'         g = exp(-t/T) [(1 - w) + w cos(2 pi f t + phi)]   (kept only if clearly better)
        'compressed'  g = exp(-(t/T)^n)
    p_inf fixes the asymptote (e.g. 0 for a coherence) instead of fitting it.
    t must be uniformly spaced for 'osc'. Returns a dict with T (the 1/e time),
    a, p_inf, f, w, n, amp = |a w| (the oscillation amplitude) and the curve.
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    a0 = y[0] - (y[-1] if p_inf is None else p_inf)
    rel = np.abs(y - (y[-1] if p_inf is None else p_inf)) / max(abs(a0), 1e-12)
    below = np.nonzero((rel < np.exp(-1)) & (t > 0))[0]
    T0 = t[below[0]] if below.size else t[-1] / 2

    if p_inf is None:
        exp_model = lambda x, p, a, T: p + a * np.exp(-x / abs(T))
        p0 = [y[-1], a0, T0]
    else:
        exp_model = lambda x, a, T: p_inf + a * np.exp(-x / abs(T))
        p0 = [a0, T0]
    try:
        popt, _ = curve_fit(exp_model, t, y, p0=p0, maxfev=20000)
    except RuntimeError:
        popt = np.array(p0)
    p_fit, a_fit, T_fit = (popt if p_inf is None else (p_inf, *popt))
    out = dict(T=abs(T_fit), p_inf=p_fit, a=a_fit, f=0.0, w=0.0, n=1.0, amp=0.0, phi=0.0,
               curve=exp_model(t, *popt))
    rms_exp = np.sqrt(np.mean((out['curve'] - y) ** 2))

    if model == 'compressed':
        m = lambda x, p, a, T, n: p + a * np.exp(-(x / abs(T)) ** n)
        try:
            q, _ = curve_fit(m, t, y, p0=[p_fit, a_fit, T_fit, 1.0], maxfev=20000)
            out.update(p_inf=q[0], a=q[1], T=abs(q[2]), n=q[3], curve=m(t, *q))
        except RuntimeError:
            pass
    elif model == 'osc' and rms_exp > 1e-4:
        dt = t[1] - t[0]
        resid = y - out['curve']
        spec = np.abs(np.fft.rfft(resid - resid.mean(), 8 * len(t)))
        freqs = np.fft.rfftfreq(8 * len(t), dt)
        f0 = freqs[1:][np.argmax(spec[1:])]
        m = lambda x, p, a, T, w, f, ph: p + a * np.exp(-x / abs(T)) * ((1 - w) + w * np.cos(TWO_PI * f * x + ph))
        best, best_rms = None, rms_exp
        for ph0 in (0.0, np.pi / 2, np.pi, -np.pi / 2):
            try:
                q, _ = curve_fit(m, t, y, p0=[p_fit, a_fit, T_fit, 0.5, f0, ph0], maxfev=40000)
            except RuntimeError:
                continue
            rms = np.sqrt(np.mean((m(t, *q) - y) ** 2))
            if rms < best_rms:
                best, best_rms = q, rms
        if best is not None and best_rms < 0.7 * rms_exp:
            out.update(p_inf=best[0], a=best[1], T=abs(best[2]), w=best[3], f=abs(best[4]),
                       phi=best[5], amp=abs(best[1] * best[3]), curve=m(t, *best))
    return out


def residual_spectrum(t, y, curve):
    """2|FFT|/N of y - curve (the oscillation left after the fitted decay), as in Fig. 4(e,f)."""
    r = y - curve
    spec = 2 * np.abs(np.fft.rfft(r - r.mean())) / len(t)
    return np.fft.rfftfreq(len(t), t[1] - t[0]), spec


# ------------------------------------------------------------------ the model

class SpinLockedPair:
    """
    The two transmons of a Coupled_Transmons in the frame of their two drives
    (see the module docstring). Density matrices are (d, d) arrays, d =
    n_levels^2, in the dressed idle basis ordered like Coupled_Transmons._index
    (index n_c * n_levels + n_t). Times in ns, frequencies and Rabi frequencies
    in GHz (Omega = Omega/2pi of the paper).

    detuning : {qubit: GHz} drive frequency minus the qubit's idle frequency
        with the other in |0>. 0 = on resonance with the spectator in |0>; see
        zero_tilt_detuning for re-centring the drive (Appendix H, step vi).
    """

    def __init__(self, system=None, detuning=None):
        self.system = system if system is not None else Coupled_Transmons()
        s = self.system
        n = self.n = s.n_levels
        self.dim = n * n
        self.labels = [(n_c, n_t) for n_c in range(n) for n_t in range(n)]
        self.U = np.column_stack([s.idle_states[label] for label in self.labels])  # dressed states (bare components)
        energies = np.array([s.idle_energies[label] for label in self.labels])
        self.number = {'control': np.array([label[0] for label in self.labels]),
                       'target': np.array([label[1] for label in self.labels])}
        e = s.idle_energies
        self.f01 = {'control': e[1, 0] - e[0, 0], 'target': e[0, 1] - e[0, 0]}
        self.alpha = {'control': e[2, 0] - 2 * e[1, 0] + e[0, 0], 'target': e[0, 2] - 2 * e[0, 1] + e[0, 0]}
        self.zz = s.static_zz
        self.detuning = {q: (detuning or {}).get(q, 0.0) for q in QUBITS}
        self.f_drive = {q: self.f01[q] + self.detuning[q] for q in QUBITS}
        self.frame = sum(self.number[q] * self.f_drive[q] for q in QUBITS)  # GHz, per dressed state
        self.h0 = np.diag(energies - self.frame).astype(complex)

        _, b_control = s._ladder(s.ej_control, s.ec_control)
        eye = np.eye(n)
        bare = {'control': np.kron(b_control, eye), 'target': np.kron(eye, s.b_target)}
        step = {'control': (-1, 0), 'target': (0, -1)}
        self.lower = {q: self._secular(self._dressed(bare[q]), *step[q]) for q in QUBITS}
        self.c_ops = []
        for c in s.collapse_ops(0.0):
            cd = self._dressed(c.full())
            self.c_ops += [self._secular(cd, *shift) for shift in self._shifts(cd)]
        self.noise = {q: s.qubit_noise(q) for q in QUBITS}
        self._propagators = {}
        self._cz_maps = {}
        self._cz_phases = {}

    # ---- basis bookkeeping

    def _dressed(self, op):
        """Bare-basis operator in the dressed idle basis."""
        return self.U.conj().T @ op @ self.U

    def _label_steps(self):
        n_c, n_t = self.number['control'], self.number['target']
        return n_c[:, None] - n_c[None, :], n_t[:, None] - n_t[None, :]

    def _secular(self, op, d_c, d_t):
        """The part of op that changes the labels by (d_c, d_t)."""
        steps_c, steps_t = self._label_steps()
        return op * ((steps_c == d_c) & (steps_t == d_t))

    def _shifts(self, op):
        steps_c, steps_t = self._label_steps()
        big = np.abs(op) > 1e-9 * np.abs(op).max()
        return sorted(set(zip(steps_c[big], steps_t[big])))

    def index(self, n_c, n_t):
        return n_c * self.n + n_t

    # ---- states, pulses and readout

    def ground(self):
        rho = np.zeros((self.dim, self.dim), dtype=complex)
        rho[0, 0] = 1.0
        return rho

    def _embed(self, qubit, u2):
        u = np.eye(self.n, dtype=complex)
        u[:2, :2] = u2
        return np.kron(u, np.eye(self.n)) if qubit == 'control' else np.kron(np.eye(self.n), u)

    def pulse(self, rho, qubit, angle, phase=0.0):
        """Ideal instantaneous rotation by `angle` about cos(phase) x + sin(phase) y (rho or a stack)."""
        u = self._embed(qubit, rotation(angle, phase))
        return u @ rho @ u.conj().T

    def virtual_z(self, rho, qubit, angle):
        """Z rotation exp(-i angle sigma_z / 2): turns the Bloch vector by +angle about z."""
        u = self._embed(qubit, np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)]))
        return u @ rho @ u.conj().T

    def p1(self, rho, qubit):
        """P(qubit read as 1): population of its levels >= 1 (a threshold readout assigns |2> to 1)."""
        diag = np.real(np.diagonal(rho, axis1=-2, axis2=-1))
        return (diag * (self.number[qubit] >= 1)).sum(-1)

    def bloch(self, rho, qubit):
        """(x, y, z) of the qubit's 0-1 block, other qubit traced out (shorter than 1 after leakage)."""
        n = self.n
        if qubit == 'target':
            i0, i1 = [self.index(k, 0) for k in range(n)], [self.index(k, 1) for k in range(n)]
        else:
            i0, i1 = [self.index(0, k) for k in range(n)], [self.index(1, k) for k in range(n)]
        r00 = np.real(rho[..., i0, i0].sum(-1))
        r11 = np.real(rho[..., i1, i1].sum(-1))
        r01 = rho[..., i0, i1].sum(-1)
        return np.stack([2 * r01.real, -2 * r01.imag, r00 - r11], axis=-1)

    # ---- evolution

    def propagator(self, drives=None):
        """
        Propagator of a segment with constant drives = {qubit: (Omega, phase)}
        (qubits left out, or with Omega = 0, are not driven).
        """
        drives = {q: v for q, v in (drives or {}).items() if v is not None and v[0] != 0}
        key = tuple(sorted((q, round(o, 12), round(p % TWO_PI, 12)) for q, (o, p) in drives.items()))
        if key not in self._propagators:
            H = self.h0.copy()
            for q, (omega, phase) in drives.items():
                B = self.lower[q]
                H = H + 0.5 * omega * (np.exp(-1j * phase) * B + np.exp(1j * phase) * B.conj().T)
            self._propagators[key] = Propagator(liouvillian(TWO_PI * H, self.c_ops))
        return self._propagators[key]

    def wait(self, rho, t, drives=None):
        """Evolve rho (or a stack, with t one value or one per state) for a time t under `drives`."""
        prop = self.propagator(drives)
        vec = to_vec(rho)
        if vec.ndim == 1:
            return to_mat(prop.apply(vec, t), self.dim)
        return to_mat(prop.apply_each(vec, np.broadcast_to(t, len(vec))), self.dim)

    def trajectory(self, rho, times, drives=None):
        """States at every t in times (from rho at t = 0), shape (len(times), d, d)."""
        return to_mat(self.propagator(drives).trajectory(to_vec(rho), np.asarray(times, float)), self.dim)

    def run_events(self, rho, events, record, drives=None):
        """
        Evolve rho from t = 0 under `drives`, applying the instantaneous pulses
        events = [(time, qubit, angle, phase), ...], and return the states at
        the sorted times in `record` (a pulse at a recorded time comes after it).
        """
        prop = self.propagator(drives)
        events = sorted(events, key=lambda e: e[0])
        vec, t, i, out = to_vec(rho), 0.0, 0, []
        for t_rec in record:
            while i < len(events) and events[i][0] < t_rec:
                t_e, q, angle, phase = events[i]
                vec = to_vec(self.pulse(to_mat(prop.apply(vec, t_e - t), self.dim), q, angle, phase))
                t, i = t_e, i + 1
            vec = prop.apply(vec, t_rec - t)
            t = t_rec
            out.append(to_mat(vec, self.dim))
        return np.array(out)

    def pulse_sequence(self, taus, schedule, rho=None):
        """
        One pulse sequence for every window length tau in `taus`, with the
        pulses at fixed fractions of tau: schedule = {qubit: [(fraction,
        angle, phase), ...]} (pulses at the same fraction are applied in the
        order given, control first). Undriven in between. Returns the final
        states, shape (len(taus), d, d).
        """
        taus = np.asarray(taus, float)
        rho = np.repeat((self.ground() if rho is None else rho)[None], len(taus), axis=0)
        fractions = sorted({f for pulses in schedule.values() for f, *_ in pulses} | {0.0, 1.0})
        done = 0.0
        for f in fractions:
            if f > done:
                rho = self.wait(rho, (f - done) * taus)
                done = f
            for q in QUBITS:
                for f_q, angle, phase in schedule.get(q, []):
                    if f_q == f:
                        rho = self.pulse(rho, q, angle, phase)
        return rho

    # ---- drive calibration

    def stark_shift(self, qubit, omega):
        """
        Drive Stark shift of the qubit (GHz): the drive couples |1> to |2>,
        detuned by the anharmonicity, and pushes |1> up by (B_12 Omega/2)^2/|alpha|
        (Omega^2 / 2|alpha| for B_12 = sqrt 2; paper Appendix A5).
        """
        lo = (lambda k: self.index(k, 0)) if qubit == 'control' else (lambda k: self.index(0, k))
        b12 = abs(self.lower[qubit][lo(1), lo(2)])
        return (b12 * omega / 2) ** 2 / abs(self.alpha[qubit])

    def zero_tilt_detuning(self, qubit, omega, neighbour='mean'):
        """
        Drive detuning that removes the tilt of the SL axis (Appendix H, step
        vi): the Stark shift, plus zeta/2 if the drive is to be centred between
        the two neighbour states (neighbour='mean': a spin-locked neighbour, or
        a static one in |0> or |1>) rather than on the neighbour in |0> ('zero').
        """
        return self.stark_shift(qubit, omega) + (0.5 * self.zz if neighbour == 'mean' else 0.0)

    def recentered(self, omegas, neighbour='mean'):
        """A copy whose drives on the qubits of omegas = {qubit: Omega} sit at their zero-tilt detuning."""
        return SpinLockedPair(self.system, {q: self.zero_tilt_detuning(q, w, neighbour) for q, w in omegas.items()})

    # ---- the CZ flux pulse

    def cz_map(self, flux, t, drive=None, t0=0.0):
        """
        Superoperator of a square flux pulse (control at `flux` for a time t,
        starting at t0), in this frame, with the target optionally driven during
        it, drive = (Omega, phase). It is propagated in the bare basis in the
        frame rotating at f_d,t for every excitation (exact: the coupling and
        the flux conserve the excitation number, and the target drive is then
        constant), then converted: lab = F(t0)^dag rho F(t0) in, F(t0+t) rho F^dag out.
        """
        key = (round(flux, 10), round(t, 6), drive, round(t0, 6))
        if key in self._cz_maps:
            return self._cz_maps[key]
        s, n = self.system, self.n
        levels = np.arange(n)
        n_total = np.add.outer(levels, levels).ravel()
        f_ref = self.f_drive['target']
        H = s.hamiltonian(flux) - f_ref * np.diag(n_total)
        if drive is not None and drive[0]:
            omega, phase = drive
            phase = phase - TWO_PI * f_ref * t0  # the carrier's phase at the start of the pulse
            b = np.kron(np.eye(n), s.b_target)
            H = H + 0.5 * omega * (np.exp(-1j * phase) * b + np.exp(1j * phase) * b.conj().T)
        S_bare = expm(liouvillian(TWO_PI * H, [c.full() for c in s.collapse_ops(flux)]) * t)
        f_in = np.exp(1j * TWO_PI * t0 * self.frame)
        f_out = np.exp(1j * TWO_PI * (t0 + t) * self.frame)
        f_old = np.exp(1j * TWO_PI * t * f_ref * n_total)
        to_bare = self.U * f_in.conj()[None, :]
        from_bare = (f_out[:, None] * self.U.conj().T) * f_old.conj()[None, :]
        self._cz_maps[key] = superop(from_bare) @ S_bare @ superop(to_bare)
        return self._cz_maps[key]

    def cz_phases(self, flux, t):
        """
        Virtual-Z angles (rad) that zero each qubit's single-qubit phase after
        the undriven flux pulse, measured with the other qubit in |0>.
        """
        key = (round(flux, 10), round(t, 6))
        if key not in self._cz_phases:
            S = self.cz_map(flux, t)
            angles = {}
            for q in QUBITS:
                rho = to_mat(S @ to_vec(self.pulse(self.ground(), q, np.pi / 2, np.pi / 2)), self.dim)
                x, y, _ = self.bloch(rho, q)
                angles[q] = -np.arctan2(y, x)  # the state started on +x
            self._cz_phases[key] = angles
        return self._cz_phases[key]

    def cz(self, rho, flux, t, drive=None, t0=0.0):
        """The CZ: the flux pulse (target driven if `drive`), then the virtual Z corrections."""
        rho = to_mat(self.cz_map(flux, t, drive, t0) @ to_vec(rho), self.dim)
        for q, angle in self.cz_phases(flux, t).items():
            rho = self.virtual_z(rho, q, angle)
        return rho

    # ================================================================ experiments

    def idle_experiments(self, times):
        """
        T1 (pi pulse, wait), Ramsey (-R_Y(pi/2), wait, -R_Y(pi/2)) and Hahn echo
        (R_X(pi/2), tau/2, R_X(pi), tau/2, R_X(-pi/2)) of each qubit, sequential
        (only that qubit pulsed, the other idle in |0>) and simultaneous (both
        play the sequence, Figs. 9 and 10). Returns {experiment: {qubit: dict(p1=, fit=)}}.
        """
        res = {k: {} for k in ('t1', 'ramsey_seq', 'ramsey_sim', 'echo_seq', 'echo_sim')}
        echo = [(0.0, np.pi / 2, 0.0), (0.5, np.pi, 0.0), (1.0, -np.pi / 2, 0.0)]
        echo_both = self.pulse_sequence(times, {q: echo for q in QUBITS})
        rho = self.ground()
        for q in QUBITS:
            rho = self.pulse(rho, q, -np.pi / 2, np.pi / 2)
        traj_both = self.trajectory(rho, times)
        for q in QUBITS:
            p = self.p1(self.trajectory(self.pulse(self.ground(), q, np.pi), times), q)
            res['t1'][q] = dict(p1=p, fit=fit_decay(times, p))

            traj = self.trajectory(self.pulse(self.ground(), q, -np.pi / 2, np.pi / 2), times)
            p = self.p1(self.pulse(traj, q, -np.pi / 2, np.pi / 2), q)
            res['ramsey_seq'][q] = dict(p1=p, fit=fit_decay(times, p))
            p = self.p1(self.pulse(traj_both, q, -np.pi / 2, np.pi / 2), q)
            res['ramsey_sim'][q] = dict(p1=p, fit=fit_decay(times, p, 'osc'))

            p = self.p1(self.pulse_sequence(times, {q: echo}), q)
            res['echo_seq'][q] = dict(p1=p, fit=fit_decay(times, p))
            p = self.p1(echo_both, q)
            res['echo_sim'][q] = dict(p1=p, fit=fit_decay(times, p, 'osc'))
        return res

    def _phase_cycled(self, rho_final, qubit):
        """1/2 (1 + P1[final R_X(pi/2)] - P1[final R_-X(pi/2)]): decays from 1 to 1/2 (Appendix D1)."""
        plus = self.p1(self.pulse(rho_final, qubit, np.pi / 2, 0.0), qubit)
        minus = self.p1(self.pulse(rho_final, qubit, -np.pi / 2, 0.0), qubit)
        return 0.5 * (1 + plus - minus)

    def decoupling(self, times):
        """
        XY4 on both qubits at the same instants (identical), and staggered XY4
        (XY4 on the target, two XY4 cycles on the control, whose pi pulses fall
        between the target's, so int s1 s2 dt = 0), Figs. 2 and 11(f).
        Phase-cycled. Returns {'xy4' / 'staggered': {qubit: dict(p1=, fit=)}}.
        """
        x, y = 0.0, np.pi / 2
        xy4 = [(0.0, np.pi / 2, x)] + [((2 * k + 1) / 8, np.pi, ax) for k, ax in enumerate((x, y, x, y))]
        xy4x2 = [(0.0, np.pi / 2, x)] + [((2 * k + 1) / 16, np.pi, (x, y)[k % 2]) for k in range(8)]
        res = {}
        for name, schedule, model in [('xy4', {'control': xy4, 'target': xy4}, 'osc'),
                                      ('staggered', {'control': xy4x2, 'target': xy4}, 'compressed')]:
            final = self.pulse_sequence(times, schedule)
            res[name] = {}
            for q in QUBITS:
                p = self._phase_cycled(final, q)
                res[name][q] = dict(p1=p, fit=fit_decay(times, p, model))
        return res

    def spin_lock(self, times, omegas, spectator_state=0, phases=None):
        """
        Spin locking of the qubits in omegas = {qubit: Omega (GHz)} at once
        (Fig. 2(b)): +-R_Y(pi/2) puts each along -+x, a drive along +x of Rabi
        frequency Omega holds it for the time t, and -R_Y(pi/2) maps -x to |1>.
        A qubit not in omegas is the spectator, idle in |spectator_state>.
        Returns {qubit: dict(minus=P1 after the -R_Y preparation (starts at 1),
        plus=after +R_Y (starts at 0), cycled=1/2 (1 + minus - plus))}.
        """
        phases = phases or {}
        drives = {q: (w, phases.get(q, 0.0)) for q, w in omegas.items()}
        start = self.ground()
        for q in QUBITS:
            if q not in omegas and spectator_state:
                start = self.pulse(start, q, np.pi)
        out = {q: {} for q in omegas}
        for sign, key in ((-1, 'minus'), (1, 'plus')):
            rho = start
            for q in omegas:
                rho = self.pulse(rho, q, sign * np.pi / 2, np.pi / 2 + phases.get(q, 0.0))
            traj = self.trajectory(rho, times, drives)
            for q in omegas:
                out[q][key] = self.p1(self.pulse(traj, q, -np.pi / 2, np.pi / 2 + phases.get(q, 0.0)), q)
        for q in omegas:
            out[q]['cycled'] = 0.5 * (1 + out[q]['minus'] - out[q]['plus'])
        return out

    def t1rho(self, times, omegas, spectator_state=0):
        """Phase-cycled spin lock of the qubits in omegas with exponential fits: {qubit: dict(p1=, fit=)}."""
        sl = self.spin_lock(times, omegas, spectator_state)
        return {q: dict(p1=r['cycled'], fit=fit_decay(times, r['cycled'])) for q, r in sl.items()}

    def mean_detuning_model(self, omega, delta=None):
        """
        Oscillation of a target locked next to a locked neighbour, mean-detuning
        model (Appendix B4): frequency sqrt(Omega^2 + d^2), amplitude d^2 / 2 Omega_eff^2,
        with d = zeta/2 (drive on resonance with the neighbour in |0>) by default.
        """
        delta = 0.5 * self.zz if delta is None else delta
        f = np.hypot(omega, delta)
        return f, delta ** 2 / (2 * f ** 2)

    def matched_sweep(self, omegas, times):
        """
        Both qubits locked at the same Omega, for every Omega in omegas (Fig. 4):
        the -R_Y(pi/2) traces with a decaying-oscillation fit (free asymptote).
        Returns {qubit: [dict(omega=, p1=, fit=, freqs=, spectrum=), ...]}.
        """
        res = {q: [] for q in QUBITS}
        for omega in omegas:
            sl = self.spin_lock(times, {q: omega for q in QUBITS})
            for q in QUBITS:
                p = sl[q]['minus']
                fit = fit_decay(times, p, 'osc')
                freqs, spec = residual_spectrum(times, p, fit_decay(times, p)['curve'])
                res[q].append(dict(omega=omega, p1=p, fit=fit, freqs=freqs, spectrum=spec))
        return res

    def busy_spectator(self, times, sl_omegas=(0.002, 0.0051), target='target', n_sequences=20,
                       gate_period=188.0, seed=1):
        """
        Fig. 3: the target is idle (R_X(pi/2), wait, tomography: coherence
        2|<sigma+>|), echoed (R_X(pi) at tau/2) or spin-locked (R_Y(pi/2), drive
        along x: <sigma_x>), while the spectator rests in |0> ('quiet') or plays
        a random gate from {R_X,Y(+-pi/2), R_X,Y(pi)} every gate_period ns
        ('gates', averaged over n_sequences random sequences, a new one per shot).
        Returns {arm: {'quiet' / 'gates': dict(signal=, fit=)}}, and 'busy_rate'
        = 1/T_gates - 1/T_quiet (1/ns) per arm.
        """
        rng = np.random.default_rng(seed)
        spectator = OTHER[target]
        times = np.asarray(times, float)
        gate_times = np.arange(gate_period, times[-1], gate_period)
        sequences = [[(t, spectator, *RANDOM_GATES[k]) for t, k in
                      zip(gate_times, rng.integers(len(RANDOM_GATES), size=len(gate_times)))]
                     for _ in range(n_sequences)]

        def coherence(rho):
            x, y, _ = np.moveaxis(self.bloch(rho, target), -1, 0)
            return np.hypot(x, y)

        def sigma_x(rho):
            return self.bloch(rho, target)[..., 0]

        arms = {'idle': (self.pulse(self.ground(), target, np.pi / 2), None, coherence)}
        for omega in sl_omegas:
            arms[f'SL {omega * 1e3:.1f} MHz'] = (self.pulse(self.ground(), target, np.pi / 2, np.pi / 2),
                                                {target: (omega, 0.0)}, sigma_x)
        res = {}
        for name, (start, drives, measure) in arms.items():
            quiet = measure(self.trajectory(start, times, drives))
            busy = np.mean([measure(self.run_events(start, seq, times, drives)) for seq in sequences], axis=0)
            res[name] = {'quiet': quiet, 'gates': busy}

        # echo: one run per window, the target's pi pulse at tau/2
        start = arms['idle'][0]
        quiet = coherence(self.pulse_sequence(times, {target: [(0.5, np.pi, 0.0)]}, start))
        busy = np.zeros(len(times))
        for seq in sequences:
            for k, tau in enumerate(times):
                events = [e for e in seq if e[0] < tau] + [(0.5 * tau, target, np.pi, 0.0)]
                busy[k] += coherence(self.run_events(start, events, [tau])[0])
        res['echo'] = {'quiet': quiet, 'gates': busy / n_sequences}

        out = {}
        for name in ['idle', 'echo'] + [k for k in res if k.startswith('SL')]:
            out[name] = {mode: dict(signal=s, fit=fit_decay(times, s, p_inf=0.0)) for mode, s in res[name].items()}
            out[name]['busy_rate'] = 1 / out[name]['gates']['fit']['T'] - 1 / out[name]['quiet']['fit']['T']
        return out

    def conditional_phase(self, times, omega, flux, t_cz):
        """
        Fig. 7: control prepared in c = 0 or 1, target -R_Y(pi/2) (on -x), then
        for a window tau (times, ns, measured from the start):
          'idle' / 'SL'                         no CZ, target idle / locked;
          'CZ idle' / 'CZ SL on' / 'CZ SL paused'   a CZ at the start, then the target
              idles, is locked with the drive kept on through the flux pulse, or is
              locked only after it.
        The target's drive is centred between the two control states (zero tilt).
        Delta phi = phi(c=1) - phi(c=0) from the target's Bloch vector, in (-pi, pi]
        without a CZ and [0, 2 pi) with one. Returns {arm: dict(t=, dphi=,
        coherence=|r(c=1)|/|r(c=0)|, leakage=P(control in |2>) after the CZ for c = 1)}.
        """
        pair = self.recentered({'target': omega})
        times = np.asarray(times, float)
        drive = {'target': (omega, 0.0)}
        res = {}
        for name in ('idle', 'SL', 'CZ idle', 'CZ SL on', 'CZ SL paused'):
            vectors, leakage = [], 0.0
            for c in (0, 1):
                rho = pair.ground()
                if c:
                    rho = pair.pulse(rho, 'control', np.pi)
                rho = pair.pulse(rho, 'target', -np.pi / 2, np.pi / 2)
                t = times
                if name.startswith('CZ'):
                    rho = pair.cz(rho, flux, t_cz, (omega, 0.0) if name == 'CZ SL on' else None)
                    leakage = np.real(np.diagonal(rho)[pair.number['control'] >= 2].sum())
                    t = np.clip(times - t_cz, 0.0, None)
                traj = pair.trajectory(rho, t, drive if 'SL' in name else None)
                vectors.append(pair.bloch(traj, 'target'))
            phi0, phi1 = (np.arctan2(v[:, 1], v[:, 0]) for v in vectors)
            dphi = np.angle(np.exp(1j * (phi1 - phi0)))
            if name.startswith('CZ'):
                dphi = np.mod(dphi, TWO_PI)
            r0, r1 = (np.hypot(v[:, 0], v[:, 1]) for v in vectors)
            res[name] = dict(t=times, dphi=dphi, coherence=r1 / r0, leakage=leakage)
        return res

    def dressed_gates(self, omega=0.00521, n_blocks=5, samples=16):
        """
        Fig. 6: both qubits locked at the same Omega (drives at their zero-tilt
        detuning, neighbour locked), R_Y(pi/2) prepares |0~> = |+>, and a
        virtual R_Z(pi/2) on both qubits follows each of the first n_blocks - 1
        blocks of one SL period. Returns dict(t=, lab={qubit: (n, 3)},
        dressed={qubit: (n, 3)}, ideal_lab=, ideal_dressed=, fidelity={qubit: (n,)},
        checkpoint=boolean mask of the quarter-period checkpoints).
        """
        pair = self.recentered({q: omega for q in QUBITS})
        drives = {q: (omega, 0.0) for q in QUBITS}
        period = 1.0 / omega
        rho = pair.ground()
        for q in QUBITS:
            rho = pair.pulse(rho, q, np.pi / 2, np.pi / 2)
        psi = rotation(np.pi / 2, np.pi / 2)[:, 0]
        hx = 0.5 * omega * np.array([[0, 1], [1, 0]])
        s = np.linspace(0, period, samples + 1)[:-1]
        t_all, states, ideal = [], [], []
        for k in range(n_blocks):
            traj = pair.trajectory(rho, s, drives)
            t_all.append(k * period + s)
            states.append(traj)
            ideal.append([expm(-1j * TWO_PI * hx * ss) @ psi for ss in s])
            rho = pair.wait(rho, period, drives)
            psi = expm(-1j * TWO_PI * hx * period) @ psi
            if k < n_blocks - 1:
                for q in QUBITS:
                    rho = pair.virtual_z(rho, q, np.pi / 2)
                psi = np.diag([np.exp(-0.25j * np.pi), np.exp(0.25j * np.pi)]) @ psi
        t_all.append([n_blocks * period])
        states.append(rho[None])
        ideal.append([psi])
        t = np.concatenate(t_all)
        states = np.concatenate(states)
        ideal = np.array([v for block in ideal for v in block])
        # rho01 = c0 c1*: x = 2 Re rho01, y = -2 Im rho01
        rho01 = ideal[:, 0] * ideal[:, 1].conj()
        ideal_bloch = np.stack([2 * rho01.real, -2 * rho01.imag,
                                np.abs(ideal[:, 0]) ** 2 - np.abs(ideal[:, 1]) ** 2], axis=-1)

        def to_dressed(v):
            """Undo the drive's rotation about x by TWO_PI Omega t; dressed (X~, Y~, Z~) = lab (Y, Z, X)."""
            th = TWO_PI * omega * t
            x, y, z = v[:, 0], v[:, 1], v[:, 2]
            y2, z2 = y * np.cos(th) + z * np.sin(th), -y * np.sin(th) + z * np.cos(th)
            return np.stack([y2, z2, x], axis=-1)

        lab = {q: pair.bloch(states, q) for q in QUBITS}
        fidelity = {}
        for q in QUBITS:
            v = lab[q]
            fidelity[q] = 0.5 * (np.sum(v * ideal_bloch, axis=-1) + self._qubit_trace(pair, states, q))
        checkpoint = np.isclose(np.mod(np.round(t / (period / 4), 6), 1.0), 0.0)
        return dict(t=t, period=period, lab=lab, dressed={q: to_dressed(lab[q]) for q in QUBITS},
                    ideal_lab=ideal_bloch, ideal_dressed=to_dressed(ideal_bloch),
                    fidelity=fidelity, checkpoint=checkpoint)

    @staticmethod
    def _qubit_trace(pair, rho, q):
        """Population of the qubit's 0-1 block (1 minus its leakage)."""
        diag = np.real(np.diagonal(rho, axis1=-2, axis2=-1))
        return (diag * (pair.number[q] <= 1)).sum(-1)

    def t1rho_sweep(self, omegas, times, neighbour_ratio=1.25):
        """
        T1rho of each qubit against Omega: locked alone (neighbour idle in |0>)
        and with the neighbour locked as well at neighbour_ratio * Omega (Rabi
        frequencies kept apart, away from the Hartmann-Hahn condition, Appendix H
        step v). Returns {'alone' / 'both': {qubit: array of T1rho (ns)}}.
        """
        res = {'alone': {q: [] for q in QUBITS}, 'both': {q: [] for q in QUBITS}}
        for omega in omegas:
            for q in QUBITS:
                res['alone'][q].append(self.t1rho(times, {q: omega})[q]['fit']['T'])
                res['both'][q].append(self.t1rho(times, {q: omega, OTHER[q]: neighbour_ratio * omega})[q]['fit']['T'])
        return {mode: {q: np.array(v) for q, v in r.items()} for mode, r in res.items()}


# ======================================================================= plots
# Each saves a .png to the run folder (save_output) and returns its path.

def _us(t):
    return np.asarray(t) / 1e3


def plot_decoupling_comparison(times, sl, dd, idle, omegas):
    """Fig. 2(a): SL, staggered XY4 and identical XY4 on both qubits at once, with the 2 T1 limit."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, q in zip(axes, ('target', 'control')):
        t1 = idle['t1'][q]['fit']['T']
        for data, label, style in [(dd['xy4'][q], 'XY4', dict(color='#E69F00')),
                                   (dd['staggered'][q], 'staggered XY4', dict(color='k')),
                                   (sl[q], 'SL', dict(color='#7B4FA0'))]:
            fit = data['fit']
            extra = f', n = {fit["n"]:.2f}' if label == 'staggered XY4' else ''
            ax.plot(_us(times), data['p1'], '.', ms=3, **style)
            ax.plot(_us(times), fit['curve'], '-', lw=1.4,
                    label=f'{label}: T2 = {fit["T"] / 1e3:.1f} us{extra}', **style)
        ax.plot(_us(times), 0.5 * (1 + np.exp(-times / (2 * t1))), ':', color='gray',
                label=f'2T1 limit (T1 = {t1 / 1e3:.1f} us)')
        ax.axhline(0.5, color='gray', lw=0.5)
        ax.set(xlabel='idle time / spin-locking time (us)',
               title=f'{q}: Omega_SL/2pi = {omegas[q] * 1e3:.2f} MHz')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('P1 (phase-cycled)')
    fig.suptitle('both qubits operated in parallel: SL against pulsed decoupling')
    fig.tight_layout()
    return save_output('sl_fig2_decoupling')


def plot_idle_experiments(times, idle, zz):
    """Figs. 9 and 10: Ramsey, Hahn echo and T1, sequential and simultaneous, with the Ramsey spectra."""
    fig, axes = plt.subplots(4, 2, figsize=(13, 14))
    for col, q in enumerate(('target', 'control')):
        for row, (exp, title) in enumerate([('ramsey', 'Ramsey'), ('echo', 'Hahn echo')]):
            ax = axes[row, col]
            for mode, color, mark in (('seq', '#0072B2', 'o'), ('sim', '#D55E00', '^')):
                d = idle[f'{exp}_{mode}'][q]
                f = d['fit']
                extra = f', f = {f["f"] * 1e6:.0f} kHz' if f['f'] else ''
                ax.plot(_us(times), d['p1'], mark, ms=2.5, color=color, alpha=0.6)
                ax.plot(_us(times), f['curve'], color=color,
                        label=f'{"sequential" if mode == "seq" else "simultaneous"}: T2 = {f["T"] / 1e3:.1f} us{extra}')
            ax.set(title=f'{q}: {title}', xlabel='idle time (us)', ylabel='P1')
            ax.legend(fontsize=8)
        ax = axes[2, col]
        d = idle['t1'][q]
        ax.plot(_us(times), d['p1'], 'o', ms=2.5, color='#0072B2')
        ax.plot(_us(times), d['fit']['curve'], color='#0072B2', label=f'T1 = {d["fit"]["T"] / 1e3:.1f} us')
        ax.set(title=f'{q}: T1', xlabel='idle time (us)', ylabel='P1')
        ax.legend(fontsize=8)
        ax = axes[3, col]
        for mode, color in (('seq', '#0072B2'), ('sim', '#D55E00')):
            p = idle[f'ramsey_{mode}'][q]['p1']
            spec = np.abs(np.fft.rfft(p - p.mean())) ** 2
            freqs = np.fft.rfftfreq(len(times), times[1] - times[0])
            ax.semilogy(freqs * 1e6, spec / spec.max(), color=color,
                        label='sequential' if mode == 'seq' else 'simultaneous')
        ax.axvline(abs(zz) * 1e6, color='k', ls=':', label='|zeta_ZZ|')
        ax.set(xlim=(0, 4 * abs(zz) * 1e6), ylim=(1e-6, 2), title=f'{q}: Ramsey FFT power',
               xlabel='frequency (kHz)')
        ax.legend(fontsize=8)
    fig.tight_layout()
    return save_output('sl_fig9_10_ramsey_echo_t1')


def plot_matched_sweep(sweep, times, pair):
    """Fig. 4: traces (offset) and residual spectra with both qubits locked at the same Omega, and the fits against the model."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 10), gridspec_kw=dict(width_ratios=[2, 2, 1, 1]))
    for col, q in enumerate(('target', 'control')):
        ax, axs = axes[col], axes[2 + col]
        for k, d in enumerate(sweep[q]):
            color = plt.cm.viridis(k / max(len(sweep[q]) - 1, 1))
            ax.plot(_us(times), d['p1'] + 0.5 * k, color=color, lw=0.8)
            ax.plot(_us(times), d['fit']['curve'] + 0.5 * k, 'k-', lw=0.4)
            ax.text(_us(times[-1]) * 1.01, d['p1'][-1] + 0.5 * k, f'{d["omega"] * 1e3:.2f}', fontsize=7, color=color)
            spec = d['spectrum'] / max(sweep[q][0]['spectrum'].max(), 1e-12)
            axs.plot(d['freqs'] * 1e3, spec + 0.5 * k, color=color, lw=0.8)
            axs.axvline(d['omega'] * 1e3, ymin=0, ymax=1, color=color, ls=':', lw=0.4)
        ax.set(title=f'{q}: P1 (offset by 0.5 per trace; Omega/2pi in MHz on the right)', xlabel='SL duration (us)',
               yticks=[])
        axs.set(title=f'{q}: residual spectra', xlabel='frequency (MHz)', yticks=[],
                xlim=(0, 8 * abs(pair.zz) * 1e3))
    fig.suptitle(f'both qubits spin-locked at the same Omega (|zeta_ZZ|/2pi = {abs(pair.zz) * 1e6:.0f} kHz)')
    fig.tight_layout()
    path = save_output('sl_fig4_matched_sweep')

    omegas = np.array([d['omega'] for d in sweep['target']])
    grid = np.geomspace(omegas.min(), omegas.max(), 200)
    f_model, a_model = pair.mean_detuning_model(grid)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for q, mark in (('target', 'o'), ('control', 's')):
        ax1.plot(omegas * 1e3, [d['fit']['f'] * 1e3 for d in sweep[q]], mark, mfc='none', label=q)
        ax2.plot(omegas * 1e3, [d['fit']['amp'] for d in sweep[q]], mark, mfc='none', label=q)
    ax1.plot(grid * 1e3, f_model * 1e3, 'k--', label='mean-detuning model sqrt(Omega^2 + (zeta/2)^2)')
    ax1.plot(grid * 1e3, grid * 1e3, ':', color='gray', label='Omega')
    ax2.plot(grid * 1e3, a_model, 'k--', label='mean-detuning model (zeta/2)^2 / 2 Omega_eff^2')
    ax2.axhline(0.01, color='gray', ls=':', label='1 %')
    for ax in (ax1, ax2):
        ax.set_xscale('log')
        ax.axvline(2.5 * abs(pair.zz) * 1e3, color='C3', ls=':', lw=0.8, label='2.5 |zeta|')
        ax.set_xlabel('Omega_SL/2pi (MHz)')
        ax.legend(fontsize=8)
    ax1.set(ylabel='oscillation frequency (MHz)', yscale='log')
    ax2.set(ylabel='oscillation amplitude in P1', yscale='log', ylim=(1e-5, 1))
    fig.tight_layout()
    save_output('sl_fig4_oscillation_vs_omega')
    return path


def plot_busy_spectator(times, busy):
    """Fig. 3: decays with the spectator quiet or running gates, and the coherence times."""
    names = list(busy)
    fig, axes = plt.subplots(1, len(names) + 1, figsize=(4 * (len(names) + 1), 4.2))
    for ax, name in zip(axes, names):
        for mode, style, label in (('quiet', dict(mfc='none', ls='--'), 'spectator in |0>'),
                                   ('gates', dict(ls='-'), 'spectator runs gates')):
            d = busy[name][mode]
            ax.plot(_us(times), d['signal'], 'o', ms=4, color='C2' if name in ('idle', 'echo') else '#7B4FA0',
                    mfc=style.get('mfc'))
            ax.plot(_us(times), d['fit']['curve'], ls=style['ls'], color='k', lw=0.8,
                    label=f'{label}: {d["fit"]["T"] / 1e3:.1f} us')
        ax.set(title=f'target {name}', xlabel='window tau (us)',
               ylabel='coherence 2|<sigma+>|' if name in ('idle', 'echo') else '<sigma_x>', ylim=(0, 1.05))
        ax.legend(fontsize=8)
    ax = axes[-1]
    x = np.arange(len(names))
    for k, (mode, hatch) in enumerate((('quiet', ''), ('gates', '//'))):
        vals = [busy[n][mode]['fit']['T'] / 1e3 for n in names]
        bars = ax.bar(x + (k - 0.5) * 0.38, vals, 0.38, hatch=hatch, fill=(mode == 'gates'),
                      label='spectator in |0>' if mode == 'quiet' else 'spectator runs gates')
        ax.bar_label(bars, fmt='%.0f', fontsize=7)
    ax.set_xticks(x, names, rotation=20, fontsize=8)
    ax.set(ylabel='T2 (us)', title='coherence time')
    ax.legend(fontsize=8)
    fig.tight_layout()
    return save_output('sl_fig3_busy_spectator')


def plot_conditional_phase(cphase):
    """Fig. 7(a,b) for each Omega in cphase = {Omega: conditional_phase result}."""
    fig, axes = plt.subplots(len(cphase), 2, figsize=(12, 4.2 * len(cphase)), squeeze=False)
    for row, (omega, res) in enumerate(cphase.items()):
        ax = axes[row, 0]
        for name, color in (('idle', '#009E73'), ('SL', '#7B4FA0')):
            ax.plot(res[name]['t'], res[name]['dphi'], '.-', ms=3, lw=0.6, color=color,
                    label='idle (no SL)' if name == 'idle' else 'spin locking')
        ax.axhline(0, color='gray', ls=':')
        ax.set(ylim=(-np.pi / 2, np.pi / 2), title=f'no CZ, Omega_SL/2pi = {omega * 1e3:.2f} MHz',
               xlabel='SL / idle duration (ns)', ylabel='conditional phase (rad)')
        ax.legend(fontsize=8)
        ax = axes[row, 1]
        for name, color, label in (('CZ idle', '#009E73', 'idle (no SL)'), ('CZ SL on', '#7B4FA0', 'SL on through the CZ'),
                                   ('CZ SL paused', '#CC79A7', 'SL paused for the CZ')):
            ax.plot(res[name]['t'], res[name]['dphi'], '.-', ms=3, lw=0.6, color=color, label=label)
        ax.axhline(np.pi, color='gray', ls=':')
        ax.set(ylim=(np.pi / 2, 3 * np.pi / 2), title=f'CZ at the start, Omega_SL/2pi = {omega * 1e3:.2f} MHz',
               xlabel='SL / idle duration (ns)', ylabel='conditional phase (rad)')
        ax.legend(fontsize=8)
    fig.tight_layout()
    return save_output('sl_fig7_conditional_phase')


def conditional_phase_table(cphase, pair):
    """The numbers of Fig. 7(e), as text lines."""
    lines = ['conditional phase (Fig. 7(e)):',
             '  Omega/2pi | |zeta|/2pi from idle drift | amp. no CZ | dphi-pi CZ: idle / on / paused | '
             'amp. CZ on / paused | coherence CZ: idle / on / paused | leakage (control |2>): idle / on']
    for omega, r in cphase.items():
        t = r['idle']['t']
        slope = np.polyfit(t, np.unwrap(r['idle']['dphi']), 1)[0]  # rad / ns
        amp = lambda d: 0.5 * (np.max(d) - np.min(d))
        win = t > t[0] + 1.0 / omega  # skip the first SL period
        dphi_cz = [np.degrees(r['CZ idle']['dphi'][0] - np.pi),
                   np.degrees(np.mean(r['CZ SL on']['dphi'][win]) - np.pi),
                   np.degrees(np.mean(r['CZ SL paused']['dphi'][win]) - np.pi)]
        lines.append(
            f'  {omega * 1e3:5.2f} MHz | {abs(slope) / TWO_PI * 1e6:7.1f} kHz (model {abs(pair.zz) * 1e6:.1f}) | '
            f'{np.degrees(amp(r["SL"]["dphi"][win])):5.2f} deg (|zeta|/Omega = {np.degrees(abs(pair.zz) / omega):.2f}) | '
            + ' / '.join(f'{v:+.2f}' for v in dphi_cz) + ' deg | '
            f'{np.degrees(amp(r["CZ SL on"]["dphi"][win])):.2f} / {np.degrees(amp(r["CZ SL paused"]["dphi"][win])):.2f} deg | '
            + ' / '.join(f'{np.mean(r[k]["coherence"]):.3f}' for k in ('CZ idle', 'CZ SL on', 'CZ SL paused')) + ' | '
            f'{r["CZ idle"]["leakage"] * 100:.3f} / {r["CZ SL on"]["leakage"] * 100:.3f} %')
    return lines


def plot_dressed_gates(dg):
    """Fig. 6(b,c): Bloch components of both qubits in the lab rotating frame and in the dressed frame."""
    t, cp = dg['t'], dg['checkpoint']
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, frame, ideal, comps in ((axes[0], 'lab', dg['ideal_lab'], ('<X>', '<Y>', '<Z>')),
                                    (axes[1], 'dressed', dg['ideal_dressed'], ('<X~>', '<Y~>', '<Z~>'))):
        for k, (comp, color) in enumerate(zip(comps, ('#0072B2', '#E69F00', '#009E73'))):
            ax.plot(t, ideal[:, k], '-', color=color, lw=1, label=f'{comp} ideal')
            for q, mark, mfc in (('target', 'o', color), ('control', 's', 'none')):
                ax.plot(t[cp], dg[frame][q][cp, k], mark, color=color, mfc=mfc, ms=5, label=f'{comp} {q}')
        for j in range(1, int(round(t[-1] / dg['period']))):
            ax.axvline(j * dg['period'], color='#E69F00', alpha=0.25, lw=4)
        ax.set(ylabel=f'{frame} frame', ylim=(-1.15, 1.15))
        ax.legend(fontsize=7, ncol=3, loc='lower left')
    axes[1].set_xlabel('time (ns)')
    fid = {q: np.mean(dg['fidelity'][q][cp]) for q in QUBITS}
    fig.suptitle(f'virtual R_Z(pi/2) between whole SL periods ({dg["period"]:.0f} ns); mean state fidelity '
                 + ', '.join(f'{q} {fid[q]:.4f}' for q in QUBITS))
    fig.tight_layout()
    return save_output('sl_fig6_dressed_gates')


def plot_t1rho_vs_omega(omegas, sweep, idle):
    """T1rho against Omega (alone and with the neighbour locked), with T1, 2 T1, Ramsey T2* and echo T2 for comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, q in zip(axes, ('target', 'control')):
        ax.plot(omegas * 1e3, sweep['alone'][q] / 1e3, 'o-', color='#7B4FA0', label='T1rho, neighbour idle in |0>')
        ax.plot(omegas * 1e3, sweep['both'][q] / 1e3, 's--', color='#CC79A7', mfc='none',
                label='T1rho, neighbour spin-locked too')
        t1 = idle['t1'][q]['fit']['T']
        for value, style, label in [
                (2 * t1, dict(color='gray', ls=':'), '2 T1 limit'),
                (t1, dict(color='k', ls='-'), 'T1'),
                (idle['ramsey_seq'][q]['fit']['T'], dict(color='#0072B2', ls='--'), 'Ramsey T2*, sequential'),
                (idle['ramsey_sim'][q]['fit']['T'], dict(color='#D55E00', ls='--'), 'Ramsey T2*, simultaneous'),
                (idle['echo_sim'][q]['fit']['T'], dict(color='#D55E00', ls='-.'), 'Hahn echo T2, simultaneous')]:
            ax.axhline(value / 1e3, lw=1.2, label=f'{label}: {value / 1e3:.1f} us', **style)
        ax.set(xscale='log', xlabel='Omega_SL/2pi (MHz)', title=q)
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=7)
    axes[0].set_ylabel('time (us)')
    fig.suptitle('T1rho against the SL Rabi frequency, with T1 and Ramsey for comparison')
    fig.tight_layout()
    return save_output('sl_t1rho_vs_omega')
