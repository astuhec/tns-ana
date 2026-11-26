
import numpy as np
import sys
from scipy.special import roots_legendre
import json

sys.path.append("/home/stuhecana/tns-ana/main-programs/") 

import tns_helpers as helpers
import tns_tokovi as tokovi

''' create TNS class '''
class TNS:
    def __init__(self, input_file, hopping_file, interaction_file, perturbation_file,
                 Ny=None, Nx=None, rho=None, energije=None, fs=None, vecs=None, fock=None, hartree=None, pos=None, faktor=None,
                 V=None, U=None, mu=None, Gamma_oc=None, Gamma_tr=None, *, n_target=None,initial_guess=False,
                 include_hartree=None, include_hartree2=None, static_hartree=None, hartree_shift=None):
        
        """Read parameters and initialize the system.

        By default, a supplied external state is reused without solving it.
        With initial_guess=True, rho is required and is only a starting density:
        rebuild its mean fields and solve the T=0 state and mu for n_target.
        Other supplied state arrays are ignored; mu seeds the solve (or defaults
        to the input file). Gamma_oc=0 supports only n_target=2.
        mu may be None / null in the input file when the state is solved here (GS or initial_guess):
        the T=0 solvers do not need a guess (midgap for Gamma_oc=0, bracketing for Gamma_oc>0).

        Hartree flags (keyword or input-file keys of the same name):
        include_hartree (default True): dynamical Hartree field in the mean-field Hamiltonian, as before.
            False: interaction with n -> n - <n> (takarada include_hartree=False), so no Hartree field.
        static_hartree (default True, only used with include_hartree=False): keep the static Hartree shift
            of a reference state as a fixed on-site energy, so that at that state the bands, gap and mu are
            exactly the ones with Hartree. The shift is put into self.hop (k-independent, diagonal); it is a
            one-body term, so it enters the band energies but no current operator, mat or Delta J2.
            Reference state: the T=0 state solved here with Hartree (GS / initial_guess), or a supplied
            external state that was solved with Hartree (its hartree array is nonzero). Then the shift is
            frozen, self.hartree = 0 and self.hartree_list = []; at finite T only the Fock field changes.
        hartree_shift: explicit 6x6 (or length-6 diagonal) shift instead of the frozen one, e.g.
            'hartree_shift' saved by collect_data of an earlier include_hartree=False run. Needed to reuse an
            external state from such a run (its hartree array is zero).
        static_hartree=False: no shift at all (bands and phase change at the same U, V).
        include_hartree2 (default = include_hartree): Hartree channels (sigma_0, sigma_z, Hubbard) in the RPA
            kernel; False keeps only the Fock channels (sigma_x, sigma_y on the V-bonds), see tokovi.rpa_channels.
        """
        if initial_guess and rho is None:
            raise ValueError("initial_guess=True requires rho")

        with open(input_file, "r", encoding="utf-8") as f:
            params = json.load(f)

        self.Ny = params["Ny"] if Ny==None else Ny
        self.Nx = params["Nx"] if Nx==None else Nx

        self.N_epsilon = params["N_epsilon"]
        
        print(f'=' * 80 + '\n' + 'Started TNS calculation' + '\n' + f'=' * 80, flush=True)
        print(f'Initialized lattice with Ny={self.Ny} and Nx={self.Nx} unit cells.', flush=True)
        self.Nk = self.Ny * self.Nx
        self.U = params["U"] if U==None else U # eV
        self.V = params["V"] if V==None else V # eV
        self.a = params["a"] # A
        self.b = params["b"] # A
        self.b2 = params["b2"] # A
        self.c = params["c"] # A

        self.Gamma_tr = params["Gamma_tr"] if Gamma_tr==None else Gamma_tr
        self.Gamma_oc = params["Gamma_oc"] if Gamma_oc==None else Gamma_oc

        self.parameters1 = list(params["parameters1"].values())
        self.parameters2 = list(params["parameters2"].values())

        self.mu = params.get("mu") if mu is None else mu
        eps0 = params["eps0"]

        self.include_hartree = bool(params.get("include_hartree", True) if include_hartree is None else include_hartree)
        self.include_hartree2 = bool(params.get("include_hartree2", self.include_hartree)
                                     if include_hartree2 is None else include_hartree2)
        self.static_hartree = bool(params.get("static_hartree", True) if static_hartree is None else static_hartree)

        self.n_target = params["n_target"] if n_target==None else n_target
        self.faktor = params["faktor"] if faktor==None else faktor

        Ky = 2*np.pi/self.b * np.arange(-self.Ny//2, self.Ny//2) / self.Ny
        Kx = 2*np.pi/self.a * np.arange(-self.Nx//2, self.Nx//2) / self.Nx 
        Kxmesh, Kymesh = np.meshgrid(Kx, Ky)
        self.nx = Kymesh.shape[1]
        self.kxmesh = Kxmesh
        self.kymesh = Kymesh

        self.hop = helpers.H_hopping(self.kymesh, self.kxmesh, self.a, self.b, faktor=self.faktor, file=hopping_file)
        self.perturb = helpers.H_perturb(self.kymesh, self.kxmesh, self.a, self.b, file=perturbation_file)
        full_hartree_list = helpers.make_hartree_list(interaction_file)

        # Hartree mode, see docstring. freeze: solve (or take) the state with Hartree, then freeze its shift
        self.hartree_shift = np.zeros((6, 6), dtype=complex)
        if hartree_shift is not None:
            if self.include_hartree or not self.static_hartree:
                raise ValueError("hartree_shift is used only with include_hartree=False and static_hartree=True")
            hartree_shift = np.asarray(hartree_shift, dtype=complex)
            if hartree_shift.shape == (6,):
                hartree_shift = np.diag(hartree_shift)
            if hartree_shift.shape != (6, 6) or np.any(np.abs(hartree_shift - np.diag(np.diag(hartree_shift))) > 0):
                raise ValueError("hartree_shift must be a diagonal 6x6 matrix or a length-6 vector")
            self.hartree_shift = hartree_shift
            self.hop = self.hop + hartree_shift[:, :, np.newaxis, np.newaxis]
        freeze = (not self.include_hartree) and self.static_hartree and hartree_shift is None
        self.hartree_list = full_hartree_list if (self.include_hartree or freeze) else []

        self.rho = np.array(rho, dtype=complex, copy=True) if initial_guess else helpers.Rho0(self.Ny, self.Nx)
        if initial_guess and self.rho.shape != (6, 6, self.Ny, self.Nx):
            raise ValueError("Initial rho must have shape (6, 6, Ny, Nx)")
        self.fock = helpers.H_fock(self.kxmesh, self.Nk, self.rho, self.a, self.V)
        self.hartree = helpers.H_hartree(self.rho, self.Nk, self.U, self.V, self.hartree_list)
        
        state = (rho, energije, fs, vecs, fock, hartree)

        if initial_guess:
            self.rho, self.energije, self.fs, self.vecs, self.fock, self.hartree, self.err, self.n, self.mu = helpers.ground_state_fixed_filling(
                self.kxmesh, self.rho, self.hop, self.perturb, self.hartree, self.fock,
                self.a, self.U, self.V, T=0.0, mu0=self.mu, dmu=self.parameters1[0],
                Gamma=self.Gamma_oc, maxiter=5000, mix=0.5, epsilon=1e-12,
                eps0=eps0, N_epsilon=self.N_epsilon, hartree_list=self.hartree_list,
                n_target=self.n_target, n_pass=1e-7)
        elif all(x is None for x in state):
                  # if input data is not provided, find GS
            self.rho, self.energije, self.fs, self.vecs, self.fock, self.hartree, self.err, self.n = helpers.GS(self.kxmesh, self.rho, self.hop, self.perturb, self.hartree, self.fock, self.mu, 0.0, eps0, self.a, self.U, self.V, epsilon=1e-12, maxiter=10000, N_epsilon=self.N_epsilon, hartree_list=self.hartree_list)
            mu0 = 0.5 * (np.min(self.energije[2]) + np.max(self.energije[1]))
            if self.Gamma_oc==0.0:
                self.mu = mu0
            else:
                self.rho, self.energije, self.fs, self.vecs, self.fock, self.hartree, self.err, self.n, self.mu = helpers.ground_state_fixed_filling(self.kxmesh, self.rho, self.hop, self.perturb, self.hartree, self.fock, self.a, self.U, self.V, 0.0, self.mu, self.parameters1[0], self.Gamma_oc, 1000, 0.5, 1e-12, 0.0, self.N_epsilon, self.hartree_list, self.n_target, 1e-7)
        else:      # if input data is provided, use it to initialize
            if self.mu is None:
                raise ValueError("A supplied external state needs its mu")
            if not self.include_hartree:
                # the state must solve the same Hamiltonian: check its Hartree field against the chosen mode
                h_state = np.zeros((6, 6), dtype=complex) if hartree is None else np.asarray(hartree, dtype=complex)
                h_rho = helpers.H_hartree(rho, self.Nk, self.U, self.V, full_hartree_list)
                has_hartree = np.max(np.abs(h_state)) > 0
                if freeze:
                    if not has_hartree:
                        raise ValueError("static_hartree=True with an external state without Hartree field: pass the "
                                         "hartree_shift of the run that produced it (collect_data 'hartree_shift')")
                    if not np.allclose(h_state, h_rho, rtol=0, atol=1e-8):
                        raise ValueError("The supplied hartree array is not H_hartree(rho); cannot freeze it")
                elif hartree_shift is not None:
                    if has_hartree and not np.allclose(h_state, self.hartree_shift, rtol=0, atol=1e-8):
                        raise ValueError("The supplied state has a Hartree field different from hartree_shift")
                    hartree = np.zeros((6, 6), dtype=complex)   # its one-body part is now in self.hop
                elif has_hartree:
                    raise ValueError("include_hartree=False, static_hartree=False: the supplied state was solved with "
                                     "Hartree and is not a solution without it. Use initial_guess=True with its rho, "
                                     "or static_hartree=True")
            n = helpers.Occupation(rho)
            self.rho, self.energije, self.fs, self.vecs, self.err, self.n, self.fock, self.hartree = rho, energije, fs, vecs, 0.0, n, fock, hartree
        if freeze:
            # the state was solved with Hartree; keep its Hartree field as a fixed on-site energy. The state is
            # then also a solution of the Hamiltonian without dynamical Hartree (same bands, same mu).
            self.hartree_shift = np.array(self.hartree, dtype=complex, copy=True)
            self.hop = self.hop + self.hartree_shift[:, :, np.newaxis, np.newaxis]
            self.hartree = np.zeros((6, 6), dtype=complex)
            self.hartree_list = []
        if not self.include_hartree:
            print('Hartree: no dynamical Hartree field (n -> n - <n>); static on-site shift ' +
                  (f'{np.round(np.diag(self.hartree_shift).real, 5)} eV' if self.static_hartree else 'none'), flush=True)
        self.rho0 = self.rho
        self.mu0 = self.mu

        phi_full = helpers.Phi(self.kxmesh, self.rho, self.a).real
        self.phi = phi_full[0]
        pos12 = np.array([0.,self.a])
        pos34 = np.array([0.,-self.a])
        print('-' * 80, flush=True)
        print(f'Found ground state.' + '\n' + 'Order parameter components are:' + '\n' + \
              f'phi_15 = {np.round(phi_full[0], 8)}' + '\n' + \
              f'phi_25 = {np.round(phi_full[1], 8)}' + '\n' + \
              f'phi_36 = {np.round(phi_full[2], 8)}' + '\n' + \
              f'phi_36 = {np.round(phi_full[3], 8)}' + '\n' + '-' * 80, flush=True)
        print('Delta components are:' + '\n' + 
              f'Deltas_15: {helpers.Delta_full(self.kxmesh, self.Nk, self.rho, 0, 4, pos12).real}' + '\n' + 
              f'Deltas_25: {helpers.Delta_full(self.kxmesh, self.Nk, self.rho, 1, 4, pos12).real}' + '\n' + 
              f'Deltas_36: {helpers.Delta_full(self.kxmesh, self.Nk, self.rho, 2, 5, pos34).real}' + '\n' + 
              f'Deltas_46: {helpers.Delta_full(self.kxmesh, self.Nk, self.rho, 3, 5, pos34).real}' + '\n'  + '-' * 80 + '\n' + 
              f'Chemical potential is {np.round(self.mu, 5)} eV' + '\n' + \
              f'Occupation is {np.round(self.n, 5)}' + '\n' + '-' * 80, flush=True
            )
        
        self.kinetic_extend = tokovi.kinetic(extend=True, faktor=self.faktor, file=hopping_file)
        self.kinetic = tokovi.kinetic(faktor=self.faktor, file=hopping_file)
        # self.kinetic has already been rescaled by self.faktor in tokovi.kinetic.
        self.tok = tokovi.j_tok(self.kymesh, self.kxmesh, self.a, self.b, self.b2, self.kinetic, pos=pos)
        self.dH_dk = tokovi.velocity_HF(self.kymesh, self.kxmesh, self.a, self.b, self.kinetic)
        self.interaction = tokovi.interaction(file=interaction_file)
        if pos==None:
            self.pos = tokovi.positions(self.a, self.b, self.b2)
        elif pos==0:
            pos = []
            for i in range(7):
                pos.append([0.0,0.0])
            self.pos = np.array(pos)
        self.geom, self.phases = tokovi.input_data(self.kymesh, self.kxmesh, self.a, self.b, self.pos, self.kinetic_extend, self.interaction)
        self.thetas = tokovi.thetas_kernel(self.interaction, self.U, self.V, self.a, include_hartree2=self.include_hartree2)
        # state-independent weights of the same-bond constant s_sb (see velocities)
        self.same_bond_weights = tokovi.same_bond_weights(self.interaction, self.a, self.b, self.kymesh, self.kxmesh,
                                                          self.tok, include_hartree2=self.include_hartree2)
        self.velocities()
        
        self.phis = []
        self.mus = []
        self.transport_gaps = []
        self.optical_gaps = []
        self.errors = []
        self.occupations = []
        self.Ts = []

        ''' Boltzmann coefficients '''
        self.L11x_boltz = []
        self.L11y_boltz = []

        self.L12x_boltz = []
        self.L12y_boltz = []

        self.L11xy_boltz = []
        self.L12xy_boltz = []

        ''' Kubo coefficients from Kubo formula'''
        self.L11x = []
        self.L11y = []
        self.L12x = []

        self.L12y = []
        self.L12qx = []
        self.L12qy = []    

        self.L11xy = []    
        self.L12xy = []    
        self.L12qxy = []

        self.L11yx = []
        self.L12yx = [] 
        self.L12qyx = []    

        ''' Kubo coefficients from omega to 0, without and without vertex corrections '''
        self.L11x_0 = []
        self.L12x_0 = []
        self.L12qx_0 = []
        self.L11x_corr = []
        self.L12x_corr = []
        self.L12qx_corr = []

        self.L11y_0 = []
        self.L12y_0 = []
        self.L12qy_0 = []
        self.L11y_corr = []
        self.L12y_corr = []
        self.L12qy_corr = []

        self.L11xy_0 = []
        self.L12xy_0 = []
        self.L12qxy_0 = []
        self.L11xy_corr = []
        self.L12xy_corr = []
        self.L12qxy_corr = []

        self.L11yx_0 = []
        self.L12yx_0 = []
        self.L12qyx_0 = []
        self.L11yx_corr = []
        self.L12yx_corr = []
        self.L12qyx_corr = [] 

    @staticmethod
    def check_current_flags(impose_additional, add_delta_J2):
        if add_delta_J2 and impose_additional:
            raise ValueError("add_delta_J2=True with impose_additional=True subtracts the Hartree part twice")
        if not add_delta_J2 and not impose_additional:
            raise ValueError("add_delta_J2=False with impose_additional=False counts the Hartree energy current twice "
                             "(in mat and in the band energies of the SB term); use add_delta_J2=True")

    def velocities(self, impose_deltas=True, impose_additional=False, add_delta_J2=True, exclude_same_bond=True) -> None:
        ''' mat_x, mat_y: non-local interaction current (interaction-bond vector piece), used as
            L12 = SB + <j; mat>; s_sb: same-bond constant for the SB vertex correction.
            impose_deltas: Pauli principle explicitly on same-bond pairs (same-spin part), see
            tokovi.compute_all_mf_matrices; does not change mat.
            add_delta_J2: add the p-part of tokovi.delta_J2_tok (the <n>-subtraction in H_int, P_int), which
            removes the Hartree term M3. impose_additional=True is the older ad hoc removal of M3; exactly one
            of the two must be used.
            exclude_same_bond (with add_delta_J2): which bookkeeping of the Pauli-forbidden same-spin same-bond
            term (as in takarada, see same-bond.tex):
              True  (B): delta_J2 subtracts only the opposite-spin Hartree term on same-bond pairs, and the SB
                         vertex uses chi_rhojE0 - s_sb. Each piece (SB, <j;mat>, bubbles and vertex corrections)
                         vanishes at a PH-symmetric point.
              False (A): delta_J2 subtracts the full Hartree term, s_sb = 0. Same total, other pieces.
            s_sb = 0 only for add_delta_J2=True, exclude_same_bond=False (Hartree half in mat).
            See takarada/latex/tekst.tex. '''
        self.check_current_flags(impose_additional, add_delta_J2)
        # Boltzmann's group velocities using Hellmann-Feynmann
        self.dfock_dk = tokovi.velocity_fock_HF(self.rho, self.kymesh, self.kxmesh, self.a, self.V)
        self.velocity_x = np.einsum('iixy-> ixy', tokovi.operator_tilde(self.dH_dk[0] + self.dfock_dk[0], self.vecs).real)
        self.velocity_y = np.einsum('iixy-> ixy', tokovi.operator_tilde(self.dH_dk[1] + self.dfock_dk[1], self.vecs).real)

        # Kubo's velocities
        self.current_x = tokovi.hermitize_operator(tokovi.operator_tilde(self.tok[0], self.vecs))
        self.current_y = tokovi.hermitize_operator(tokovi.operator_tilde(self.tok[1], self.vecs))

        # same-bond constant (per spin), shape (2, Nop) for x, y
        s_sb = tokovi.same_bond_constant(self.same_bond_weights, self.rho)
        hartree_half_in_mat = add_delta_J2 and not exclude_same_bond
        self.s_sb = np.zeros_like(s_sb) if hartree_half_in_mat else s_sb

        # non-local interaction current
        mat1, mat2, mat3, mat4 = tokovi.compute_all_mf_matrices(self.kymesh, self.rho, self.geom, self.phases, self.a, self.b, self.U, self.V,
                                                                impose_additional=impose_additional, impose_deltas=impose_deltas)
        if impose_additional:
            mat = mat2 + mat3 + mat4
        else:
            mat = mat1 + mat2 + mat3 + mat4
        if add_delta_J2:
            # only the interaction-bond (p) part; the kinetic-bond part is contained in the SB term.
            dJ2, _ = tokovi.delta_J2_tok(self.kinetic, self.interaction, self.pos, self.kxmesh, self.kymesh, self.rho,
                                         self.U, self.V, self.a, self.b, exclude_same_bond=exclude_same_bond)
            mat = mat + dJ2
        self.current_flags = dict(impose_deltas=impose_deltas, impose_additional=impose_additional,
                                  add_delta_J2=add_delta_J2, exclude_same_bond=exclude_same_bond)
        mat_dag = np.swapaxes(mat.conj(), 1, 2)
        relative_error = np.linalg.norm(mat - mat_dag) / max(np.linalg.norm(mat), 1e-30)
        assert relative_error < 1e-10, (
            f"Nonlocal MF current is not Hermitian: {relative_error}"
        )
        mat_tilde = tokovi.hermitize_operator(tokovi.operator_tilde(mat, self.vecs))
        self.mat_x = mat_tilde[0]
        self.mat_y = mat_tilde[1]
        
    def density_of_states(self, epsilons):
        return helpers.DoS(self.kymesh, self.kxmesh, self.energije, epsilons, self.mu, self.velocity_x, self.velocity_y, faktor=self.faktor)

    def next_T(self, i) -> None:
        if i == 1:
            dmu, maxiter, maxiter_last, eps_last, mix, mix2, mix3, n_pass, max_trials = self.parameters1
        elif i == 2:
            dmu, maxiter, maxiter_last, eps_last, mix, mix2, mix3, n_pass, max_trials = self.parameters2

        mu_candidate = self.mu
        rho, energije, fs, vecs, fock, hartree, err, n, mu = helpers.NewMu(self.n_target, self.kxmesh, self.rho, self.hop, self.perturb, self.hartree, self.fock,
                                                                self.a, self.U, self.V, self.T, mu_candidate, 
                                                                dmu, self.Gamma_oc, maxiter, maxiter_last, eps_last, mix, mix2, mix3, n_pass, max_trials, hartree_list=self.hartree_list)
        self.rho = rho
        self.energije = energije
        self.fs = fs
        self.vecs = vecs
        self.fock = fock
        self.hartree = hartree
        self.mu = mu
        self.err = err
        self.n = n

    def run_Tdependence(self, input_temperature, save_during=False, file_name='out.npz', outfile_name='data_out.npz',
                        own_beta=None, betas_own=None, stops_own=None, deg=None,
                        impose_deltas=True, impose_additional=False, add_delta_J2=True, exclude_same_bond=True,
                        bubble="exact"):
        ''' impose_deltas, impose_additional, add_delta_J2, exclude_same_bond: see velocities().
            bubble: "exact" (accurate bubbles for the vertex corrections) or "quadrature" (previous
            Gauss-Legendre bubbles). '''
        self.check_current_flags(impose_additional, add_delta_J2)

        with open(input_temperature, "r", encoding="utf-8") as f:
            params_all = json.load(f)

        evaluate_transport_DC = params_all['evaluate_transport_DC']
        evaluate_vertex_DC = params_all['evaluate_vertex_DC']
        if evaluate_vertex_DC and self.Gamma_tr != self.Gamma_oc:
            print(f'Warning: Gamma_tr={self.Gamma_tr} != Gamma_oc={self.Gamma_oc}. The vertex corrections '
                  'are consistent (e.g. Goldstone mode) only if the ground state uses the same Gamma as the bubbles.',
                  flush=True)

        print('Started to find temperature dependence of transport coefficients.', flush=True)
        if evaluate_transport_DC == True:
            print('Will calculate Boltzmann and Kubo bubble DC coefficients.', flush=True)
        if evaluate_vertex_DC == True:
            print('Will calculate Kubo bubble DC coefficients and vertex corrections.', flush=True)
        if evaluate_transport_DC == False and evaluate_vertex_DC == False:
            print('Will not calculate transport coefficients, but will find self-consistent rho(T) and mu(T).', flush=True)
        params = params_all['params']
        Nomega = params['Nomega']
        eps = params['eps']
        omega0_low = params['omega0_low']
        omega0_high = params['omega0_high']
        omega0_len = params['omega0_len']
        omega0 = np.logspace(omega0_low, omega0_high, omega0_len)
        eps2 = params['eps2']
        deg = params['deg'] if deg==None else deg
        n_workers = params['n_workers']

        betas0 = params_all['beta0']
        scale = params_all['scale']
        Nbetas = params_all['Nbetas']
        freq_betas = params_all['freq_betas']

        if own_beta==None:
            betas = betas0 / scale**np.arange(1, Nbetas+1)
            max_stop = int(Nbetas // freq_betas)
            stops = [freq_betas*i for i in range(1, max_stop+1)]
        else:
            betas = betas_own
            stops = stops_own

        if evaluate_vertex_DC:
            nodes, weights = roots_legendre(deg)

        for i, beta in enumerate(betas):
            T = 1/beta
            self.T = T
            if i not in stops:
                if (i+1) in stops:
                    rho_save = self.rho
                    energije_save = self.energije
                    fs_save = self.fs
                    vecs_save = self.vecs
                    fock_save = self.fock
                    hartree_save = self.hartree
                    mu_save = self.mu
                    err_save = self.err
                    n_save = self.n
                self.next_T(2)
            else:
                self.next_T(1)
                self.Ts.append(T)
                self.phis.append(helpers.Phi(self.kxmesh, self.rho, self.a)[0].real)
                print(f'Progress {i/len(betas)}, beta={int(beta)}, phi={np.round(self.phis[-1],5)}', flush=True)
                self.transport_gaps.append(np.min(self.energije[2]) - np.max(self.energije[1]))
                self.optical_gaps.append(np.min(self.energije[2] - self.energije[1]))
                self.mus.append(self.mu)
                self.errors.append(self.err)
                self.occupations.append(self.n)

                if self.Gamma_tr>0.0 and evaluate_transport_DC:
                    self.DC_coefficients(eps, Nomega, self.Gamma_tr, impose_deltas=impose_deltas,
                                         impose_additional=impose_additional, add_delta_J2=add_delta_J2,
                                         exclude_same_bond=exclude_same_bond)

                if self.Gamma_tr>0.0 and evaluate_vertex_DC:
                    self.DC_bubble_corr(nodes, weights, self.Gamma_tr, omega0, eps2, n_workers, impose_deltas=impose_deltas,
                                        impose_additional=impose_additional, add_delta_J2=add_delta_J2,
                                        exclude_same_bond=exclude_same_bond, bubble=bubble)

                if i > 0:
                    self.rho = rho_save
                    self.energije = energije_save
                    self.fs = fs_save
                    self.vecs = vecs_save
                    self.fock = fock_save
                    self.hartree = hartree_save
                    self.mu = mu_save
                    self.err = err_save
                    self.n = n_save

                if save_during:
                    results_intermediate = self.collect_results()
                    np.savez(file_name, **results_intermediate)

                    data = self.collect_data()
                    np.savez(outfile_name, **data)

        print('-' * 80 + '\n' + \
              'Finished calculation.', flush=True)

    def transport_functions(self, epsilons, Gamma):
        phi_x = tokovi.phi_Kubo(self.current_x, self.current_x, epsilons, self.energije, Gamma, self.mu)
        phi_y = tokovi.phi_Kubo(self.current_y, self.current_y, epsilons, self.energije, Gamma, self.mu)
        phiQ_x = tokovi.phi_Kubo(self.mat_x, self.current_x, epsilons, self.energije, Gamma, self.mu)
        phiQ_y = tokovi.phi_Kubo(self.mat_y, self.current_y, epsilons, self.energije, Gamma, self.mu)
        phi_xy = tokovi.phi_Kubo(self.current_x, self.current_y, epsilons, self.energije, Gamma, self.mu)
        phi_yx = tokovi.phi_Kubo(self.current_y, self.current_x, epsilons, self.energije, Gamma, self.mu)
        phiQ_xy = tokovi.phi_Kubo(self.current_x, self.mat_y, epsilons, self.energije, Gamma, self.mu)
        phiQ_yx = tokovi.phi_Kubo(self.current_y, self.mat_x, epsilons, self.energije, Gamma, self.mu)
        return phi_x, phi_y, phiQ_x, phiQ_y, phi_xy, phi_yx, phiQ_xy, phiQ_yx
    
    def ls_kubo(self, epsilons, Gamma, mfd1):
        phi_x, phi_y, phiQ_x, phiQ_y, phi_xy, phi_yx, phiQ_xy, phiQ_yx = self.transport_functions(epsilons, Gamma)
        l11_x = np.pi * tokovi.integral_omega(phi_x * mfd1, epsilons)
        l12_x = np.pi * tokovi.integral_omega(epsilons * phi_x * mfd1, epsilons)
        l12q_x = np.pi * tokovi.integral_omega(phiQ_x * mfd1, epsilons)

        l11_y = np.pi * tokovi.integral_omega(phi_y * mfd1, epsilons)
        l12_y = np.pi * tokovi.integral_omega(epsilons * phi_y * mfd1, epsilons)
        l12q_y = np.pi * tokovi.integral_omega(phiQ_y * mfd1, epsilons)

        l11_xy = np.pi * tokovi.integral_omega(phi_xy * mfd1, epsilons)
        l12_xy = np.pi * tokovi.integral_omega(epsilons * phi_xy * mfd1, epsilons)
        l12q_xy = np.pi * tokovi.integral_omega(phiQ_xy * mfd1, epsilons)

        l11_yx = np.pi * tokovi.integral_omega(phi_yx * mfd1, epsilons)
        l12_yx = np.pi * tokovi.integral_omega(epsilons * phi_yx * mfd1, epsilons)
        l12q_yx = np.pi * tokovi.integral_omega(phiQ_yx * mfd1, epsilons)

        return l11_x, l12_x, l12q_x, l11_y, l12_y, l12q_y, l11_xy, l12_xy, l12q_xy, l11_yx, l12_yx, l12q_yx
    
    def DC_coefficients(self, eps, Nomega, Gamma, impose_deltas=True, impose_additional=False, add_delta_J2=True,
                        exclude_same_bond=True):
        T = self.Ts[-1]
        epsilon_max = np.sqrt(np.abs(np.arccosh(1/(eps*4*T))) * 2 * T)
        epsilons = np.linspace(-epsilon_max, epsilon_max, Nomega, dtype=np.float64)
        mfd1 = -tokovi.fd_1(epsilons, T)

        self.velocities(impose_deltas=impose_deltas, impose_additional=impose_additional, add_delta_J2=add_delta_J2,
                        exclude_same_bond=exclude_same_bond)

        # Boltzmann coefficients
        K0b_x, K1b_x, K0b_y, K1b_y, K0b_xy, K1b_xy = tokovi.Kn_boltzmann(self.velocity_x, self.velocity_y, self.energije, self.mu, T)
        tau_inv = 1 / (2.0 * Gamma)

        l11x_boltz = K0b_x * tau_inv
        l11y_boltz = K0b_y * tau_inv

        l12x_boltz = K1b_x * tau_inv
        l12y_boltz = K1b_y * tau_inv

        l11xy_boltz = K0b_xy * tau_inv
        l12xy_boltz = K1b_xy * tau_inv

        self.L11x_boltz.append(l11x_boltz)
        self.L12x_boltz.append(l12x_boltz)

        self.L11y_boltz.append(l11y_boltz)
        self.L12y_boltz.append(l12y_boltz)

        self.L11xy_boltz.append(l11xy_boltz)
        self.L12xy_boltz.append(l12xy_boltz)

        # Kubo coefficients
        l11_x, l12_x, l12q_x, l11_y, l12_y, l12q_y, l11_xy, l12_xy, l12q_xy, l11_yx, l12_yx, l12q_yx = self.ls_kubo(epsilons, Gamma, mfd1)
        l11x = l11_x.real
        l12x = l12_x.real
        l12qx = l12q_x.real

        l11y = l11_y.real
        l12y = l12_y.real
        l12qy = l12q_y.real

        l11xy = l11_xy.real
        l12xy = l12_xy.real
        l12qxy = l12q_xy.real

        l11yx = l11_yx.real
        l12yx = l12_yx.real
        l12qyx = l12q_yx.real
    
        self.L11x.append(l11x)
        self.L12x.append(l12x)
        self.L12qx.append(l12qx)

        self.L11y.append(l11y)
        self.L12y.append(l12y)
        self.L12qy.append(l12qy)

        self.L11xy.append(l11xy)
        self.L12xy.append(l12xy)
        self.L12qxy.append(l12qxy)

        self.L11yx.append(l11yx)
        self.L12yx.append(l12yx)
        self.L12qyx.append(l12qyx)

    def DC_bubble_corr(self, nodes, weights, Gamma, omega0, eps, n_workers=None,
                       impose_deltas=True, impose_additional=False, add_delta_J2=True, exclude_same_bond=True,
                       bubble="exact"):
        self.velocities(impose_deltas=impose_deltas, impose_additional=impose_additional, add_delta_J2=add_delta_J2,
                        exclude_same_bond=exclude_same_bond)

        mu_ = self.mu / Gamma
        invt = Gamma / self.Ts[-1]

        rho_tilde_factory = tokovi.make_rho_tilde_factory(self.interaction, self.a, self.b, self.kymesh, self.kxmesh, self.vecs,
                                                          include_hartree2=self.include_hartree2)
        self.factory = rho_tilde_factory
        results_x, results_y, results_xy, results_yx = tokovi.compute_chi(omega0, Gamma, mu_, invt, nodes, weights, self.thetas, self.current_x, self.mat_x, self.current_y, self.mat_y, self.energije, rho_tilde_factory, eps=eps, n_workers=n_workers, verbose=True, bubble=bubble, s_sb=self.s_sb)

        ''' xx '''
        Chi_jj0 = - results_x['chi_jj0'].imag
        dChi_jj  = - results_x['dchi_jj'].imag
        Chi_jj = Chi_jj0 + dChi_jj
        l11x_0 = tokovi.find_DC_limit(omega0, Chi_jj0)
        l11x = tokovi.find_DC_limit(omega0, Chi_jj)

        Chi_jjE0 = - results_x['chi_jjE0'].imag
        dChi_jjE = - results_x['dchi_jjE'].imag
        Chi_jjE = Chi_jjE0 + dChi_jjE
        l12x_0 = tokovi.find_DC_limit(omega0, Chi_jjE0)
        l12x = tokovi.find_DC_limit(omega0, Chi_jjE)

        Chi_jmat0 = - results_x['chi_jmat0'].imag
        dChi_jmat = - results_x['dchi_jmat'].imag
        Chi_jmat = Chi_jmat0 + dChi_jmat
        l12qx_0 = tokovi.find_DC_limit(omega0, Chi_jmat0)
        l12qx = tokovi.find_DC_limit(omega0, Chi_jmat)

        ''' yy '''
        Chi_jj0 = - results_y['chi_jj0'].imag
        dChi_jj  = - results_y['dchi_jj'].imag
        Chi_jj = Chi_jj0 + dChi_jj
        l11y_0 = tokovi.find_DC_limit(omega0, Chi_jj0)
        l11y = tokovi.find_DC_limit(omega0, Chi_jj)

        Chi_jjE0 = - results_y['chi_jjE0'].imag
        dChi_jjE = - results_y['dchi_jjE'].imag
        Chi_jjE = Chi_jjE0 + dChi_jjE
        l12y_0 = tokovi.find_DC_limit(omega0, Chi_jjE0)
        l12y = tokovi.find_DC_limit(omega0, Chi_jjE)

        Chi_jmat0 = - results_y['chi_jmat0'].imag
        dChi_jmat = - results_y['dchi_jmat'].imag
        Chi_jmat = Chi_jmat0 + dChi_jmat
        l12qy_0 = tokovi.find_DC_limit(omega0, Chi_jmat0)
        l12qy = tokovi.find_DC_limit(omega0, Chi_jmat)

        ''' xy '''
        Chi_jj0 = - results_xy['chi_jj0'].imag
        dChi_jj  = - results_xy['dchi_jj'].imag
        Chi_jj = Chi_jj0 + dChi_jj
        l11xy_0 = tokovi.find_DC_limit(omega0, Chi_jj0)
        l11xy = tokovi.find_DC_limit(omega0, Chi_jj)

        Chi_jjE0 = - results_xy['chi_jjE0'].imag
        dChi_jjE = - results_xy['dchi_jjE'].imag
        Chi_jjE = Chi_jjE0 + dChi_jjE
        l12xy_0 = tokovi.find_DC_limit(omega0, Chi_jjE0)
        l12xy = tokovi.find_DC_limit(omega0, Chi_jjE)

        Chi_jmat0 = - results_xy['chi_jmat0'].imag
        dChi_jmat = - results_xy['dchi_jmat'].imag
        Chi_jmat = Chi_jmat0 + dChi_jmat
        l12qxy_0 = tokovi.find_DC_limit(omega0, Chi_jmat0)
        l12qxy = tokovi.find_DC_limit(omega0, Chi_jmat)

        ''' yx '''
        Chi_jj0 = - results_yx['chi_jj0'].imag
        dChi_jj  = - results_yx['dchi_jj'].imag
        Chi_jj = Chi_jj0 + dChi_jj
        l11yx_0 = tokovi.find_DC_limit(omega0, Chi_jj0)
        l11yx = tokovi.find_DC_limit(omega0, Chi_jj)

        Chi_jjE0 = - results_yx['chi_jjE0'].imag
        dChi_jjE = - results_yx['dchi_jjE'].imag
        Chi_jjE = Chi_jjE0 + dChi_jjE
        l12yx_0 = tokovi.find_DC_limit(omega0, Chi_jjE0)
        l12yx = tokovi.find_DC_limit(omega0, Chi_jjE)

        Chi_jmat0 = - results_yx['chi_jmat0'].imag
        dChi_jmat = - results_yx['dchi_jmat'].imag
        Chi_jmat = Chi_jmat0 + dChi_jmat
        l12qyx_0 = tokovi.find_DC_limit(omega0, Chi_jmat0)
        l12qyx = tokovi.find_DC_limit(omega0, Chi_jmat)

        self.L11x_0.append(l11x_0)
        self.L12x_0.append(l12x_0)
        self.L12qx_0.append(l12qx_0)
        self.L11x_corr.append(l11x)
        self.L12x_corr.append(l12x)
        self.L12qx_corr.append(l12qx)

        self.L11y_0.append(l11y_0)
        self.L12y_0.append(l12y_0)
        self.L12qy_0.append(l12qy_0)
        self.L11y_corr.append(l11y)
        self.L12y_corr.append(l12y)
        self.L12qy_corr.append(l12qy)

        self.L11xy_0.append(l11xy_0)
        self.L12xy_0.append(l12xy_0)
        self.L12qxy_0.append(l12qxy_0)
        self.L11xy_corr.append(l11xy)
        self.L12xy_corr.append(l12xy)
        self.L12qxy_corr.append(l12qxy)

        self.L11yx_0.append(l11yx_0)
        self.L12yx_0.append(l12yx_0)
        self.L12qyx_0.append(l12qyx_0)
        self.L11yx_corr.append(l11yx)
        self.L12yx_corr.append(l12yx)
        self.L12qyx_corr.append(l12qyx)

    def optical_responses(self, input_optical, json_file=True, bubble="exact"):
        if json_file:
            with open(input_optical, "r", encoding="utf-8") as f:
                params = json.load(f)
        else:
            params = input_optical
        omega0_low = params['omega0_low']
        omega0_high = params['omega0_high']
        omega0_len = params['omega0_len']
        space = params['space']
        if space == 'log':
            omega0 = np.logspace(omega0_low, omega0_high, omega0_len)
        if space == 'lin':
            omega0 = np.linspace(omega0_low, omega0_high, omega0_len)

        deg = params['deg']
        nodes, weights = roots_legendre(deg)
        n_workers = params['n_workers']
        Gamma = params['Gamma']
        eps = params['eps']

        invt = Gamma / self.Ts[-1]
        mu_ = self.mu / Gamma

        rho_tilde_factory = tokovi.make_rho_tilde_factory(self.interaction, self.a, self.b, self.kymesh, self.kxmesh, self.vecs,
                                                          include_hartree2=self.include_hartree2)

        # mat_x, mat_y and s_sb from the last velocities() call (flags in self.current_flags)
        results_x, results_y, results_xy, results_yx = tokovi.compute_chi(omega0, Gamma, mu_, invt, nodes, weights, self.thetas,
                                                  self.current_x, self.mat_x, self.current_y, self.mat_y,
                                                  self.energije, rho_tilde_factory,
                                                  n_workers=n_workers, eps=eps, bubble=bubble, s_sb=self.s_sb)
        return omega0, results_x, results_y, results_xy, results_yx

    def reset(self):
        self.rho = self.rho0
        self.hartree = helpers.H_hartree(self.rho, self.Nk, self.U, self.V, self.hartree_list)
        self.fock = helpers.H_fock(self.kxmesh, self.Nk, self.rho, self.a, self.V)
        self.mu = self.mu0

    def reset_infty(self):
        self.rho = helpers.Rhoinfty(self.Ny, self.Nx)
        self.hartree = helpers.H_hartree(self.rho, self.Nk, self.U, self.V, self.hartree_list)
        self.fock = helpers.H_fock(self.kxmesh, self.Nk, self.rho, self.a, self.V)
        _, energije, fs, vecs, _, _, _, _ = helpers.Rho_next(self.kxmesh, self.rho, self.hop, self.perturb, self.hartree, self.fock, self.a, self.U, self.V, 0, self.mu, self.Gamma_oc, 50, 0.5, 1e-10, eps0=0.0, N_epsilon=5, hartree_list=self.hartree_list)
        self.energije = energije
        self.fs = fs
        self.vecs = vecs

    def save_data(self):
        data = {'rho' : self.rho,
                'energije' : self.energije,
                'fs' : self.fs,
                'vecs' : self.vecs,
                'fock' : self.fock,
                'hartree' : self.hartree,
                'mu' : self.mu,
                'phi' : self.phi,
                **self.hartree_settings()
                }
        return data
    
    # remember state with n=2 at some temperature
    def remember_T(self) -> None:
        self.mu_T = self.mu
        self.rho_T = self.rho
        self.energije_T = self.energije
        self.vecs_T = self.vecs

    # go back to state with n=2 at some temperature
    def revisit_T(self) -> None:
        self.mu = self.mu_T
        self.rho = self.rho_T
        self.hartree = helpers.H_hartree(self.rho, self.Nk, self.U, self.V, self.hartree_list)
        self.fock = helpers.H_fock(self.kxmesh, self.Nk, self.rho, self.a, self.V)
        self.energije = self.energije_T
        self.vecs = self.vecs_T

    def newOccupation(self, n_target, Dmu, steps, epsilon, maxiter, mix=0.5):
        n0 = helpers.Occupation(self.rho)
        Dmu = Dmu*np.sign(n_target - n0)
        dmu = Dmu / steps
        rho = self.rho
        hartree = self.hartree
        fock = self.fock
        mu = self.mu
        for i in range(steps):
            rho_new, energije_new, _, vecs_new, fock_new, hartree_new, err, n = helpers.Rho_next(self.kxmesh, rho, self.hop, self.perturb, hartree, fock, self.a, self.U, self.V, self.T, mu + i*dmu, self.Gamma_oc, maxiter, mix, epsilon, 0.0, 5, hartree_list=self.hartree_list)
            if np.sign(n_target - n0) * np.sign(n - n_target) == +1:
                break
            print(n, flush=True)
        mu = mu + i*dmu
        self.rho = rho_new
        self.energije = energije_new
        self.vecs = vecs_new
        self.hartree = hartree_new
        self.fock = fock_new
        self.mu = mu
        return n, mu, err

    def converge_newOccupation(self, n_target, Dmu, steps, epsilon, maxiter, n_pass, mix=0.5):
        """
        1. Adiabatically walk from current n (~2) toward n_target using fixed Dmu steps
        2. Once close enough, refine with bisection
        """

        n_current = helpers.Occupation(self.rho)
        print(f"Starting occupation: n={n_current:.6f}, target: n_target={n_target:.6f}", flush=True)

        # ---- Phase 1: Adiabatic walk ----
        # keep stepping with Dmu until we overshoot or get close
        step_count = 0

        err = 0.0
        while np.abs(n_current - n_target) > n_pass:
            mu_before = self.mu

            n_new, _, err = self.newOccupation(n_target, Dmu, steps, epsilon, maxiter, mix)
            step_count += 1
            print(f"Walk step {step_count}: n={n_new:.6f}, mu={self.mu:.6f}", flush=True)

            # check if we overshot
            if np.sign(n_new - n_target) != np.sign(n_current - n_target):
                print("Overshot! Entering bisection...", flush=True)
                mu_lo = min(mu_before, self.mu)
                mu_hi = max(mu_before, self.mu)
                break

            n_current = n_new

            if np.abs(n_current - n_target) < n_pass:
                print(f"Converged during walk: n={n_current:.6f}", flush=True)
                return n_current, self.mu, err

        else:
            # exited while loop without overshoot — already converged
            return n_current, self.mu, err

        # ---- Phase 2: Bisection refinement ----
        for i in range(50):
            mu_mid = (mu_lo + mu_hi) / 2.0

            self.mu = mu_mid

            n_mid, _, err = self.newOccupation(n_target, 0.0, 1, epsilon, maxiter, mix)

            print(f"Bisect {i+1}: mu={mu_mid:.6f}, n={n_mid:.6f}, |dn|={abs(n_mid - n_target):.2e}", flush=True)

            if np.abs(n_mid - n_target) < n_pass:
                print(f"Converged in {i+1} bisection steps.", flush=True)
                return n_mid, mu_mid, err

            if n_mid < n_target:
                mu_lo = mu_mid
            else:
                mu_hi = mu_mid

        print("Warning: bisection did not fully converge.", flush=True)
        return n_mid, mu_mid, err

    def Lmatrix(self, x, y, xy, yx):
        return np.stack(
            (
                np.stack((x, xy), axis=-1),
                np.stack((yx, y), axis=-1),
            ),
            axis=-2,
        )

    def Seebeck_matrix(self, l11x, l12x, Ts):
        return tokovi.Seebeck_matrix(l11x, l12x, Ts)

    def Seebeck_naive(self, l11x, l12x, Ts):
        return tokovi.Seebeck_naive(l11x, l12x, Ts)

    def collect_data(self):
        data = {'rho' : self.rho,
                'T' : self.T,
                'vecs' : self.vecs,
                'mu' : self.mu,
                'energije' : self.energije,
                'hartree' : self.hartree,
                'fock' : self.fock,
                'fs' : self.fs,
                'Gamma_tr' : self.Gamma_tr,
                'Gamma_oc' : self.Gamma_oc,
                **self.hartree_settings()
                }
        return data

    def hartree_settings(self):
        ''' Hartree mode of this run; 'hartree_shift' is needed to reuse a state of an include_hartree=False,
            static_hartree=True run (pass it as hartree_shift=...) '''
        return {'include_hartree': self.include_hartree,
                'include_hartree2': self.include_hartree2,
                'static_hartree': self.static_hartree,
                'hartree_shift': self.hartree_shift}

    def collect_results(self):

        self.L11_boltz = self.Lmatrix(self.L11x_boltz, self.L11y_boltz, self.L11xy_boltz, self.L11xy_boltz)
        self.L12_boltz = self.Lmatrix(self.L12x_boltz, self.L12y_boltz, self.L12xy_boltz, self.L12xy_boltz)

        self.L11_kubo = self.Lmatrix(self.L11x, self.L11y, self.L11xy, self.L11yx)
        self.L12_kubo = self.Lmatrix(self.L12x, self.L12y, self.L12xy, self.L12yx)
        self.L12q_kubo = self.Lmatrix(self.L12qx, self.L12qy, self.L12qxy, self.L12qyx)

        self.L11_kubo_0 = self.Lmatrix(self.L11x_0, self.L11y_0, self.L11xy_0, self.L11yx_0)
        self.L12_kubo_0 = self.Lmatrix(self.L12x_0, self.L12y_0, self.L12xy_0, self.L12yx_0)
        self.L12q_kubo_0 = self.Lmatrix(self.L12qx_0, self.L12qy_0, self.L12qxy_0, self.L12qyx_0)

        self.L11_kubo_corr = self.Lmatrix(self.L11x_corr, self.L11y_corr, self.L11xy_corr, self.L11yx_corr)
        self.L12_kubo_corr = self.Lmatrix(self.L12x_corr, self.L12y_corr, self.L12xy_corr, self.L12yx_corr)
        self.L12q_kubo_corr = self.Lmatrix(self.L12qx_corr, self.L12qy_corr, self.L12qxy_corr, self.L12qyx_corr)

        results = {
            "phis": self.phis,
            "mus": self.mus,
            "transport_gaps": self.transport_gaps,
            "optical_gaps": self.optical_gaps,
            "errors": self.errors,
            "occupations": self.occupations,

            "Ts": self.Ts,
            **self.hartree_settings(),
            **({f"flag_{k}": v for k, v in self.current_flags.items()} if hasattr(self, "current_flags") else {}),

            "L11_boltz" : self.L11_boltz,
            "L12_boltz" : self.L12_boltz,

            "L11_kubo" : self.L11_kubo,
            "L12_kubo" : self.L12_kubo,
            "L12q_kubo" : self.L12q_kubo,
            "L11_kubo_0" : self.L11_kubo_0,
            "L12_kubo_0" : self.L12_kubo_0,
            "L12q_kubo_0" : self.L12q_kubo_0,
            "L11_kubo_corr" : self.L11_kubo_corr,
            "L12_kubo_corr" : self.L12_kubo_corr,
            "L12q_kubo_corr" : self.L12q_kubo_corr,

            }
        
        return results
