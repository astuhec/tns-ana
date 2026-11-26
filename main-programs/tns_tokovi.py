import numpy as np
import os, sys
from numba import njit, prange
import warnings
import scipy.linalg as LA
from scipy.special import psi as _psi
from numba.core.errors import NumbaPerformanceWarning
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import threading
from tqdm import tqdm

os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import tns_helpers as helpers

warnings.simplefilter('ignore', category=NumbaPerformanceWarning)
n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))

def hermitize_operator(operator):
    """Return 0.5 * (A + A^dagger) over the two orbital axes."""
    operator = np.asarray(operator, dtype=np.complex128)
    return 0.5 * (operator + np.swapaxes(operator.conj(), -4, -3))

def kinetic(file="parametri-kinetic.txt", extend=None, faktor=1.0):
    seznam = []
    with open(file, 'r') as f:
        for line in f:
            [x, y, orb1, orb2, t] = list(map(float, line.split()))
            if orb1 != orb2: t = faktor * t
            seznam.append([x, y, orb1, orb2, t])
            if extend == True:
                if orb1 != orb2:
                    seznam.append([-x, -y, orb2, orb1, t])
    return np.array(seznam)

def interaction(file = "parametri-interaction.txt"):
    seznam = []
    with open(file, 'r') as f:
        for line in f:
            [x, y, orb1, orb2] = list(map(float, line.split()))
            seznam.append([x, y, orb1, orb2])
            if orb1 != orb2:
                seznam.append([-x, -y, orb2, orb1])
    return np.array(seznam)

def positions(a, b, b2):
    return np.array([[0.,0.],
                     [-a/4, b/2 - b2],
                    [-a/4,b2],
                    [a/4,-b2],
                    [a/4, -b/2 + b2],
                    [a/4,b/4],
                    [-a/4, -b/4]])
#xcor_[0]=1.752/a_;xcor_[1]=1.752/a_;xcor_[2]=3.5035/a_;xcor_[3]=3.5035/a_;xcor_[4]=3.5035/a_;xcor_[5]=1.752/a_
#ycor_[0]=13.86/c_;ycor_[1]=9.807/c_;ycor_[2]=5.982/c_;ycor_[3]=1.927/c_;ycor_[4]=11.92/c_;ycor_[5]=3.94/c_

''' matrix for number density operator '''
def j_tok(Kymesh, Kxmesh, a, b, b2, file, pos=None):
    
    if pos == None:
        pos = positions(a, b, b2)
    elif pos==0:
        pos = []
        for i in range(7):
            pos.append([0.0,0.0])
        pos = np.array(pos)

    Ny, Nx = Kymesh.shape
    jx = np.zeros((6, 6, Ny, Nx), dtype=np.complex128)
    jy = np.copy(jx)

    for line in file:
        x, y, orb1, orb2, t = line
        x, y, orb1, orb2, t = float(x), float(y), int(orb1), int(orb2), float(t)
        if orb1 == orb2 and (x,y) == (0,0): pass # this is onsite energy, does not contribute to j
        else:
            osnova = 1j * t * np.exp(-1j * (Kxmesh * x * a + Kymesh * y * b))
            lega = pos[orb2] - pos[orb1] - np.array([x*a, y*b])
            ad_x = osnova * lega[0]
            ad_y = osnova * lega[1]

            jx[orb1 - 1, orb2 - 1] += ad_x
            if orb1 != orb2:
                jx[orb2 - 1, orb1 - 1] += ad_x.conjugate() 
            jy[orb1 - 1, orb2 - 1] += ad_y
            if orb1 != orb2:
                jy[orb2 - 1, orb1 - 1] += ad_y.conjugate()
    jmatrix = np.zeros((2,6,6,Ny,Nx), dtype=np.complex128)
    jmatrix[0] = jx
    jmatrix[1] = jy
    return hermitize_operator(jmatrix)

''' def j_Fock(rho, Kymesh, Kxmesh, a, b, b2, V):
    pos = positions(a, b, b2)
    Ny, Nx = Kymesh.shape
    Nk = Ny * Nx
    tok = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)

    deltas = [np.array([0., 0.]), np.array([-a, 0.])]
    for delta in deltas:
        for orb in [1,2]:
            lega = pos[orb] - pos[5] - delta
            t = -V * np.sum(rho[orb-1,4] * np.exp(-1j*(Kxmesh*delta[0] + Kymesh*delta[1]))) / Nk
            osnova = 1j * t * np.exp(-1j*(Kxmesh*delta[0] + Kymesh*delta[1]))
            for nu in range(2):
                tok[nu,4,orb-1] += osnova * lega[nu]
                tok[nu,orb-1,4] += (osnova * lega[nu]).conjugate()
    deltas = [np.array([0., 0.]), np.array([a, 0.])]
    for delta in deltas:
        for orb in [3,4]:
            lega = pos[orb] - pos[6] - delta
            t = -V * np.sum(rho[orb-1,5] * np.exp(-1j*(Kxmesh*delta[0] + Kymesh*delta[1]))) / Nk
            osnova = 1j * t * np.exp(-1j*(Kxmesh*delta[0] + Kymesh*delta[1]))
            for nu in range(2):
                tok[nu,5,orb-1] += osnova * lega[nu]
                tok[nu,orb-1,5] += (osnova * lega[nu]).conjugate()
    return tok '''

# HF stands for Hellmann-Feynmann
def velocity_HF(Kymesh, Kxmesh, a, b, file):
    Ny, Nx = Kymesh.shape
    dH_dk = np.zeros((2, 6, 6, Ny, Nx), dtype='complex')
    for line in file:
        [x, y, orb1, orb2, t] = line
        orb1, orb2 = int(orb1), int(orb2)
        ad = -1j * t * np.exp(-1j*(Kxmesh * x * a + Kymesh * y * b))
        position_x = x * a
        position_y = y * b
        dH_dk[0, orb1 - 1, orb2 - 1] += position_x * ad
        dH_dk[1, orb1 - 1, orb2 - 1] += position_y * ad
        if orb1 != orb2:
            dH_dk[0, orb2 - 1, orb1 - 1] += position_x * ad.conjugate()
            dH_dk[1, orb2 - 1, orb1 - 1] += position_y * ad.conjugate()
    return hermitize_operator(dH_dk)

def fock_sum(rho_r, Kxmesh, delta_x):
    fock = np.sum(rho_r * np.exp(-1j * Kxmesh * delta_x)).real
    return fock

def velocity_fock_HF(rho, Kymesh, Kxmesh, a, V):
    Ny, Nx = Kymesh.shape
    Nk = Ny*Nx

    fock_velocity = np.zeros(rho.shape, dtype='complex')

    deltas = [0., a]
    for delta in deltas:
        fock_velocity[4,0] += -V * fock_sum(rho[4,0], Kxmesh, delta) * np.exp(1j * Kxmesh * delta) / Nk * 1j * delta
        fock_velocity[4,1] += -V * fock_sum(rho[4,1], Kxmesh, delta) * np.exp(1j * Kxmesh * delta) / Nk * 1j * delta
    fock_velocity[0,4] = fock_velocity[4,0].conjugate()
    fock_velocity[1,4] = fock_velocity[4,1].conjugate()

    deltas = [0., -a]
    for delta in deltas:
        fock_velocity[5,2] += -V * fock_sum(rho[5,2], Kxmesh, delta) * np.exp(1j * Kxmesh * delta) / Nk * 1j * delta
        fock_velocity[5,3] += -V * fock_sum(rho[5,3], Kxmesh, delta) * np.exp(1j * Kxmesh * delta) / Nk * 1j * delta
    fock_velocity[2,5] = fock_velocity[5,2].conjugate()
    fock_velocity[3,5] = fock_velocity[5,3].conjugate()

    return hermitize_operator(fock_velocity)

@njit
def expit_stable(x):
    if x >= 0:
        # large positive x: exp(-x) is small, safe
        z = np.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        # large negative x: exp(x) is small, safe
        z = np.exp(x)
        return z / (1.0 + z)
@njit
def expit_prime_stable(x):
    s = 1/ (1 + np.exp(-x))
    return s * (1.0 - s)

@njit
def fd_1(omega, T): return -1/(4*T)/np.cosh(omega/(2*T))**2

''' approximation for Dirac delta function '''
def delta_approximation(x, width, shape='Gaussian'):
    if shape == 'Gaussian':
        return 1/(2*np.pi*width**2)**0.5 * np.exp(-x**2/(2*width**2))
    elif shape == 'Lorentzian':
        return 1/np.pi * width / (x**2 + width**2)
    
@njit(parallel=False, cache=True)
def phi_boltzmann(Kymesh, Kxmesh, velocity_x, velocity_y, energije, omegas, mu, faktor=1., shape='Gaussian'):
    Ny, Nx = Kymesh.shape
    Nk = Ny*Nx
    dKy = Kymesh[:,0][1] - Kymesh[:,0][0]
    dKx = Kxmesh[0][1] - Kxmesh[0][0]

    domega = omegas[1] - omegas[0]
    transportna_x = np.zeros(omegas.shape[0])
    transportna_y = np.zeros(omegas.shape[0])

    v_max_x = np.max(np.abs(velocity_x))
    v_max_y = np.max(np.abs(velocity_y))

    sigma_x = np.sqrt(v_max_x * domega * dKx) * faktor
    sigma_y = np.sqrt(v_max_y * domega * dKy) * faktor

    for m in range(Ny):
        for n in [0,Nx//2]:
            for orb in prange(6):
                transportna_x += delta_approximation(omegas - energije[orb,m,n] + mu, sigma_x, shape) * velocity_x[orb,m,n]**2
                transportna_y += delta_approximation(omegas - energije[orb,m,n] + mu, sigma_y, shape) * velocity_y[orb,m,n]**2

    for m in prange(Ny):
        for n in range(1,Nx//2):
                for orb in range(6):
                    transportna_x += 2 * delta_approximation(omegas - energije[orb,m,n] + mu, sigma_x, shape) * velocity_x[orb,m,n]**2
                    transportna_y += 2 * delta_approximation(omegas - energije[orb,m,n] + mu, sigma_y, shape) * velocity_y[orb,m,n]**2
    
    return transportna_x * 2 / Nk, transportna_y * 2 / Nk # factor 2 for spin

def kahan_sum(vals):
    total = 0.0
    c = 0.0
    for x in vals:
        y = x - c
        t = total + y
        c = (t - total) - y
        total = t
    return total

def Kn_boltzmann(velocity_x, velocity_y, energije, mu, T):
    Norb, Ny, Nx = energije.shape
    Nk = Ny*Nx
    
    fd1 = -np.zeros((Norb, Ny, Nx//2+1))
    for orb in range(Norb):
        fd1[orb,:,:] = -fd_1(energije[orb,:,:Nx//2+1] - mu, T)

    K0_x = []
    K0_y = []
    K1_x = []
    K1_y = []

    K0_xy = []
    K1_xy = []

    for orb in range(6):
        velx = velocity_x[orb]
        vely = velocity_y[orb]
        en = energije[orb] - mu
        fd1_ = fd1[orb]
        for m in range(Ny):
            for n in range(Nx//2+1):

                if n in [0,Nx//2]: multiply = 1
                else: multiply = 2

                K0_x.append( multiply * fd1_[m,n] * velx[m,n]**2 )
                K0_y.append( multiply * fd1_[m,n] * vely[m,n]**2 )

                K1_x.append( multiply * en[m,n] * fd1_[m,n] * velx[m,n]**2 )
                K1_y.append( multiply * en[m,n] * fd1_[m,n] * vely[m,n]**2 )

                K0_xy.append( multiply * fd1_[m,n] * velx[m,n] * vely[m,n])
                K1_xy.append( multiply * en[m,n] * fd1_[m,n] * velx[m,n] * vely[m,n])

    K0_x = kahan_sum(K0_x) * 2.0 / Nk # factor 2 for spin
    K0_y = kahan_sum(K0_y) * 2.0 / Nk
    K1_x = kahan_sum(K1_x) * 2.0 / Nk
    K1_y = kahan_sum(K1_y) * 2.0 / Nk
    K0_xy = kahan_sum(K0_xy) * 2.0 / Nk
    K1_xy = kahan_sum(K1_xy) * 2.0 / Nk
    return K0_x, K1_x, K0_y, K1_y, K0_xy, K1_xy

@njit
def spektralna_orb(omegas, mu, energije_k, Gamma):
    N_orb = len(energije_k)
    A = np.zeros((len(omegas), N_orb))
    for orb in range(N_orb):
        A[:,orb] = 1/np.pi * Gamma / ( (omegas - (energije_k[orb] - mu))**2 + Gamma**2 )
    return A

@njit(parallel=True, cache=True)
def phi_Kubo(mat1, mat2, epsilons, energije, Gamma, mu):
    Norb, Ny, Nx = energije.shape
    Nk = Ny*Nx
    Nw = len(epsilons)

    phi_temporary = np.zeros((Ny, Nw))

    for m in prange(Ny):
        phi_local = np.zeros(Nw)

        for n in range(Nx//2+1):

            if n in (0,Nx//2):
                multiply = 1
            else:
                multiply = 2
            A = spektralna_orb(epsilons, mu, energije[:,m,n], Gamma)
            for a in range(Norb):
                for b in range(Norb):
                    phi_local += multiply * (mat1[a,b,m,n] * A[:,b] * mat2[b,a,m,n] * A[:,a]).real
        phi_temporary[m,:] = phi_local

    phi = np.sum(phi_temporary, axis=0)
    return 2.0 * phi / Nk # factor 2 for spin

def input_data(Kymesh, Kxmesh, a, b, pos, kinetic, interaction):
    Ny, Nx = Kxmesh.shape
    geom = dict()
    geom["kinetic"] = kinetic
    geom["interaction"] = interaction
    geom["pos"] = pos

    phases_kin = np.zeros((len(kinetic), Ny, Nx), dtype=np.complex128)
    for l, line in enumerate(kinetic):
        x, y, orb1, orb2, t = line
        x, y = float(x), float(y)
        phases_kin[l] = np.exp(-1j*(Kxmesh * x * a + Kymesh * y * b) )
    phases_int = np.zeros((len(interaction), Ny, Nx), dtype=np.complex128)
    for l, line in enumerate(interaction):
        x, y, orb1, orb2 = line
        x, y = float(x), float(y)
        phases_int[l] = np.exp(-1j*(Kxmesh * x * a + Kymesh * y * b) )
    phases = {"kin" : phases_kin,
              "int" : phases_int}
    return geom, phases

def G_ffts(phases, Ny, Nx):
    L = len(phases["kin"])
    M = len(phases["int"])
    g_ffts_M4a1 = np.zeros((L, M, Ny, Nx), dtype=np.complex128)
    g_ffts_M4a2 = np.copy(g_ffts_M4a1)
    g_ffts_M4b1 = np.copy(g_ffts_M4a1)
    g_ffts_M4b2 = np.copy(g_ffts_M4a1)

    for l in range(L):
        for m in range(M):
            g = np.conj(phases["kin"][l]) * phases["int"][m]
            g_ffts_M4a1[l, m] = np.fft.fft2(np.fft.ifftshift(g))

            g = phases["kin"][l] * np.conj(phases["int"][m])
            g_ffts_M4b1[l, m] = np.fft.fft2(np.fft.ifftshift(g))

            g = phases["int"][m]
            g_ffts_M4a2[l, m] = np.fft.fft2(np.fft.ifftshift(g))

            g = np.conj(phases["int"][m])
            g_ffts_M4b2[l, m] = np.fft.fft2(np.fft.ifftshift(g))
    return g_ffts_M4a1, g_ffts_M4a2, g_ffts_M4b1, g_ffts_M4b2

def compute_g_fft_single(phases, l, m, variant):
    """
    Compute a single (Ny,Nx) g_fft for given l,m and variant in
    ['M4a1', 'M4a2', 'M4b1', 'M4b2'].
    No large array stored.
    """
    if variant == 'M4a1':
        g = np.conj(phases["kin"][l]) * phases["int"][m]
    elif variant == 'M4b1':
        g = phases["kin"][l] * np.conj(phases["int"][m])
    elif variant == 'M4a2':
        g = phases["int"][m]
    elif variant == 'M4b2':
        g = np.conj(phases["int"][m])
    return np.fft.fft2(np.fft.ifftshift(g))

def Jelements(kx,ky,qx,qy, geom, a, b, U, V, Nk):
    mat_x = np.zeros((6, 6, 6), dtype=np.complex128)
    mat_y = np.zeros((6, 6, 6), dtype=np.complex128)
    pos = geom["pos"]
    for l, (x, y, orb1, orb2, t) in enumerate(geom["kinetic"]):
        orb1, orb2 = int(orb1), int(orb2)
        
        for m, (x_, y_, orb1_, orb2_) in enumerate(geom["interaction"]):
            orb1_, orb2_ = int(orb1_), int(orb2_)
            if orb1_ == orb2_: Vparm = U
            else: Vparm = V

            if orb2==orb2_:
                lega = pos[orb2] - pos[orb1_] - np.array([x_*a, y_*b])
                predf=-1j/(2.0*Nk) * t * np.exp(-1j*(kx*x*a + ky*y*b - qx*x_*a - qy*y_*b)) * Vparm * np.exp(-1j*(qx*x*a + qy*y*b))
                mat_x[orb1-1,orb1_-1,orb2-1] += predf * lega[0]
                mat_y[orb1-1,orb1_-1,orb2-1] += predf * lega[1]
            if orb1==orb2_:
                lega = pos[orb1] - pos[orb1_] - np.array([x_*a, y_*b])
                predf=1j/(2.0*Nk) * t * np.exp(-1j*(kx*x*a + ky*y*b - qx*x_*a - qy*y_*b)) * Vparm
                mat_x[orb1-1,orb1_-1,orb2-1] += predf * lega[0]
                mat_y[orb1-1,orb1_-1,orb2-1] += predf * lega[1]
    return mat_x, mat_y

''' correction Delta J_2 to the interaction energy current from subtracting <n> in H_int and P_int,
    n_i n_j -> (n_i - <n_i>)(n_j - <n_j>)  (derivation: takarada/latex/tekst.tex). Per spin, 6x6:

        Delta J_2 = sum i t_ab(d) [ 1/2 (h_a + h_b) rho_ab(d) - 1/2 (P_a - P_b) ] c^dag_{a,R+d} c_{b,R}

        h_a = Hartree shift of orbital a, exactly as in helpers.H_hartree:
              U <n_a>            from Hubbard (opposite spin only),
              2 V <n_b> per bond from the nonlocal V (both spins of the partner),
        P_a = sum over V-bonds of 2 V <n_b> rho_ab(bond)   (Hubbard: same site, no contribution),
        rho_ab(d) = (x a, y b) + r_a - r_b,   <n_a> = per-spin density = sum_k rho[a,a] / Nk.

    In the language of takarada/tekst.tex: mu_a = h_a / 2 and p_a = P_a / 2.

    Factor 1/2: not needed on top of this. H_int = U sum n_up n_dn + V sum_bonds n_i n_j has
    W_ij = U (opposite spins, same orbital) or V (all spin pairs of a bond); its Hartree shift is
    h_i = sum_j W_ij <n_j>, which is the h above. The 0.5 in compute_all_mf_matrices only undoes
    the double listing of each V-bond in `interaction`; here every bond is counted once per end.

    Inputs as in the rest of this module: `kinetic` is the NON-extended list (tns_module: self.kinetic,
    as for j_tok; off-diagonal hoppings listed once, h.c. added here), `interaction` from
    interaction() (each V-bond in both orderings; orb1 == orb2 entries are the Hubbard U), pos from
    positions() (1-based orbital index), rho of shape (6, 6, Ny, Nx).

    Same-bond pairs (exclude_same_bond=True): a hopping line (x,y,a,b) together with the V-line on the same
    bond, (x,y,a,b) or (-x,-y,b,a) (here: the Ta-Ni hybridizations on the eight V bonds). Of V n_a n_b only
    the part where the partner has the same spin as the hopping electron is Pauli-forbidden,
    [c^dag_{a s} c_{b s}, n_{a s} n_{b s}] = 0. In J2 (compute_all_mf_matrices) this same-spin part gives
    four contractions, the same-spin halves of the Hartree terms M3, M6 and the exchange terms M4a, M4b,
    which cancel together. The opposite-spin half is a genuine Hartree term. exclude_same_bond=True
    subtracts only the opposite-spin Hartree term for these pairs: V <n_b> instead of 2 V <n_b> in h and P.
    Then dJ2 = -mat1 of compute_all_mf_matrices(impose_deltas=True) pair by pair, and dJ2 + dJ2_nonlocI is
    unchanged (X_int = X_kin for these pairs). The same-spin Hartree half that is then not subtracted,
    Delta J2^S = dJ2(exclude_same_bond=False) - dJ2(exclude_same_bond=True) = - sum_nu Theta_nu s_nu rho_nu,
    is the partner of the same-bond constant s in the SB vertex (same_bond_constant): bookkeeping B
    (exclude_same_bond=True, s subtracted) and A (False, s = 0) give the same total, but only B gives
    separate pieces that vanish at the PH point. See takarada/latex/tekst.tex, same-bond.tex (spinless
    case: there the whole same-bond Hartree term is Pauli-forbidden).

    Returns (dJ2, dJ2_nonlocI), each (2, 6, 6, Ny, Nx) with components x, y:
      dJ2         : part with interaction bond vectors (P terms) = -mat1 of compute_all_mf_matrices
                    with impose_additional=False (same rho and the same impose_deltas as exclude_same_bond).
      dJ2_nonlocI : part with kinetic bond vectors (Hartree h terms). compute_all_mf_matrices has no
                    counterpart of this part (in takarada it pairs with M_nonlocI); the SB term contains it.
    Their sum is the full Delta J_2. '''
def delta_J2_tok(kinetic, interaction, pos, Kxmesh, Kymesh, rho, U, V, a, b, exclude_same_bond=True):
    Ny, Nx = Kxmesh.shape
    Nk = Ny * Nx
    n = np.array([np.sum(rho[i, i]).real for i in range(6)]) / Nk     # per spin

    h = np.zeros(7)            # 1-based orbital index, like pos
    P = np.zeros((7, 2))
    for x, y, orb1, orb2 in interaction:
        orb1, orb2 = int(orb1), int(orb2)
        if orb1 == orb2:
            assert x == 0 and y == 0, "orb1 == orb2 entries are treated as on-site Hubbard U"
            h[orb1] += U * n[orb1 - 1]
        else:
            bond = np.array([x * a, y * b]) + pos[orb1] - pos[orb2]
            h[orb1] += 2.0 * V * n[orb2 - 1]
            P[orb1] += 2.0 * V * n[orb2 - 1] * bond

    dJ2 = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)
    dJ2_nonlocI = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)
    for x, y, orb1, orb2, t in kinetic:
        orb1, orb2 = int(orb1), int(orb2)
        if orb1 == orb2 and x == 0 and y == 0:
            continue                                  # onsite energy: zero bond, no contribution
        h_l, P_l = h, P
        if exclude_same_bond:
            # remove the same-spin (Pauli-forbidden) half of the V-lines on this hopping bond
            h_l, P_l = h.copy(), P.copy()
            for x_, y_, orb1_, orb2_ in interaction:
                orb1_, orb2_ = int(orb1_), int(orb2_)
                if orb1_ == orb2_:
                    continue
                if (orb1_ == orb1 and orb2_ == orb2 and x_ == x and y_ == y) or \
                   (orb1_ == orb2 and orb2_ == orb1 and x_ == -x and y_ == -y):
                    bond = np.array([x_ * a, y_ * b]) + pos[orb1_] - pos[orb2_]
                    h_l[orb1_] -= V * n[orb2_ - 1]
                    P_l[orb1_] -= V * n[orb2_ - 1] * bond
        phase = np.exp(-1j * (Kxmesh * x * a + Kymesh * y * b))
        lega_kin = np.array([x * a, y * b]) + pos[orb1] - pos[orb2]
        for nu in range(2):
            loc = 1j * t * 0.5 * (P_l[orb2, nu] - P_l[orb1, nu]) * phase
            nonloc = 1j * t * 0.5 * (h_l[orb1] + h_l[orb2]) * lega_kin[nu] * phase
            dJ2[nu, orb1 - 1, orb2 - 1] += loc
            dJ2_nonlocI[nu, orb1 - 1, orb2 - 1] += nonloc
            if orb1 != orb2:
                dJ2[nu, orb2 - 1, orb1 - 1] += loc.conj()
                dJ2_nonlocI[nu, orb2 - 1, orb1 - 1] += nonloc.conj()
    return hermitize_operator(dJ2), hermitize_operator(dJ2_nonlocI)


''' Mean-field interaction-current matrices (interaction-bond vector piece only), returned as
    0.5*M3, 0.5*M6, -0.5*M4a, -0.5*M4b.
    impose_deltas=True imposes the Pauli principle explicitly on same-bond pairs (hopping line (x,y,a,b)
    with the V-line (x,y,a,b) or (-x,-y,b,a)): the part of V n_a n_b with the partner in the same spin as the
    hopping electron does not change under the hop, [c^dag_{a s} c_{b s}, n_{a s} n_{b s}] = 0. So for these
    pairs M3 and M6 keep only the opposite-spin partner (V instead of 2V) and M4a, M4b (same spin only)
    are dropped. The dropped terms cancel each other exactly, so the sum is the same as with
    impose_deltas=False. The Hubbard lines (orb1_ == orb2_) are not affected: U n_up n_dn has no same-spin
    part (and has zero bond vector here).
    impose_additional=True is the older ad hoc variant (drops all of M3 and some M4 terms); do not
    combine it with delta_J2_tok. '''
def compute_all_mf_matrices(Kymesh, rho, geom, phases, a, b, U, V, impose_additional=False, impose_deltas=True):
    # note: g_ffts argument is GONE, computed on the fly instead
    Ny, Nx = Kymesh.shape
    Nk = Ny * Nx
    lege = geom["pos"]

    M3  = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)
    M6  = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)
    M4a = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)
    M4b = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)

    ns = np.array([np.sum(rho[i, i]).real for i in range(6)])

    rho_fft_cache  = {}   # key -> (Ny,Nx) fft array
    #g_fft_cache    = {}   # (l, m, variant) -> (Ny,Nx) fft array
    # peak memory for g_fft_cache: at most 4*L*(Ny*Nx) if all l,m visited
    # but realistically fills to 4*L*M*(Ny*Nx) only after full loop —
    # if that is still too much, set a max cache size (see below)

    # If each (l,m) is visited only once, caching buys nothing — just compute directly:
    def get_g_fft(l, m, variant):
        return compute_g_fft_single(phases, l, m, variant)

    def get_rho_fft(i, j):
        key = (i, j)
        if key not in rho_fft_cache:
            rho_fft_cache[key] = np.fft.fft2(np.fft.ifftshift(rho[i, j]))
        return rho_fft_cache[key]

    for l, (x, y, orb1, orb2, t) in enumerate(geom["kinetic"]):
        orb1, orb2 = int(orb1), int(orb2)
        phase_k = phases["kin"][l]
        fk = t * phase_k / Nk

        for m, (x_, y_, orb1_, orb2_) in enumerate(geom["interaction"]):
            orb1_, orb2_ = int(orb1_), int(orb2_)

            if orb2 == orb2_:
                # same-bond pair: V-line (x,y,a,b) on the hopping bond (x,y,a,b)
                same = impose_deltas and orb1_ != orb2_ and orb1_ == orb1 and x_ == x and y_ == y
                lega = lege[orb2] - lege[orb1_] - np.array([x_*a, y_*b])
                if orb1_ == orb2_: V_ = U
                elif same: V_ = V          # Pauli: only the opposite-spin partner
                else: V_ = 2. * V

                for nu in range(2):
                    M3[nu, orb1-1, orb2-1] += -1j * t * V_ * lega[nu] * phase_k * ns[orb1_-1] / Nk

                suma = np.sum(rho[orb2-1, orb1-1] * phase_k)
                for nu in range(2):
                    M6[nu, orb1_-1, orb1_-1] += -1j * t * V_ * lega[nu] * suma / Nk

                # M4a and M4b are terms from <c_sigma^dag c_{sigma'}>, this gives delta_{sigma,sigma'}, so no extra factor of 2
                if orb1_ == orb2_: V_ = U
                else: V_ = V

                rho_fft = get_rho_fft(orb1_-1, orb1-1)
                if same or (impose_additional and orb1==orb1_ and x==x_ and x==0.0 and y==y_ and y==0.0):
                    faktor=0.0
                else:
                    faktor=1.0
                for nu in range(2):
                    g_fft = -1j * V_ * lega[nu] * get_g_fft(l, m, 'M4a1')
                    gh = np.fft.fftshift(np.fft.ifft2(g_fft * rho_fft))
                    M4a[nu, orb1_-1, orb2-1] += fk * gh * faktor

                h_fft = np.fft.fft2(np.fft.ifftshift(fk * rho[orb2-1, orb1_-1]))
                if same or (impose_additional and orb1_==orb2 and x_==0.0 and x==0.0 and y_==0.0 and y==0.0):
                    faktor=0.0
                else:
                    faktor=1.0
                for nu in range(2):
                    g_fft = -1j * V_ * lega[nu] * get_g_fft(l, m, 'M4b1')
                    gh = np.fft.fftshift(np.fft.ifft2(g_fft * h_fft))
                    M4b[nu, orb1-1, orb1_-1] += gh * faktor

            if orb1 == orb2_:
                # same-bond pair: V-line (-x,-y,b,a) on the hopping bond (x,y,a,b)
                same = impose_deltas and orb1_ != orb2_ and orb1_ == orb2 and x_ == -x and y_ == -y
                lega = lege[orb1] - lege[orb1_] - np.array([x_*a, y_*b])
                if orb1_ == orb2_: V_ = U
                elif same: V_ = V          # Pauli: only the opposite-spin partner
                else: V_ = 2. * V

                for nu in range(2):
                    M3[nu, orb1-1, orb2-1] += +1j * t * V_ * lega[nu] * phase_k * ns[orb1_-1] / Nk

                suma = np.sum(rho[orb2-1, orb1-1] * phase_k)
                for nu in range(2):
                    M6[nu, orb1_-1, orb1_-1] += +1j * t * V_ * lega[nu] * suma / Nk

                if orb1_ == orb2_: V_ = U
                else: V_ = V

                if same or (impose_additional and orb1_==orb1 and x_==0.0 and x==0.0 and y_==0.0 and y==0.0):
                    faktor=0.0
                else:
                    faktor=1.0
                rho_fft = get_rho_fft(orb1_-1, orb1-1)
                for nu in range(2):
                    g_fft = +1j * V_ * lega[nu] * get_g_fft(l, m, 'M4a2')
                    gh = np.fft.fftshift(np.fft.ifft2(g_fft * rho_fft))
                    M4a[nu, orb1_-1, orb2-1] += fk * gh * faktor

                h_fft = np.fft.fft2(np.fft.ifftshift(fk * rho[orb2-1, orb1_-1]))
                if same or (impose_additional and orb1_==orb2 and x+x_==0.0 and x==0.0 and y+y_==0.0 and y==0.0):
                    faktor=0.0
                else:
                    faktor=1.0
                for nu in range(2):
                    g_fft = +1j * V_ * lega[nu] * get_g_fft(l, m, 'M4b2')
                    gh = np.fft.fftshift(np.fft.ifft2(g_fft * h_fft))
                    M4b[nu, orb1-1, orb1_-1] += gh * faktor
    #return M3, M6, -M4a, -M4b
    return 0.5*M3, 0.5*M6, -0.5*M4a, -0.5*M4b
# here there must be factor 0.5 because V n_a n_b = V n_b n_a, and so interaction was counted twice
# this is different than in Takarada, where 0.5 is counted in the geom[""]

''' this function does same as mf_matrix1,2,3,4
but it is more convenient if called many times because it uses some precomputed stuff '''
def compute_all_mf_matrices_old(Kymesh, rho, geom, phases, g_ffts, a, b, U, V):
    Ny, Nx = Kymesh.shape
    Nk = Ny * Nx

    M3 = np.zeros((2,6,6,Ny,Nx), dtype=np.complex128)
    M6 = np.zeros((2,6,6,Ny,Nx), dtype=np.complex128)
    M4a = np.zeros((2,6,6,Ny,Nx), dtype=np.complex128)
    M4b = np.zeros((2,6,6,Ny,Nx), dtype=np.complex128)

    ns = np.zeros(6)
    for i in range(6):
        ns[i] = np.sum(rho[i,i]).real

    g_ffts_M4a1, g_ffts_M4a2, g_ffts_M4b1, g_ffts_M4b2 = g_ffts

    rho_fft_cache = {}

    for l, (x, y, orb1, orb2, t) in enumerate(geom["kinetic"]):
        rho_fft_cache.clear()
        orb1, orb2 = int(orb1), int(orb2)
        phase_k = phases["kin"][l]
        fk = t * phase_k / Nk

        for m, (x_, y_, orb1_, orb2_) in enumerate(geom["interaction"]):
            orb1_, orb2_ = int(orb1_), int(orb2_)
            if orb2 == orb2_:
                lega = geom["pos"][orb2] - geom["pos"][orb1_] - np.array([x_*a, y_*b])
                if orb1_ == orb2_: V_ = U
                else: V_ = 2. * V

                # ---------- M3 ----------
                for nu in range(2):
                    M3[nu,orb1-1,orb2-1] += -1j * t * V_ * lega[nu] * phase_k * ns[orb1_-1] / Nk

                # ---------- M6 ----------
                suma = np.sum(rho[orb2-1,orb1-1] * phase_k)
                for nu in range(2):
                    M6[nu,orb1_-1,orb1_-1] += -1j * t * V_ * lega[nu] * suma / Nk

                if orb1_ == orb2_: V_ = U
                else: V_ = V

                # ---------- M4a ----------
                key = (orb1_-1, orb1-1)
                if key not in rho_fft_cache:
                    rho_fft_cache[key] = np.fft.fft2(
                        np.fft.ifftshift(rho[key])
                    )
                rho_fft = rho_fft_cache[key]
                for nu in range(2):
                    g_fft = -1j * V_ * lega[nu] * g_ffts_M4a1[l,m]
                    gh = np.fft.fftshift(
                        np.fft.ifft2(g_fft * rho_fft)
                    )
                    M4a[nu,orb1_-1,orb2-1] += fk * gh

                # ---------- M4b ----------
                h = fk * rho[orb2-1,orb1_-1]
                h_fft = np.fft.fft2(np.fft.ifftshift(h))
                for nu in range(2):
                    g_fft = -1j * V_ * lega[nu] * g_ffts_M4b1[l,m]
                    gh = np.fft.fftshift(np.fft.ifft2(g_fft * h_fft))
                    M4b[nu,orb1-1,orb1_-1] += gh

            if orb1 == orb2_:
                lega = geom["pos"][orb1] - geom["pos"][orb1_] - np.array([x_*a, y_*b])

                if orb1_ == orb2_: V_ = U
                else: V_ = 2. * V

                # ---------- M3 ----------
                for nu in range(2):
                    M3[nu,orb1-1,orb2-1] += +1j * t * V_ * lega[nu] * phase_k * ns[orb1_-1] / Nk

                # ---------- M6 ----------
                suma = np.sum(rho[orb2-1,orb1-1] * phase_k)
                for nu in range(2):
                    M6[nu,orb1_-1,orb1_-1] += +1j * t * V_ * lega[nu] * suma / Nk

                if orb1_ == orb2_: V_ = U
                else: V_ = V

                # ---------- M4a ----------
                key = (orb1_-1, orb1-1)
                if key not in rho_fft_cache:
                    rho_fft_cache[key] = np.fft.fft2(
                        np.fft.ifftshift(rho[key])
                    )
                rho_fft = rho_fft_cache[key]
                for nu in range(2):
                    g_fft = +1j * V_ * lega[nu] * g_ffts_M4a2[l,m]
                    gh = np.fft.fftshift(
                        np.fft.ifft2(g_fft * rho_fft)
                    )
                    M4a[nu,orb1_-1,orb2-1] += fk * gh
                
                # ---------- M4b ----------
                h = fk * rho[orb2-1,orb1_-1]
                h_fft = np.fft.fft2(np.fft.ifftshift(h))
                for nu in range(2):
                    g_fft = +1j * V_ * lega[nu] * g_ffts_M4b2[l,m]
                    gh = np.fft.fftshift(
                        np.fft.ifft2(g_fft * h_fft)
                    )
                    M4b[nu,orb1-1,orb1_-1] += gh
    return 0.5*M3, 0.5*M6, -0.5*M4a, -0.5*M4b

def mf_matrix1(Kymesh, Kxmesh, rho, a, b, U, V, pos, kinetic, interaction):
    Ny, Nx = Kxmesh.shape
    Nk = Ny * Nx
    matrix = np.zeros((2,6,6,Ny,Nx), dtype=np.complex128)

    for alpha in range(1,7):
        for beta in range(1,7):
            for line in kinetic:
                x, y, orb1, orb2, t = line
                x, y, orb1, orb2, t = float(x), float(y), int(orb1), int(orb2), float(t)
                if orb1 == alpha and orb2 == beta:
                    if orb1 == orb2 and x == 0: pass
                    for line_ in interaction:
                        x_, y_, orb1_, orb2_ = line_
                        x_, y_, orb1_, orb2_ = float(x_), float(y_), int(orb1_), int(orb2_)
                        if orb1_ == orb2_: V_ = U
                        else: V_ = 2 * V # factor 2 for spin multiplicity..
                        if orb2 == orb2_:
                            suma_n = np.sum(rho[orb1_-1, orb1_-1])
                            lega = pos[orb2] - pos[orb1_] - np.array([x_*a, y_*b])
                            for nu in range(2):
                                matrix[nu, orb1 - 1, orb2 - 1] += -1j * t * V_ * lega[nu] * np.exp(-1j * Kxmesh * x * a -1j * Kymesh * y * b) / Nk * suma_n

                        if orb1 == orb2_:
                            suma_n = np.sum(rho[orb1_-1, orb1_-1])
                            lega = pos[orb1] - pos[orb1_] - np.array([x_*a, y_*b])
                            for nu in range(2):
                                matrix[nu, orb1 - 1, orb2 - 1] += 1j * t * V_ * lega[nu] * np.exp(-1j * Kxmesh * x * a -1j * Kymesh * y * b) / Nk * suma_n
    return matrix * 0.5

def mf_matrix2(Kymesh, Kxmesh, rho, a, b, U, V, pos, kinetic, interaction):
    Ny, nx = Kxmesh.shape
    Nx = 2 * nx - 2
    Nk = Ny * Nx
    matrix = np.zeros((2, 6, 6, Ny, nx), dtype=np.complex128)

    for alpha in range(1,7):
        for beta in range(1,7):
            for line in kinetic:
                x, y, orb1, orb2, t = line
                x, y, orb1, orb2, t = float(x), float(y), int(orb1), int(orb2), float(t)
                if orb1 == alpha and orb2 == beta:
                    if orb1 == orb2 and x == 0: pass
                    for line_ in interaction:
                        x_, y_, orb1_, orb2_ = line_
                        x_, y_, orb1_, orb2_ = float(x_), float(y_), int(orb1_), int(orb2_)
                        if orb1_ == orb2_: V_ = U
                        else: V_ = 2 * V
                        if orb2 == orb2_:
                            rho_r = rho[orb2-1,orb1-1]
                            factor = np.exp(-1j * Kxmesh * x * a - 1j * Kymesh * y * b)
                            suma_n = np.sum(rho_r * factor)
                            lega = pos[orb2] - pos[orb1_] - np.array([x_*a, y_*b])
                            for nu in range(2):
                                matrix[nu, orb1_ -1, orb1_ - 1] += -1j * t * V_ * lega[nu] / Nk * suma_n

                        if orb1 == orb2_:
                            rho_r = rho[orb2-1,orb1-1]
                            factor = np.exp(-1j * Kxmesh * x * a - 1j * Kymesh * y * b)
                            suma_n = np.sum(rho_r * factor)
                            lega = pos[orb1] - pos[orb1_] - np.array([x_*a, y_*b])
                            for nu in range(2):
                                matrix[nu, orb1_ - 1, orb1_ - 1] += 1j * t * V_ * lega[nu]  / Nk * suma_n
    return matrix * 0.5 

# I verified that convolution via FFT yields the same as by direct sum; this is M^6 in my notes
def mf_matrix3(Kymesh, Kxmesh, rho, a, b, U, V, pos, kinetic, interaction):
    Ny, Nx = Kxmesh.shape
    Nk = Ny * Nx
    matrix = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)

    for alpha in range(1,7):
        for beta in range(1,7):
            for line in kinetic:
                x, y, orb1, orb2, t = line
                x, y, orb1, orb2, t = float(x), float(y), int(orb1), int(orb2), float(t)
                if orb1 == alpha and orb2 == beta:
                    if orb1 == orb2 and x == 0: pass
                    f_k = t * np.exp(-1j * Kxmesh * x * a - 1j * Kymesh * y * b) / Nk

                    for line_ in interaction:
                        x_, y_, orb1_, orb2_ = line_
                        x_, y_, orb1_, orb2_ = float(x_), float(y_), int(orb1_), int(orb2_)
                        if orb1_ == orb2_: pass 
                        if orb2 == orb2_:
                            lega = pos[orb2] - pos[orb1_] - np.array([x_*a, y_*b])
                            for nu in range(2):
                                g = -1j * V * lega[nu] * np.exp(1j * Kxmesh * x * a + 1j * Kymesh * y * b) * np.exp(-1j * Kxmesh * x_ * a - 1j * Kymesh * y_ * b)
                                h = rho[orb1_ - 1, orb1 - 1, :, :]

                                g_fft = np.fft.fft2(np.fft.ifftshift(g))
                                h_fft = np.fft.fft2(np.fft.ifftshift(h))

                                gh = np.fft.ifft2(g_fft * h_fft)
                                gh = np.fft.fftshift(gh)

                                matrix[nu, orb1_ -1, orb2 -1] +=  f_k * gh

                        if orb1 == orb2_:
                            lega = pos[orb1] - pos[orb1_] - np.array([x_*a, y_*b])
                            for nu in range(2):
                                g = 1j * V * lega[nu] * np.exp(-1j*Kxmesh*x_*a - 1j*Kymesh*y_*b)
                                h = rho[orb1_ - 1, orb1 - 1, :, :]

                                g_fft = np.fft.fft2(np.fft.ifftshift(g))
                                h_fft = np.fft.fft2(np.fft.ifftshift(h))

                                gh = np.fft.ifft2(g_fft * h_fft)
                                gh = np.fft.fftshift(gh)

                                matrix[nu, orb1_ -1, orb2 - 1] += f_k * gh
    return -matrix * 0.5 

# I verified that convolution via FFT yields the same as by direct sum; this is M^6 in my notes
def mf_matrix4(Kymesh, Kxmesh, rho, a, b, U, V, pos, kinetic, interaction):
    Ny, Nx = Kxmesh.shape
    Nk = Ny * Nx
    matrix = np.zeros((2, 6, 6, Ny, Nx), dtype=np.complex128)

    for alpha in range(1,7):
        for beta in range(1,7):
            for line in kinetic:
                x, y, orb1, orb2, t = line
                x, y, orb1, orb2, t = float(x), float(y), int(orb1), int(orb2), float(t)
                if orb1 == alpha and orb2 == beta:
                    if orb1 == orb2 and x == 0: pass
                    for line_ in interaction:
                        x_, y_, orb1_, orb2_ = line_
                        x_, y_, orb1_, orb2_ = float(x_), float(y_), int(orb1_), int(orb2_)
                        if orb1_ == orb2_: pass 
                        if orb2 == orb2_:
                            lega = pos[orb2] - pos[orb1_] - np.array([x_*a, y_*b])
                            for nu in range(2):
                                g = -1j * V * lega[nu] * np.exp(-1j * Kxmesh * x * a - 1j * Kymesh * y * b) * np.exp(1j * Kxmesh * x_ * a + 1j * Kymesh * y_ * b)
                                h = t * np.exp(-1j * Kxmesh * x * a - 1j * Kymesh * y * b) * rho[orb2 - 1, orb1_ - 1, :, :] / Nk

                                g_fft = np.fft.fft2(np.fft.ifftshift(g))
                                h_fft = np.fft.fft2(np.fft.ifftshift(h))

                                gh = np.fft.ifft2(g_fft * h_fft)
                                gh = np.fft.fftshift(gh)

                                matrix[nu, orb1 - 1, orb1_ -1] +=  gh
                        if orb1 == orb2_:
                            lega = pos[orb1] - pos[orb1_] - np.array([x_*a, y_*b])
                            for nu in range(2):
                                g = 1j * V * lega[nu] * np.exp(1j * Kxmesh * x_ * a +  1j * Kymesh * y_ * b)
                                h = t * np.exp(-1j * Kxmesh * x * a - 1j * Kymesh * y * b) * rho[orb2 - 1, orb1_ - 1, :, :] / Nk

                                g_fft = np.fft.fft2(np.fft.ifftshift(g))
                                h_fft = np.fft.fft2(np.fft.ifftshift(h))
                                gh = np.fft.ifft2(g_fft * h_fft)
                                gh = np.fft.fftshift(gh)
                                matrix[nu, orb1 - 1, orb1_ - 1] += gh
    return -matrix * 0.5

''' RPA channels. Every V-bond (orb1 < orb2, listed once) gives four channels rho_nu = R sigma_nu R^dag
    (nu = 0, x, y, z) on the two orbitals of the bond, with R = P U(k, delta/2) as in rho_operators; every
    Hubbard line gives one channel rho_U = 2 n_a. Kernel per spin (bubbles are per spin, the factor 2 for spin
    is applied at the end of compute_chi):
        V-bond:  Theta_0 = V, Theta_x = Theta_y = -V/2, Theta_z = -V     (0, z: Hartree; x, y: Fock)
        Hubbard: Theta_0 = U/4                                            (Hartree only: U n_up n_dn has no
                                                                           same-spin exchange in the charge channel)
    include_hartree2=False keeps only the Fock channels (nu = x, y on the V-bonds), as rho_operators(...,
    include_hartree=False) in takarada: the dynamical Hartree response is left out of the RPA.
    rpa_channels fixes the order of the channels for thetas_kernel, rho_operators and make_single_rho_tilde. '''
def rpa_channels(interaction, include_hartree2=True):
    channels = []
    for x, y, orb1, orb2 in interaction:
        orb1, orb2 = int(orb1), int(orb2)
        if orb1 == orb2:
            nus = [0] if include_hartree2 else []
        elif orb1 < orb2:
            nus = [0, 1, 2, 3] if include_hartree2 else [1, 2]
        else:
            nus = []           # the same V-bond listed in the opposite order
        channels += [(float(x), float(y), orb1, orb2, nu) for nu in nus]
    return channels

def channel_theta(orb1, orb2, nu, U, V):
    if orb1 == orb2:
        return U / 4
    return {0: V, 1: -V / 2, 2: -V / 2, 3: -V}[nu]

def thetas_kernel(interaction, U, V, a, include_hartree2=True):
    return [channel_theta(orb1, orb2, nu, U, V) for x, y, orb1, orb2, nu in rpa_channels(interaction, include_hartree2)]


sigmas = np.zeros((4, 2, 2), dtype=np.complex128)
sigmas[0] = np.eye(2)
sigmas[1] = np.array([[0,1],[1,0]])
sigmas[2] = np.array([[0,-1j], [1j,0]])
sigmas[3] = np.diag([1,-1])

def single_rho_operator(channel, a, b, Kymesh, Kxmesh):
    ''' orbital-basis matrix (6, 6, Ny, Nx) of one channel (x, y, orb1, orb2, nu) from rpa_channels '''
    x, y, orb1, orb2, nu = channel
    Ny, Nx = Kymesh.shape
    P = np.zeros((6, 2))
    P[orb1 - 1, 0] = 1
    P[orb2 - 1, 1] = 1
    factor = np.exp(-1j * (Kxmesh * x * a + Kymesh * y * b) / 2).astype(np.complex128)
    U_kdelta = np.zeros((2, 2, Ny, Nx), dtype=np.complex128)
    U_kdelta[0, 0] = factor
    U_kdelta[1, 1] = factor.conj()
    R = np.einsum('ij,jlxy->ilxy', P, U_kdelta)
    return hermitize_operator(np.einsum('ijxy,jl,mlxy->imxy', R, sigmas[nu], R.conj()))

def rho_operators(Nop, Kymesh, Kxmesh, interaction, a, b, include_hartree2=True):
    ''' all channels at once, (Nop, 6, 6, Ny, Nx); large for big grids, see single_rho_operator '''
    channels = rpa_channels(interaction, include_hartree2)
    if Nop is not None and Nop != len(channels):
        raise ValueError(f"Nop={Nop}, but there are {len(channels)} channels (include_hartree2={include_hartree2})")
    return np.array([single_rho_operator(ch, a, b, Kymesh, Kxmesh) for ch in channels])

def make_single_rho_tilde(l_idx, interaction, a, b, Kymesh, Kxmesh, vecs, include_hartree2=True):
    """
    Compute rhos_tilde for a SINGLE operator index l_idx (order of rpa_channels).
    Returns a Hermitian array of shape (6, 6, Ny, Nx), dtype=complex128.
    """
    channels = rpa_channels(interaction, include_hartree2)
    if not 0 <= l_idx < len(channels):
        raise IndexError(f"l_idx={l_idx} out of range (Nop={len(channels)})")
    rho = single_rho_operator(channels[l_idx], a, b, Kymesh, Kxmesh)
    return hermitize_operator(operator_tilde(rho, vecs))

def make_rho_tilde_factory(interaction, a, b, Kymesh, Kxmesh, vecs, include_hartree2=True):
    """Returns a callable  f(i) -> rhos_tilde[i]  computed on the fly; f.n_channels is the number of channels."""
    def _get(i):
        return make_single_rho_tilde(i, interaction, a, b,
                                     Kymesh, Kxmesh, vecs, include_hartree2=include_hartree2)
    _get.n_channels = len(rpa_channels(interaction, include_hartree2))
    return _get

''' same-bond constant s_nu (per spin) of the SB vertex, one value per channel and current direction:
        s_nu = sum_a nbar_a C_{nu a},   C_{nu a} = (1/Nk) sum_k [ 1/2 {rho_nu(k), J(k)} ]_aa,
    nbar_a = per-spin density of orbital a. C does not depend on the state (same_bond_weights, computed once);
    s = C @ nbar (same_bond_constant).
    s is the Pauli-forbidden (same-spin, same-bond) exchange half of the omega-independent constant in
    chi_{rho_nu, J_E}; its Hartree half is Delta J2^S = delta_J2_tok(exclude_same_bond=False) - (...=True),
    and Delta J2^S = - sum_nu Theta_nu s_nu rho_nu as operators. Subtract s from chi_rhojE0 in the SB vertex
    whenever the Hartree half is not in mat (see TNS.velocities). For the Hartree and Hubbard channels
    s = 0 (rho_nu is diagonal there and sum_k J_aa(k) = 0).
    tok: orbital-basis current (2, 6, 6, Ny, Nx), as TNS.tok. C has shape (2, Nop, 6), s has shape (2, Nop). '''
def same_bond_weights(interaction, a, b, Kymesh, Kxmesh, tok, include_hartree2=True):
    Nk = Kymesh.size
    channels = rpa_channels(interaction, include_hartree2)
    C = np.zeros((2, len(channels), tok.shape[1]))
    for n, ch in enumerate(channels):
        r = single_rho_operator(ch, a, b, Kymesh, Kxmesh)
        for d in range(2):
            diag = 0.5 * (np.einsum('ijxy,jixy->i', r, tok[d]) + np.einsum('ijxy,jixy->i', tok[d], r))
            C[d, n] = diag.real / Nk
    return C

def same_bond_constant(C, rho):
    Nk = np.prod(rho.shape[-2:])
    nbar = np.array([np.sum(rho[i, i]).real for i in range(rho.shape[0])]) / Nk
    return C @ nbar

''' Fermi-Dirac function '''
@njit
def fd(eps, mu, T):
    return 1.0 / (np.exp((eps - mu) / T) + 1.0)

@njit(cache=True)
def Pi_bubble_tilde(omega, E_mk, E_nk, Gamma, mu_, invt, nodes, weights, eps=1e-5, n_eps=1.0):
    w    = omega / Gamma
    e_mk = E_mk  / Gamma
    e_nk = E_nk  / Gamma
    
    T = Gamma / invt
    
    invpi = 1.0 / np.pi

    # Single, T-independent cutoff based on Lorentzian tail
    # A(e) ~ 1/(pi * e^2) < eps  =>  e > 1/(pi*eps)
    epsilon_max = np.sqrt(np.abs(np.arccosh(1/(eps*4*T))) * 2 * T) / Gamma * n_eps

    # Three integration intervals, one per peak
    centers = np.array([e_mk, e_nk - w, mu_])

    # Build, sort, merge intervals (same as your new code)
    raw = np.empty((3, 2), dtype=np.float64)
    for c in range(3):
        raw[c, 0] = centers[c] - epsilon_max
        raw[c, 1] = centers[c] + epsilon_max

    # Sort by left endpoint
    for i in range(3):
        for j in range(i + 1, 3):
            if raw[j, 0] < raw[i, 0]:
                raw[i, 0], raw[j, 0] = raw[j, 0], raw[i, 0]
                raw[i, 1], raw[j, 1] = raw[j, 1], raw[i, 1]

    # Merge overlapping intervals
    merged  = np.empty((3, 2), dtype=np.float64)
    merged[0, 0] = raw[0, 0]
    merged[0, 1] = raw[0, 1]
    n_merged = 1
    for i in range(1, 3):
        if raw[i, 0] <= merged[n_merged - 1, 1]:
            merged[n_merged - 1, 1] = max(raw[i, 1], merged[n_merged - 1, 1])
        else:
            merged[n_merged, 0] = raw[i, 0]
            merged[n_merged, 1] = raw[i, 1]
            n_merged += 1

    # Integrate over merged intervals
    n_nodes  = len(nodes)

    res_mn_r = 0.0; res_mn_i = 0.0
    res_nm_r = 0.0; res_nm_i = 0.0
    res_w_mn_r = 0.0; res_w_mn_i = 0.0
    res_w_nm_r = 0.0; res_w_nm_i = 0.0

    for s in range(n_merged):
        a    = merged[s, 0]
        b    = merged[s, 1]
        mid  = 0.5 * (a + b)
        half = 0.5 * (b - a)

        for i in range(n_nodes):
            e   = mid + half * nodes[i]
            ew  = e + w
            dm  = e - e_mk
            dn  = e - e_nk
            dmw = dm + w
            dnw = dn + w
            pref = e - mu_ + 0.5 * w
            wi   = weights[i] * half

            f  = 1.0 / (np.exp((e  - mu_) * invt) + 1.0)
            fw = 1.0 / (np.exp((ew - mu_) * invt) + 1.0)

            A_mk  = invpi / (dm  * dm  + 1.0)
            A_nk  = invpi / (dn  * dn  + 1.0)
            A_mkw = invpi / (dmw * dmw + 1.0)
            A_nkw = invpi / (dnw * dnw + 1.0)

            Grnw_r =  dnw / (dnw * dnw + 1.0)
            Grnw_i = -1.0 / (dnw * dnw + 1.0)
            Grmw_r =  dmw / (dmw * dmw + 1.0)
            Grmw_i = -1.0 / (dmw * dmw + 1.0)
            Gam_r  =  dm  / (dm  * dm  + 1.0)
            Gam_i  =  1.0 / (dm  * dm  + 1.0)
            Gan_r  =  dn  / (dn  * dn  + 1.0)
            Gan_i  =  1.0 / (dn  * dn  + 1.0)

            mn_r = A_mk * Grnw_r * f + A_nkw * Gam_r * fw
            mn_i = A_mk * Grnw_i * f + A_nkw * Gam_i * fw
            nm_r = A_nk * Grmw_r * f + A_mkw * Gan_r * fw
            nm_i = A_nk * Grmw_i * f + A_mkw * Gan_i * fw

            res_mn_r   += wi * mn_r
            res_mn_i   += wi * mn_i
            res_nm_r   += wi * nm_r
            res_nm_i   += wi * nm_i
            res_w_mn_r += wi * pref * mn_r
            res_w_mn_i += wi * pref * mn_i
            res_w_nm_r += wi * pref * nm_r
            res_w_nm_i += wi * pref * nm_i

    res_mn   = (res_mn_r   + 1j * res_mn_i)   / Gamma
    res_nm   = (res_nm_r   + 1j * res_nm_i)   / Gamma
    res_w_mn =  res_w_mn_r + 1j * res_w_mn_i
    res_w_nm =  res_w_nm_r + 1j * res_w_nm_i

    return res_mn, res_nm, res_w_mn, res_w_nm

@njit(parallel=True, cache=True)
def precompute_Pi_all(omega, energije, Gamma, mu_, invt, nodes, weights, eps=1e-5):
    Norb, Ny, Nx = energije.shape

    pi_mn  = np.zeros((Norb, Norb, Ny, Nx), dtype=np.complex128)
    pi_nm  = np.zeros((Norb, Norb, Ny, Nx), dtype=np.complex128)
    piw_mn = np.zeros((Norb, Norb, Ny, Nx), dtype=np.complex128)
    piw_nm = np.zeros((Norb, Norb, Ny, Nx), dtype=np.complex128)

    for i in prange(Ny):
        for j in range(Nx):
            for m in range(Norb):
                for n in range(m,Norb):
                    pi_mnk, pi_nmk, pie_mnk, pie_nmk = Pi_bubble_tilde(omega, energije[m,i,j], energije[n,i,j], Gamma, mu_, invt, nodes, weights, eps)

                    pi_mn[m,n,i,j] = pi_mnk
                    pi_nm[m,n,i,j] = pi_nmk
                    piw_mn[m,n,i,j] = pie_mnk
                    piw_nm[m,n,i,j] = pie_nmk

    return pi_mn, pi_nm, piw_mn, piw_nm

''' Accurate Lorentzian bubbles, same output as precompute_Pi_all (default in compute_chi: bubble="exact").
    Ported from takarada_tokovi.precompute_Pi_all_exact (see takarada/latex/tekst.tex, Sec. 7).
    Why: Pi_bubble_tilde gets the imaginary parts right, but its real (static) parts can be off by
    0.1-10 % and more, because the Gauss-Legendre nodes do not resolve the Lorentzians over the wide windows.
    The real parts enter the RPA denominator 1 - chi0 Theta.

    Real parts: closed form. With the integrand written as sum_j alpha_j/(e - z_j), sum_j alpha_j = 0,
        int de f(e) sum_j alpha_j/(e - z_j) = sum_j alpha_j [psi(1/2 + s_j (z_j-mu)/(2 pi i T)) + i pi s_j/2],
    s_j = sign(Im z_j), psi = digamma. Every pole is E_m + iG, E_m - iG, E_m + w + iG or E_m - w - iG of a
    single band, so the digamma values are computed once per band and k and shared by all band pairs.
    Imaginary parts: -pi int de A_m(e) A_n(e+w) [f(e) - f(e+w)] (x (e - mu + w/2) for the weighted bubble)
    on a uniform grid with spacing h_over * min(Gamma, T) over the window where f(e) - f(e+w) is nonzero.
    (The closed form loses precision for these tiny tail contributions in a gapped state.) '''
def _Psi_digamma(z, mu, T):
    s = np.sign(z.imag)
    return _psi(0.5 + s * (z - mu) / (2j * np.pi * T)) + 0.5j * np.pi * s

def _int_f_three_poles(poles, psis, n0, n1):
    ''' int de f(e) (n0 + n1 e) / prod_j (e - poles[j]) for three simple poles; psis[j] = _Psi_digamma(poles[j]) '''
    out = 0.0
    for j in range(3):
        den = 1.0
        for l in range(3):
            if l != j:
                den = den * (poles[j] - poles[l])
        out = out + (n0 + n1 * poles[j]) / den * psis[j]
    return out

def _bubble_half_from_psi(Em, En, w, G, mu, psis1, psis2):
    ''' int de [A_m(e) G^R_n(e+w) f(e) + A_n(e+w) G^A_m(e) f(e+w)], plain and weighted with (e - mu + w/2);
        Em, En arrays over k. Only the real parts are used. '''
    c = G / np.pi
    p1 = (Em + 1j * G, Em - 1j * G, En - w - 1j * G)      # A_m(e) G^R_n(e+w) f(e)
    p2 = (En + 1j * G, En - 1j * G, Em + w + 1j * G)      # A_n(e') G^A_m(e'-w) f(e'), e' = e+w
    t1 = _int_f_three_poles(p1, psis1, c, 0.0)
    t2 = _int_f_three_poles(p2, psis2, c, 0.0)
    t1w = _int_f_three_poles(p1, psis1, c * (-mu + 0.5 * w), c)
    t2w = _int_f_three_poles(p2, psis2, c * (-mu - 0.5 * w), c)
    return t1 + t2, t1w + t2w

def _bubble_half_closed_form(Em, En, w, G, mu, T, psi_tab, m, n):
    ''' real parts of the (m, n) half; psi_tab holds the per-band digamma values (Norb, Nk) '''
    Pp, Pm, Qp, Qm = psi_tab        # Psi(E+iG), Psi(E-iG), Psi(E+w+iG), Psi(E-w-iG)
    re, rew = _bubble_half_from_psi(Em, En, w, G, mu, (Pp[m], Pm[m], Qm[n]), (Pp[n], Pm[n], Qp[m]))
    # coinciding poles when Em - En + w = 0: shift Em by a negligible amount (the result is continuous)
    tiny = 1e-9 * G
    bad = np.abs(Em - En + w) < tiny
    if np.any(bad):
        Emb, Enb = En[bad] - w + tiny, En[bad]
        psis1 = tuple(_Psi_digamma(z, mu, T) for z in (Emb + 1j * G, Emb - 1j * G, Enb - w - 1j * G))
        psis2 = tuple(_Psi_digamma(z, mu, T) for z in (Enb + 1j * G, Enb - 1j * G, Emb + w + 1j * G))
        re[bad], rew[bad] = _bubble_half_from_psi(Emb, Enb, w, G, mu, psis1, psis2)
    return re, rew

@njit(parallel=True, cache=True)
def _bubble_imag_window(omega, energije, Gamma, mu, T, lo, h, npts):
    Norb, Nk = energije.shape
    im_mn = np.zeros((Norb, Norb, Nk)); im_nm = np.zeros((Norb, Norb, Nk))
    imw_mn = np.zeros((Norb, Norb, Nk)); imw_nm = np.zeros((Norb, Norb, Nk))
    es = np.empty(npts); df = np.empty(npts); pref = np.empty(npts)
    for i in range(npts):
        e = lo + i * h
        es[i] = e
        x = (e - mu) / T
        xw = (e + omega - mu) / T
        ex = np.exp(-abs(x)); exw = np.exp(-abs(xw))
        if x >= 0.0:
            f, fc = ex / (1.0 + ex), 1.0 / (1.0 + ex)
        else:
            f, fc = 1.0 / (1.0 + ex), ex / (1.0 + ex)
        if xw >= 0.0:
            fw, fwc = exw / (1.0 + exw), 1.0 / (1.0 + exw)
        else:
            fw, fwc = 1.0 / (1.0 + exw), exw / (1.0 + exw)
        if omega >= 0.0:
            df[i] = f * fwc * (-np.expm1(-omega / T))      # f(e) - f(e+w), stable
        else:
            df[i] = -fw * fc * (-np.expm1(omega / T))
        pref[i] = e - mu + 0.5 * omega
    c = Gamma / np.pi
    g2 = Gamma * Gamma
    for j in prange(Nk):
        for m in range(Norb):
            for n in range(m, Norb):
                Em = energije[m, j]; En = energije[n, j]
                s_mn = 0.0; s_nm = 0.0; sw_mn = 0.0; sw_nm = 0.0
                for i in range(npts):
                    e = es[i]
                    Am = c / ((e - Em) ** 2 + g2)
                    An = c / ((e - En) ** 2 + g2)
                    Amw = c / ((e + omega - Em) ** 2 + g2)
                    Anw = c / ((e + omega - En) ** 2 + g2)
                    v_mn = Am * Anw * df[i]
                    v_nm = An * Amw * df[i]
                    s_mn += v_mn; s_nm += v_nm
                    sw_mn += v_mn * pref[i]; sw_nm += v_nm * pref[i]
                im_mn[m, n, j] = -np.pi * h * s_mn
                im_nm[m, n, j] = -np.pi * h * s_nm
                imw_mn[m, n, j] = -np.pi * h * sw_mn
                imw_nm[m, n, j] = -np.pi * h * sw_nm
    return im_mn, im_nm, imw_mn, imw_nm

def precompute_Pi_all_exact(omega, energije, Gamma, mu, T, n_T=40.0, h_over=0.05):
    ''' same output as precompute_Pi_all, but mu and T in physical units (not scaled by Gamma) '''
    if T <= 0.0:
        raise ValueError("precompute_Pi_all_exact needs T > 0")
    Norb, Ny, Nx = energije.shape
    E = np.ascontiguousarray(energije.reshape(Norb, Ny * Nx), dtype=np.float64)
    pi_mn = np.zeros((Norb, Norb, Ny * Nx), dtype=np.complex128)
    pi_nm = np.zeros_like(pi_mn); piw_mn = np.zeros_like(pi_mn); piw_nm = np.zeros_like(pi_mn)

    h = h_over * min(Gamma, T)
    lo = mu - max(omega, 0.0) - n_T * T
    hi = mu - min(omega, 0.0) + n_T * T
    npts = int(np.ceil((hi - lo) / h)) + 1
    im_mn, im_nm, imw_mn, imw_nm = _bubble_imag_window(omega, E, Gamma, mu, T, lo, h, npts)

    psi_tab = (_Psi_digamma(E + 1j * Gamma, mu, T), _Psi_digamma(E - 1j * Gamma, mu, T),
               _Psi_digamma(E + omega + 1j * Gamma, mu, T), _Psi_digamma(E - omega - 1j * Gamma, mu, T))
    for m in range(Norb):
        for n in range(m, Norb):
            re_mn, rew_mn = _bubble_half_closed_form(E[m], E[n], omega, Gamma, mu, T, psi_tab, m, n)
            re_nm, rew_nm = _bubble_half_closed_form(E[n], E[m], omega, Gamma, mu, T, psi_tab, n, m)
            pi_mn[m, n] = re_mn.real + 1j * im_mn[m, n]
            pi_nm[m, n] = re_nm.real + 1j * im_nm[m, n]
            piw_mn[m, n] = rew_mn.real + 1j * imw_mn[m, n]
            piw_nm[m, n] = rew_nm.real + 1j * imw_nm[m, n]
    shape = (Norb, Norb, Ny, Nx)
    return pi_mn.reshape(shape), pi_nm.reshape(shape), piw_mn.reshape(shape), piw_nm.reshape(shape)

@njit(parallel=True, cache=True)
def chi_UV(U, V, pi_mn, pi_nm):
    Norb, Ny, Nx = U.shape[-3:]
    Nk = Ny * Nx
    chi = 0.0 + 0.0j

    for i in prange(Ny):
        chi_i = 0.0 + 0.0j

        for j in range(Nx):

            chi_ij = 0.0 + 0.0j

            for m in range(Norb):
                for n in range(m, Norb):

                    U_mn = U[m,n,i,j]
                    U_nm = U[n,m,i,j]
                    V_mn = V[m,n,i,j]
                    V_nm = V[n,m,i,j]

                    p_mn = pi_mn[m,n,i,j]
                    p_nm = pi_nm[m,n,i,j]

                    if m == n:
                        chi_ij += 0.5 * (U_mn * V_nm * p_nm + U_nm * V_mn * p_mn)
                    else:
                        chi_ij += U_mn * V_nm * p_nm + U_nm * V_mn * p_mn
            chi_i += chi_ij

        chi += chi_i
    return chi / Nk # do not multiiply here by 2 for spin; multiply the coefficients K0,K1

def get_rho_tilde(i, cache, factory, lock):
    if i not in cache:
        with lock:
            if i not in cache:
                cache[i] = factory(i)
    return cache[i]

def clear_rho_tilde_cache(rho_tilde_cache, rho_tilde_lock, cache=None, lock=None):
    if cache is None:
        cache = rho_tilde_cache
    if lock is None:
        lock = rho_tilde_lock
    with lock:
        cache.clear()

def compute_single_om_fused(
    om,
    Gamma, mu_, invt, nodes, weights,
    thetas, tok_tilde_x, mat_tilde_x, tok_tilde_y, mat_tilde_y,
    energije,
    rho_tilde_factory, rho_tilde_cache, rho_tilde_lock,
    eps=1e-5, bubble="exact", s_sb=None
):
    ''' s_sb: None or (2, Nop) same-bond constants for x, y (tokovi.same_bond_constant, per spin), subtracted
        from chi_rhojE0 in the SB vertex correction. '''
    Nop = len(thetas)

    thetas_diag = np.diag(thetas)
    I = np.eye(Nop)

    # ── ONE precomputation pass for this omega ──────────────────────────
    if bubble == "exact":
        pi_mn, pi_nm, piw_mn, piw_nm = precompute_Pi_all_exact(
            om, energije, Gamma, mu_ * Gamma, Gamma / invt)
    elif bubble == "quadrature":
        pi_mn, pi_nm, piw_mn, piw_nm = precompute_Pi_all(
            om, energije, Gamma, mu_, invt, nodes, weights, eps
        )
    else:
        raise ValueError("bubble must be 'exact' or 'quadrature'")

    # ── chi0 matrix ──────────────────────────────────────────────────────
    chi0 = np.zeros((Nop, Nop), dtype=np.complex128)

    for i in range(Nop):
        rho_i = get_rho_tilde(i, rho_tilde_cache, rho_tilde_factory, rho_tilde_lock)
        for j in range(i, Nop):
            rho_j = get_rho_tilde(j, rho_tilde_cache, rho_tilde_factory, rho_tilde_lock)
            chi0[i, j] = chi_UV(rho_i, rho_j, pi_mn, pi_nm)
            if j != i:
                chi0[j, i] = chi_UV(rho_j, rho_i, pi_mn, pi_nm)

    # ── chi_jj0 ────────────────────────────────────────────────────────
    chi_jj0_x = chi_UV(tok_tilde_x, tok_tilde_x, pi_mn, pi_nm)
    chi_jjE0_x = chi_UV(tok_tilde_x, tok_tilde_x, piw_mn, piw_nm)
    chi_jmat0_x = chi_UV(tok_tilde_x, mat_tilde_x, pi_mn, pi_nm)

    chi_jj0_y = chi_UV(tok_tilde_y, tok_tilde_y, pi_mn, pi_nm)
    chi_jjE0_y = chi_UV(tok_tilde_y, tok_tilde_y, piw_mn, piw_nm)
    chi_jmat0_y = chi_UV(tok_tilde_y, mat_tilde_y, pi_mn, pi_nm)

    ''' l12_ab comes from correlation between charge and energy current, in this order !
        important when looking at a neq b '''
    chi_jj0_xy = chi_UV(tok_tilde_x, tok_tilde_y, pi_mn, pi_nm)
    chi_jj0_yx = chi_UV(tok_tilde_y, tok_tilde_x, pi_mn, pi_nm)
    chi_jjE0_xy = chi_UV(tok_tilde_x, tok_tilde_y, piw_mn, piw_nm)
    chi_jjE0_yx = chi_UV(tok_tilde_y, tok_tilde_x, piw_mn, piw_nm)
    chi_jmat0_xy = chi_UV(tok_tilde_x, mat_tilde_y, pi_mn, pi_nm)
    chi_jmat0_yx = chi_UV(tok_tilde_y, mat_tilde_x, pi_mn, pi_nm)

    # ── chi_jrho0 / chi_rhoj0 ──────────────────────────────────────────
    chi_jrho0_x = np.zeros(Nop, dtype=np.complex128)
    chi_rhoj0_x = np.zeros(Nop, dtype=np.complex128)
    chi_rhojE0_x = np.zeros(Nop, dtype=np.complex128)
    chi_rhomat0_x = np.zeros(Nop, dtype=np.complex128)
    chi_jrho0_y = np.zeros(Nop, dtype=np.complex128)
    chi_rhoj0_y = np.zeros(Nop, dtype=np.complex128)
    chi_rhojE0_y = np.zeros(Nop, dtype=np.complex128)
    chi_rhomat0_y = np.zeros(Nop, dtype=np.complex128)
    for i in range(Nop):
        rho_i = get_rho_tilde(i, rho_tilde_cache, rho_tilde_factory, rho_tilde_lock)
        chi_jrho0_x[i] = chi_UV(tok_tilde_x, rho_i, pi_mn, pi_nm)
        chi_rhoj0_x[i] = chi_UV(rho_i, tok_tilde_x, pi_mn, pi_nm)
        chi_rhojE0_x[i] = chi_UV(rho_i, tok_tilde_x, piw_mn, piw_nm)
        chi_rhomat0_x[i] = chi_UV(rho_i, mat_tilde_x, pi_mn, pi_nm)

        chi_jrho0_y[i] = chi_UV(tok_tilde_y, rho_i, pi_mn, pi_nm)
        chi_rhoj0_y[i] = chi_UV(rho_i, tok_tilde_y, pi_mn, pi_nm)
        chi_rhojE0_y[i] = chi_UV(rho_i, tok_tilde_y, piw_mn, piw_nm)
        chi_rhomat0_y[i] = chi_UV(rho_i, mat_tilde_y, pi_mn, pi_nm)

    # ── RPA ────────────────────────────────────────────────────────────
    mat     = I - chi0 @ thetas_diag
    inv     = LA.inv(mat)
    chi_rpa = inv @ chi0

    ''' xx '''
    dchi_jj_x = chi_jrho0_x @ thetas_diag @ inv @ chi_rhoj0_x
    dchi_jmat_x = chi_jrho0_x @ thetas_diag @ inv @ chi_rhomat0_x

    ''' yy '''
    dchi_jj_y = chi_jrho0_y @ thetas_diag @ inv @ chi_rhoj0_y
    dchi_jmat_y = chi_jrho0_y @ thetas_diag @ inv @ chi_rhomat0_y

    ''' xy '''
    dchi_jj_xy = chi_jrho0_x @ thetas_diag @ inv @ chi_rhoj0_y
    dchi_jj_yx = chi_jrho0_y @ thetas_diag @ inv @ chi_rhoj0_x

    ''' yx '''
    dchi_jmat_xy = chi_jrho0_x @ thetas_diag @ inv @ chi_rhomat0_y
    dchi_jmat_yx = chi_jrho0_y @ thetas_diag @ inv @ chi_rhomat0_x

    # ── SB (energy-weighted) vertex corrections ──────────────────────────
    # last-bubble form, as dchi_jj and dchi_jmat: the energy weight (e - mu + w/2) sits on the bubble next to
    # J_E. s_sb removes the same-bond (Pauli-forbidden) exchange half of the omega-independent constant in
    # chi_rhojE0; see tokovi.same_bond_constant and TNS.velocities (takarada: same rule, same-bond.tex).
    # (The earlier sandwich form M^-1 A0^E M^-dag with the energy weight on the absorptive pair is not used.)
    if s_sb is None:
        rhs_x, rhs_y = chi_rhojE0_x, chi_rhojE0_y
    else:
        s_sb = np.asarray(s_sb)
        if s_sb.shape != (2, Nop):
            raise ValueError(f"s_sb must have shape (2, {Nop}), got {s_sb.shape}")
        rhs_x, rhs_y = chi_rhojE0_x - s_sb[0], chi_rhojE0_y - s_sb[1]
    dchi_jjE_x = chi_jrho0_x @ thetas_diag @ inv @ rhs_x
    dchi_jjE_y = chi_jrho0_y @ thetas_diag @ inv @ rhs_y
    # xy: charge current x, energy current y (as chi_jjE0_xy, dchi_jj_xy, dchi_jmat_xy)
    dchi_jjE_xy = chi_jrho0_x @ thetas_diag @ inv @ rhs_y
    dchi_jjE_yx = chi_jrho0_y @ thetas_diag @ inv @ rhs_x

    return (
        om, chi0, chi_rpa,

        chi_jj0_x, dchi_jj_x,
        chi_jjE0_x, dchi_jjE_x,
        chi_jmat0_x, dchi_jmat_x,

        chi_jj0_y, dchi_jj_y,
        chi_jjE0_y, dchi_jjE_y,
        chi_jmat0_y, dchi_jmat_y,

        chi_jj0_xy, dchi_jj_xy,
        chi_jj0_yx, dchi_jj_yx,
        chi_jjE0_xy, dchi_jjE_xy,

        chi_jjE0_yx, dchi_jjE_yx,
        chi_jmat0_xy, dchi_jmat_xy,
        chi_jmat0_yx, dchi_jmat_yx
    )

def compute_chi(
    omegas,
    Gamma, mu_, invt, nodes, weights,
    thetas, tok_tilde_x, mat_tilde_x, tok_tilde_y, mat_tilde_y,
    energije,
    rho_tilde_factory,
    verbose=True,
    n_workers=None, #None: number of CPU cores, or specify an integer
    eps=1e-5, bubble="exact", s_sb=None
):
    ''' bubble="exact": accurate bubbles (precompute_Pi_all_exact, needs T > 0); "quadrature": previous
        Gauss-Legendre bubbles (nodes, weights, eps are only used then).
        'dchi_jjE' is the SB vertex correction chi_jrho0 Theta inv (chi_rhojE0 - s_sb).
        s_sb: None or (2, Nop) for x, y (TNS.s_sb). rho_tilde_factory must use the same channels as thetas
        (same include_hartree2). All results include the factor 2 for spin. '''
    omegas = np.asarray(omegas)
    N_om   = len(omegas)
    Nop    = len(thetas)
    n_channels = getattr(rho_tilde_factory, "n_channels", Nop)
    if n_channels != Nop:
        raise ValueError(f"rho_tilde_factory has {n_channels} channels but thetas has {Nop}; "
                         "use the same include_hartree2 for both")

    rho_tilde_cache = {}
    rho_tilde_lock = threading.Lock()

    def _worker(om_idx, om):
        result = compute_single_om_fused(
            om,
            Gamma, mu_, invt, nodes, weights,
            thetas, tok_tilde_x, mat_tilde_x, tok_tilde_y, mat_tilde_y,
            energije,
            rho_tilde_factory,
            rho_tilde_cache,   # <-- shared, persistent
            rho_tilde_lock,
            eps=eps, bubble=bubble, s_sb=s_sb
        )
        return om_idx, result

    chi0_arr      = np.zeros((N_om, Nop, Nop), dtype=np.complex128)
    chi_rpa_arr   = np.zeros((N_om, Nop, Nop), dtype=np.complex128)

    chi_jj0_arr_x   = np.zeros(N_om,             dtype=np.complex128)
    dchi_jj_arr_x   = np.zeros(N_om,             dtype=np.complex128)
    chi_jmat0_arr_x = np.zeros(N_om, dtype=np.complex128)
    chi_jjE0_arr_x = np.zeros(N_om, dtype=np.complex128)
    dchi_jmat_arr_x = np.zeros(N_om, dtype=np.complex128)
    dchi_jjE_arr_x = np.zeros(N_om, dtype=np.complex128)
    
    chi_jj0_arr_y   = np.zeros(N_om,             dtype=np.complex128)
    dchi_jj_arr_y   = np.zeros(N_om,             dtype=np.complex128)
    chi_jmat0_arr_y = np.zeros(N_om, dtype=np.complex128)
    chi_jjE0_arr_y = np.zeros(N_om, dtype=np.complex128)
    dchi_jmat_arr_y = np.zeros(N_om, dtype=np.complex128)
    dchi_jjE_arr_y = np.zeros(N_om, dtype=np.complex128)

    chi_jj0_arr_xy = np.zeros(N_om, dtype=np.complex128) 
    dchi_jj_arr_xy = np.zeros(N_om, dtype=np.complex128)
    chi_jj0_arr_yx = np.zeros(N_om, dtype=np.complex128)
    dchi_jj_arr_yx = np.zeros(N_om, dtype=np.complex128)

    chi_jjE0_arr_xy = np.zeros(N_om, dtype=np.complex128) 
    dchi_jjE_arr_xy = np.zeros(N_om, dtype=np.complex128)
    chi_jjE0_arr_yx = np.zeros(N_om, dtype=np.complex128)
    dchi_jjE_arr_yx = np.zeros(N_om, dtype=np.complex128)
    chi_jmat0_arr_xy = np.zeros(N_om, dtype=np.complex128) 
    dchi_jmat_arr_xy = np.zeros(N_om, dtype=np.complex128)
    chi_jmat0_arr_yx = np.zeros(N_om, dtype=np.complex128)
    dchi_jmat_arr_yx = np.zeros(N_om, dtype=np.complex128)

    t_total = time.time()

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(_worker, om_idx, om): om_idx
            for om_idx, om in enumerate(omegas)
        }

        with tqdm(total=N_om, desc="Progress:", disable=not verbose) as pbar:
            for future in as_completed(futures):
                om_idx, result = future.result()
                (
                    om, chi0, chi_rpa,
                    chi_jj0_x, dchi_jj_x,
                    chi_jjE0_x, dchi_jjE_x,
                    chi_jmat0_x, dchi_jmat_x,
                    chi_jj0_y, dchi_jj_y,
                    chi_jjE0_y, dchi_jjE_y,
                    chi_jmat0_y, dchi_jmat_y,
                    chi_jj0_xy, dchi_jj_xy,
                    chi_jj0_yx, dchi_jj_yx,
                    chi_jjE0_xy, dchi_jjE_xy,
                    chi_jjE0_yx, dchi_jjE_yx,
                    chi_jmat0_xy, dchi_jmat_xy,
                    chi_jmat0_yx, dchi_jmat_yx,
                ) = result
                chi0_arr[om_idx]      = chi0
                chi_rpa_arr[om_idx]   = chi_rpa

                chi_jj0_arr_x[om_idx]   = chi_jj0_x
                dchi_jj_arr_x[om_idx]   = dchi_jj_x
                chi_jjE0_arr_x[om_idx] = chi_jjE0_x
                dchi_jjE_arr_x[om_idx] = dchi_jjE_x
                chi_jmat0_arr_x[om_idx] = chi_jmat0_x
                dchi_jmat_arr_x[om_idx] = dchi_jmat_x
                
                chi_jj0_arr_y[om_idx]   = chi_jj0_y
                dchi_jj_arr_y[om_idx]   = dchi_jj_y
                chi_jjE0_arr_y[om_idx] = chi_jjE0_y
                dchi_jjE_arr_y[om_idx] = dchi_jjE_y
                chi_jmat0_arr_y[om_idx] = chi_jmat0_y
                dchi_jmat_arr_y[om_idx] = dchi_jmat_y

                chi_jj0_arr_xy[om_idx] = chi_jj0_xy
                dchi_jj_arr_xy[om_idx] = dchi_jj_xy
                chi_jj0_arr_yx[om_idx] = chi_jj0_yx
                dchi_jj_arr_yx[om_idx] = dchi_jj_yx
                chi_jjE0_arr_xy[om_idx] = chi_jjE0_xy
                dchi_jjE_arr_xy[om_idx] = dchi_jjE_xy
                chi_jjE0_arr_yx[om_idx] = chi_jjE0_yx
                dchi_jjE_arr_yx[om_idx] = dchi_jjE_yx
                chi_jmat0_arr_xy[om_idx] = chi_jmat0_xy
                dchi_jmat_arr_xy[om_idx] = dchi_jmat_xy
                chi_jmat0_arr_yx[om_idx] = chi_jmat0_yx
                dchi_jmat_arr_yx[om_idx] = dchi_jmat_yx
                pbar.update(1)

    results_x = {'chi0' : chi0_arr * 2.0,
               'chi' : chi_rpa_arr * 2.0,

               'chi_jj0' : chi_jj0_arr_x * 2.0,
               'dchi_jj' : dchi_jj_arr_x * 2.0,

               'chi_jjE0' : chi_jjE0_arr_x * 2.0,
               'chi_jmat0' : chi_jmat0_arr_x * 2.0,

               'dchi_jmat' : dchi_jmat_arr_x * 2.0,
               'dchi_jjE' : dchi_jjE_arr_x * 2.0}
    
    results_y = {'chi0' : chi0_arr * 2.0,
               'chi' : chi_rpa_arr * 2.0,

               'chi_jj0' : chi_jj0_arr_y * 2.0,
               'dchi_jj' : dchi_jj_arr_y * 2.0,

               'chi_jjE0' : chi_jjE0_arr_y * 2.0,
               'chi_jmat0' : chi_jmat0_arr_y * 2.0,

               'dchi_jmat' : dchi_jmat_arr_y * 2.0,
               'dchi_jjE' : dchi_jjE_arr_y * 2.0}
    
    results_xy = {
        'chi_jj0': chi_jj0_arr_xy * 2.0,
        'dchi_jj': dchi_jj_arr_xy * 2.0,
        'chi_jjE0': chi_jjE0_arr_xy * 2.0,
        'dchi_jjE': dchi_jjE_arr_xy * 2.0,
        'chi_jmat0': chi_jmat0_arr_xy * 2.0,
        'dchi_jmat': dchi_jmat_arr_xy * 2.0,
    }

    results_yx = {
        'chi_jj0': chi_jj0_arr_yx * 2.0,
        'dchi_jj': dchi_jj_arr_yx * 2.0,
        'chi_jjE0': chi_jjE0_arr_yx * 2.0,
        'dchi_jjE': dchi_jjE_arr_yx * 2.0,
        'chi_jmat0': chi_jmat0_arr_yx * 2.0,
        'dchi_jmat': dchi_jmat_arr_yx * 2.0,
    }
    return results_x, results_y, results_xy, results_yx

''' operator in band basis obtained from operator in orbital basis '''
def operator_tilde(op_bare, vecs):
    op_tilde = np.empty_like(op_bare, dtype=np.complex128)
    if len(op_tilde.shape) > 4:
        # this means there are multiple operators
        n_ops = op_tilde.shape[0]
        for n in range(n_ops):
            op_tilde[n] = np.einsum('jixy, jlxy, lmxy -> imxy', vecs.conj(), op_bare[n], vecs)
    else:
        op_tilde = np.einsum('jixy, jlxy, lmxy -> imxy', vecs.conj(), op_bare, vecs)
    return op_tilde

def find_flat_regime(omegas, chi_omega, window=10):
    """
    Find flattest window in dchi_domega, using sliding window in LOG omega space.
    Relative std (std/|mean|) is minimized in the flat region.
    """
    dchi_domega = np.gradient(chi_omega, omegas)
    n          = len(omegas)
    rel_std    = np.full(n, np.nan)

    for i in range(n - window):
        chunk      = dchi_domega[i : i + window]
        mean       = np.mean(chunk)
        std        = np.std(chunk)
        rel_std[i] = std / np.abs(mean)

    # Best window = minimum relative std
    best_start = np.nanargmin(rel_std)
    best_end   = best_start + window

    # Expand window outward as long as rel_std stays low
    threshold = rel_std[best_start] * 3   # allow 3x the minimum rel_std
    
    # expand left
    left = best_start
    while left > 0 and rel_std[left - 1] < threshold:
        left -= 1
    
    # expand right
    right = best_end
    while right < n - window and rel_std[right] < threshold:
        right += 1

    return left, right

def get_dc_coefficient(omegas, chi_imag, omega_cutoff=None):
    """
    Get DC coefficient (alpha = chi_imag / omega as omega -> 0)
    for log-spaced omega arrays using weighted linear regression.
    
    Fits: chi_imag = alpha * omega + beta * omega^3
    Weights = 1/omega to ensure equal contribution per decade.
    """
    
    # Select low-frequency window
    if omega_cutoff is None:
        log_min = np.log10(omegas.min())
        log_max = np.log10(omegas.max())
        omega_cutoff = 10 ** (log_min + 0.2 * (log_max - log_min))
    
    mask = omegas <= omega_cutoff
    w    = 1.0 / omegas[mask]          # weights: uniform per decade
    x    = omegas[mask]
    y    = chi_imag[mask]

    # Weighted least squares: chi_imag = alpha * omega + beta * omega^3
    # Design matrix
    A  = np.column_stack([x, x**3])
    Aw = A * w[:, None]                # apply weights to rows
    yw = y * w

    # Solve weighted normal equations
    coeffs, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
    alpha, beta = coeffs

    return alpha, beta

def find_DC_limit(omega0, chi_imag):
    left, right = find_flat_regime(omega0, chi_imag)
    return get_dc_coefficient(omega0[left:right], chi_imag[left:right])[0]
    
# ====== response and susceptibility obtained from simulation of a pulse ======

''' Gaussian pulse modulated by a cosine (in practice, however, I choose Omega=0, i.e. the pulse is a Gaussian ''' 
def A_pulz(t, A0, t0, sigma, Omega):
    return A0 * np.cos(Omega * t) * np.exp(-(t-t0)**2/(2*sigma**2))
@njit
def relax_rho(rho, rho_eq, dt, Gamma):
    decay = np.exp(-Gamma * dt)
    return rho_eq + decay * (rho - rho_eq)

''' expectation value of measure_operators when system is described by density matrix rho'''
@njit(parallel=True)
def measure(measure_operators, rho):
    # Ensure we handle the dimensions correctly
    # rho is (dim, dim, Ny, Nx)
    # measure_operators should be (Nop, dim, dim, Ny, Nx)
    dim, _, Ny, Nx = rho.shape
    Nop = measure_operators.shape[0]
    
    measurements_k = np.zeros((Nop, Ny, Nx), dtype=np.complex128)
    
    for m in prange(Ny):
        for n in range(Nx):
            # Local slice of density matrix
            rho_mn = rho[:, :, m, n]
            
            for u in range(Nop):
                # Now indexing exactly 5 dimensions
                op_mn = measure_operators[u, :, :, m, n]
                
                # Manual trace: Tr(rho * op) = sum_{i,j} rho_{ij} * op_{ji}
                val = 0.0 + 0.0j
                for i in range(dim):
                    for j in range(dim):
                        val += rho_mn[i, j] * op_mn[j, i]
                measurements_k[u, m, n] = val
                
    # Sum over k-space dimensions (Ny, Nx)
    measurements = np.zeros(Nop, dtype=np.complex128)
    for u in range(Nop):
        measurements[u] = np.sum(measurements_k[u])
        
    return measurements


def build_measure_operators(measure_providers, Kymesh, rho, geom, phases, g_ffts, a, b, U, V):
    ops = []
    for provider in measure_providers:
        if callable(provider):
            op1, op2, op3, op4 = provider(Kymesh, rho, geom, phases, g_ffts, a, b, U, V)
            op = op1 + op2 + op3 + op4
        else:
            op = provider
        if op.ndim == 3:
            op = op[np.newaxis, ...]
        ops.append(op)
    return np.concatenate(ops, axis=0)


def evolve_chunk(data_tuple):
    """
    Worker function to evolve a subset of k-points.
    data_tuple contains (H_chunk, rho_chunk, dt)
    """
    H_chunk, rho_chunk, dt = data_tuple
    n_k = H_chunk.shape[0]
    dim = H_chunk.shape[1]
    
    rho_next_chunk = np.empty_like(rho_chunk)
    
    for i in range(n_k):
        # 1. Diagonalize the Hamiltonian slice
        # Using eigh is safe and fast here
        w, v = np.linalg.eigh(H_chunk[i])
        
        # 2. Rotate rho into the eigenbasis: rho_eig = V^H @ rho @ V
        rho_eig = v.conj().T @ rho_chunk[i] @ v
        
        # 3. Apply phase evolution: rho_ab * exp(-i(Ea - Eb)dt)
        # We can use broadcasting for speed:
        # Construct a matrix of (Ea - Eb)
        energy_diff = w[:, None] - w[None, :]
        phase_matrix = np.exp(-1j * energy_diff * dt)
        rho_eig *= phase_matrix
        
        # 4. Rotate back to original basis: rho_next = V @ rho_eig @ V^H
        rho_next_chunk[i] = v @ rho_eig @ v.conj().T
        
    return rho_next_chunk

import time
from concurrent.futures import ProcessPoolExecutor
# Crucial: Prevent nested thread contention
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

def parallel_density_evolution(hamiltonian, rho, dt, executor, n_workers=8):
    """Evolves rho using a persistent executor to avoid process-spawning overhead."""
    h_chunks = np.array_split(hamiltonian, n_workers)
    rho_chunks = np.array_split(rho, n_workers)
    
    tasks = [(h_chunks[i], rho_chunks[i], dt) for i in range(n_workers)]
    results = list(executor.map(evolve_chunk, tasks))
    
    return np.concatenate(results)

def H_full(Ny, Nx, hop, fock, hartree):
    H = hop + fock
    for i in range(Ny):
        for j in range(Nx):
            H[:,:,i,j] += hartree
    return H

''' main function which propagates the system and measures observables (measure_provider)
upon application of a perturbation (generated by perturbation_operator)
* do_freeze=True means that Hartree-Fock is frozen to its equilibrium value, hence we observe no corrections, e.g., in current-current response
* do_freeze=False is the opposite; Hartree-Fock is dynamic, i.e. densities respond to perturbations, and in this response the vertex corrections are captured
'''
def simulate_pulz(Kymesh, Kxmesh, hop, rho, a, b, U, V, perturbation_operator, measure_provider,
                  A0, t0_pulse, sigma, Omega, dt, t_max, Gamma,
                  do_freeze, Ncorr, tol, geom, phases, g_ffts, show_print=True,
                  hartree_list=None):
    
    N_points = int(t_max/dt)
    Ny, Nx = Kymesh.shape
    Nk = Ny * Nx
    rho_eq = np.copy(rho)
    
    # Initialize timing and operators
    t_fock = t_hartree = t_evolve = t_measure = 0.0
    measure_operators_raw = build_measure_operators(measure_provider, Kymesh, rho, geom, phases, g_ffts, a, b, U, V)

    # Force it to be 5D: (Nop, dim, dim, Ny, Nx)
    if measure_operators_raw.ndim == 4:
        # Add the missing 'u' dimension at index 0
        measure_operators = measure_operators_raw[np.newaxis, :, :, :, :]
    else:
        measure_operators = measure_operators_raw

    measure_operators = np.ascontiguousarray(measure_operators, dtype=np.complex128)
    
    fock_eq = helpers.H_fock(Kxmesh, Nk, rho, a, V)
    hartree_eq = helpers.H_hartree(rho, Nk, U, V, hartree_list)

    f_max = np.max(np.abs(fock_eq))
    h_max = np.max(np.abs(hartree_eq))

    rho_expvals = np.zeros((N_points, measure_operators.shape[0]), dtype=np.complex128)
    
    # Start the persistent process pool
    with ProcessPoolExecutor(max_workers=8) as executor:
        for i in range(N_points):
            t_now = i * dt
            if show_print and i % 50 == 0:
                print(f"Progress: {i/N_points:.1%}", flush=True)

            A_t = A_pulz(t_now, A0, t0_pulse, sigma, Omega)
            A_half = A_pulz(t_now + dt/2, A0, t0_pulse, sigma, Omega)

            # The state at the start of the timestep
            rho_start = np.copy(rho)
            rho_guess = np.copy(rho)

            for corr_step in range(Ncorr):
                # 1. Obtain Mean Fields
                if do_freeze:
                    f0, h0 = fock_eq, hartree_eq
                    f1, h1 = fock_eq, hartree_eq
                else:
                    # Predictor stage Hamiltonian
                    start = time.perf_counter()
                    f0 = helpers.H_fock(Kxmesh, Nk, rho_guess, a, V)
                    t_fock += time.perf_counter() - start
                    
                    start = time.perf_counter()
                    h0 = helpers.H_hartree(rho_guess, Nk, U, V, hartree_list)
                    t_hartree += time.perf_counter() - start
                    
                    # For the corrector, we need the HF fields at the GUESSED next step
                    # We'll calculate f1, h1 after the first evolution
                
                # 2. Evolution Logic
                start = time.perf_counter()
                
                # Apply initial relaxation if Gamma > 0
                rho_to_evolve = relax_rho(rho_start, rho_eq, dt/2, Gamma) if Gamma != 0 else rho_start
                
                # Determine Hamiltonian for this iteration
                if corr_step == 0:
                    # Predictor: Use H(t)
                    H_eff = H_full(Ny, Nx, hop - A_t * perturbation_operator, f0, h0)
                else:
                    # Corrector: Use average H
                    H_eff = H_full(Ny, Nx, hop - A_half * perturbation_operator, 0.5*(f0+f1), 0.5*(h0+h1))

                # Flatten for parallel solver
                H_flat = np.ascontiguousarray(H_eff.transpose(2, 3, 0, 1).reshape(-1, 6, 6))
                rho_flat = np.ascontiguousarray(rho_to_evolve.transpose(2, 3, 0, 1).reshape(-1, 6, 6))
                
                # Solve on worker processes
                rho_new_flat = parallel_density_evolution(H_flat, rho_flat, dt, executor)
                rho_new = rho_new_flat.reshape(Ny, Nx, 6, 6).transpose(2, 3, 0, 1)

                # Final relaxation
                if Gamma != 0:
                    rho_new = relax_rho(rho_new, rho_eq, dt/2, Gamma)
                
                t_evolve += time.perf_counter() - start

                # 3. Convergence Check
                err = np.max(np.abs(rho_new - rho_guess))
                rho_guess = rho_new

                if not do_freeze:
                    # Update fields for the next corrector iteration
                    f1 = helpers.H_fock(Kxmesh, Nk, rho_guess, a, V)
                    h1 = helpers.H_hartree(rho_guess, Nk, U, V, hartree_list)

                if err < tol:
                    break
            
            # Step complete
            rho = rho_guess

            # 4. Measurement
            start = time.perf_counter()
            rho_clean = np.ascontiguousarray(rho, dtype=np.complex128)
            rho_expvals[i] = measure(measure_operators, rho_clean) 
            t_measure += time.perf_counter() - start

    times = {'fock': t_fock, 'hartree': t_hartree, 'evolve': t_evolve, 'measure': t_measure}
    return dt * np.arange(N_points), rho_expvals, times

''' susceptibility obtained from temporal response, using Fourier transform. window exp(-eta*t) is applied '''
def susceptibility(time, signal, probe, eta, omega_cut, Nk):
    dt = time[1] - time[0]
    window = np.exp(- eta * time)
    
    signal_omega = np.fft.fft((signal - signal[0]) * window * dt) / Nk
    probe_omega = np.fft.fft(probe * window * dt)

    omega = 2*np.pi*np.fft.fftfreq(len(time), d=dt)

    pos = (omega > 0) * (omega < omega_cut)
    omega = omega[pos]
    signal_omega = signal_omega[pos]
    probe_omega = probe_omega[pos]

    return omega, signal_omega, probe_omega

''' optical conductivity calculated from susceptibility obtained from temporal response'''
def optical_conductivity(time, signal, probe, eta, omega_cut, Nk):
    omega, signal_omega, probe_omega = susceptibility(time, signal, probe, eta, omega_cut, Nk)
    sigma_omega = signal_omega / (-1j * omega * probe_omega)

    return omega, sigma_omega.real

def integral_omega(integrand, omega):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(integrand.real, omega)
    else:
        return np.trapz(integrand.real, omega)

def to_scalar_if_single(x):
    x = np.asarray(x)
    if x.size == 1:
        return float(x.item())
    return x

def Seebeck_matrix(L11_matrix, L12_matrix, Ts):
    nT = len(Ts)
    seebeck = np.zeros(L11_matrix.shape)
    if L11_matrix.ndim == 4:
        N_gamma = L11_matrix.shape[1]
        for i in range(nT):
            for j in range(N_gamma):
                seebeck[i,j] = -1/Ts[i] * LA.inv(L11_matrix[i,j]) @ L12_matrix[i,j]
    else:
        N_gamma = 1
        for i in range(nT):
            seebeck[i] = -1/Ts[i] * LA.inv(L11_matrix[i]) @ L12_matrix[i]
    return seebeck

def Seebeck_naive(L11_matrix, L12_matrix, Ts):
    Ts = np.array(Ts)
    nT = len(Ts)
    if L11_matrix.ndim == 4:
        N_gamma = L11_matrix.shape[1]
        seebeck = np.zeros((nT, N_gamma, 2))
        L11x = L11_matrix[:,:,0,0]
        L12x = L12_matrix[:,:,0,0]
        L11y = L11_matrix[:,:,1,1]
        L12y = L12_matrix[:,:,1,1]
        for j in range(N_gamma):
            seebeck[:,j,0] = -L12x[:,j] / L11x[:,j] / Ts
            seebeck[:,j,1] = -L12y[:,j] / L11y[:,j] / Ts
    else:
        N_gamma = 1
        seebeck = np.zeros((nT, 2))
        L11x = L11_matrix[:,0,0]
        L12x = L12_matrix[:,0,0]
        L11y = L11_matrix[:,1,1]
        L12y = L12_matrix[:,1,1]
        seebeck[:,0] = -L12x / L11x / Ts
        seebeck[:,1] = -L12y / L11y / Ts
    return seebeck