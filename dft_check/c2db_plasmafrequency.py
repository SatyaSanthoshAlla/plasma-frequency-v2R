"""C2DB-style 2D intraband plasma frequency with GPAW (PBE).

Reproduces the asr.gs + asr.plasmafrequency recipe used to build C2DB
(ASR 0.4.1, asr/plasmafrequency.py), adapted to the current GPAW API:

  1. Ground state: PW 800 eV, PBE, Gamma-centred k-mesh of density 12 /Å^-1,
     Fermi-Dirac 0.05 eV.
  2. Non-self-consistent run on a denser Gamma-centred mesh
     (density 20 /Å^-1, each in-plane size rounded UP to a multiple of 6).
  3. Drude (intraband) plasma-frequency tensor with tetrahedron integration,
     2D Coulomb truncation, ecut = 1 eV (only the q->0 head is needed).
  4. 2D plasma frequency: w_p,2D = sqrt(w_p,3D^2 * L / 2)  [eV Å^0.5],
     L = cell height. As in ASR, x and y are the EIGENVALUES of the 2x2
     in-plane tensor in ascending order, so C2DB's "x" is always <= "y".

Usage (any number of MPI ranks):
    mpiexec -n 32 gpaw python -- c2db_plasmafrequency.py STRUCTURE.cif \
        [--tag NAME] [--nbands N] [--spinpol] [--ecut 800] [--symprec 0.03]

STRUCTURE can be any ASE-readable file (C2DB CIF or structure.json).
Outputs  <tag>_plasma.json  with the tensor and w_p,x / w_p,y.

--nbands: bands in the dense non-SCF step. ASR uses 2 x n_valence; the
intraband term only needs the bands that cross E_F, so a smaller number
(e.g. n_valence/2 + 20) gives the same answer for much less cost.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from ase.calculators.calculator import kpts2sizeandoffsets
from ase.io import read
from ase.units import Bohr, Hartree
from gpaw import GPAW
from gpaw.mpi import world
from gpaw.response.df import DielectricFunction


def parprint(*a, **k):
    if world.rank == 0:
        print(*a, flush=True, **k)


def shift_origin_for_symmetry(atoms):
    """GPAW uses symmorphic operations only. Put an atom at the in-plane
    origin (and optionally at z = c/2) so the most point operations survive."""
    from gpaw.new.symmetry import create_symmetries_object

    def nsym(at):
        return len(create_symmetries_object(at).rotation_scc)

    best, nbest = atoms, nsym(atoms)
    spos = atoms.get_scaled_positions(wrap=False)
    for i in range(len(atoms)):
        for centre_z in (False, True):
            shift = -spos[i].copy()
            shift[2] = 0.5 - spos[i, 2] if centre_z else 0.0
            trial = atoms.copy()
            trial.set_scaled_positions(spos + shift)
            n = nsym(trial)
            if n > nbest:
                best, nbest = trial, n
    parprint(f'symmorphic point operations used by GPAW: {nbest}')
    return best


def dense_kpts(atoms, density):
    """ASR's get_kpts_size: in-plane sizes rounded up to multiples of 6."""
    size, _ = kpts2sizeandoffsets(atoms=atoms, density=density)
    size = list(size)
    size[2] = 1
    for i in range(2):
        if size[i] % 6 != 0:
            size[i] = 6 * (size[i] // 6 + 1)
    return {'size': size, 'gamma': True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('structure')
    p.add_argument('--tag', default=None)
    p.add_argument('--ecut', type=float, default=800.0)
    p.add_argument('--gs-density', type=float, default=12.0)
    p.add_argument('--nscf-density', type=float, default=20.0)
    p.add_argument('--nbands', type=int, default=None,
                   help='bands in non-SCF step (default: 2 x n_valence, as ASR)')
    p.add_argument('--extra-bands', type=int, default=None,
                   help='non-SCF bands = ceil(n_valence/2) + this (overrides --nbands)')
    p.add_argument('--symprec', type=float, default=0.03,
                   help='spglib tolerance (Å) to re-symmetrise the input; 0 = off')
    p.add_argument('--spinpol', action='store_true',
                   help='spin-polarised run (use for magnetic C2DB entries)')
    args = p.parse_args()

    tag = args.tag or Path(args.structure).stem
    atoms = read(args.structure)
    atoms.pbc = [True, True, False]
    if args.symprec > 0:
        # C2DB CIF exports carry ~0.01 Å noise that breaks the point group;
        # restoring it cuts the irreducible k-points (and cost) ~6-12x.
        from ase.spacegroup.symmetrize import refine_symmetry
        refine_symmetry(atoms, symprec=args.symprec, verbose=False)
        atoms = shift_origin_for_symmetry(atoms)
    if args.spinpol:
        atoms.set_initial_magnetic_moments([1.0] * len(atoms))

    if world.rank == 0:
        atoms.write(f'{tag}_structure.json', parallel=False)
    t0 = time.time()
    gs_gpw = f'{tag}_gs.gpw'
    if not Path(gs_gpw).is_file():
        calc = GPAW(mode={'name': 'pw', 'ecut': args.ecut},
                    xc='PBE',
                    kpts={'density': args.gs_density, 'gamma': True},
                    occupations={'name': 'fermi-dirac', 'width': 0.05},
                    spinpol=args.spinpol,
                    txt=f'{tag}_gs.txt')
        atoms.calc = calc
        atoms.get_potential_energy()
        calc.write(gs_gpw)
    parprint(f'[{time.time() - t0:8.0f} s] ground state done')

    es_gpw = f'{tag}_es_plasma.gpw'
    if not Path(es_gpw).is_file():
        calc = GPAW(gs_gpw, txt=None)
        nval = calc.get_number_of_electrons()
        nbands = args.nbands or int(round(2 * nval))
        if args.extra_bands is not None:
            nbands = int(np.ceil(nval / 2)) + args.extra_bands
        kpts = dense_kpts(calc.atoms, args.nscf_density)
        parprint(f'non-SCF: kpts {kpts["size"]}, nbands {nbands}, '
                 f'n_valence {nval}')
        nscf = calc.fixed_density(kpts=kpts, nbands=nbands,
                                  convergence={'bands': -max(4, nbands // 10)},
                                  update_fermi_level=True,
                                  txt=f'{tag}_es_plasma.txt')
        nscf.get_potential_energy()
        nscf.write(es_gpw, 'all')
    parprint(f'[{time.time() - t0:8.0f} s] dense non-SCF done')

    df = DielectricFunction(es_gpw,
                            frequencies={'type': 'nonlinear',
                                         'domega0': 0.2},
                            eta=0.05, ecut=1, rate=0.1,
                            truncation='2D',
                            integrationmode='tetrahedron integration',
                            intraband=True,
                            txt=f'{tag}_df.txt')
    ext = df.chi0calc.chi0_opt_ext_calc
    drude = ext.drude_calc.calculate(ext.wd, ext.rate)
    wp2_vv = drude.plasmafreq_vv.real          # Hartree^2, includes 4*pi
    parprint(f'[{time.time() - t0:8.0f} s] Drude tensor done')

    L = atoms.cell[2, 2] / Bohr
    wp2_v = np.linalg.eigvalsh(wp2_vv[:2, :2])  # ascending, as ASR
    wp2d_v = np.sqrt(np.clip(wp2_v, 0, None) * L / 2) * Hartree * Bohr**0.5
    diag = np.sqrt(np.clip(np.diag(wp2_vv)[:2], 0, None) * L / 2) \
        * Hartree * Bohr**0.5

    out = {'structure': str(args.structure),
           'settings': vars(args),
           'cell_height_A': float(atoms.cell[2, 2]),
           'plasmafreq_vv_Ha2': wp2_vv.tolist(),
           'plasmafreq_3D_eV_diag': (np.sqrt(np.clip(np.diag(wp2_vv), 0, None))
                                     * Hartree).tolist(),
           'plasmafrequency_x': float(wp2d_v[0]),
           'plasmafrequency_y': float(wp2d_v[1]),
           'plasmafrequency_xx_diag': float(diag[0]),
           'plasmafrequency_yy_diag': float(diag[1]),
           'units': 'eV Å^0.5 (x,y = ascending eigenvalues, as C2DB)',
           'wall_time_s': time.time() - t0}
    if world.rank == 0:
        with open(f'{tag}_plasma.json', 'w') as fd:
            json.dump(out, fd, indent=2)
    parprint(json.dumps({k: out[k] for k in
                         ('plasmafrequency_x', 'plasmafrequency_y')}))


if __name__ == '__main__':
    main()
