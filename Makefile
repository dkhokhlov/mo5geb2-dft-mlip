# Makefile for the Mo5GeB2 DFT + MLIP pipeline.
#
# Targets mirror the README runbook. Environment prefixes bake in the
# settings that are easy to forget:
#   - MACE runs CPU-only (Quadro P1000 / sm_61 is too old for PyTorch
#     sm_70+), so CUDA is hidden and OMP/MKL threads are pinned to NPROC.
#   - GPAW parallelism comes from MPI; CUDA is hidden for parity.
#
# Override NPROC to match your core count, e.g.  make phonons NPROC=48.
# Do not run `make -j` for `all`: the phonon stage reads N(Ef) from the
# DOS output that the DFT stage produces.

NPROC   ?= 96
PREFIX  ?= mo5geb2
PY      ?= .venv/bin/python
MPI     ?= mpirun -np $(NPROC) --use-hwthread-cpus

# MACE: CPU-only, all threads.
MACE_ENV := CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$(NPROC) MKL_NUM_THREADS=$(NPROC)
# GPAW: CPU-only, MPI drives parallelism.
GPAW_ENV := CUDA_VISIBLE_DEVICES=""

.PHONY: all dft scf dos bands phonons phonons-221 plot mlip smoke verify clean

all: dft phonons plot

# ---- DFT (GPAW, MPI) ----

# Full run: SCF + DOS + band structure (~12 min on 96 threads).
dft:
	$(GPAW_ENV) $(MPI) $(PY) -u mo5geb2_dft.py --prefix $(PREFIX)

# SCF only: ground state -> results/$(PREFIX)/$(PREFIX)_gs.gpw
scf:
	$(GPAW_ENV) $(MPI) $(PY) -u mo5geb2_dft.py --skip-dos --skip-bands --prefix $(PREFIX)

# DOS only: restart from saved ground state.
dos:
	$(GPAW_ENV) $(MPI) $(PY) -u mo5geb2_dft.py --skip-scf --skip-bands --prefix $(PREFIX)

# Bands only: restart from saved ground state.
bands:
	$(GPAW_ENV) $(MPI) $(PY) -u mo5geb2_dft.py --skip-scf --skip-dos --prefix $(PREFIX)

# ---- MLIP phonons (MACE-MP-0, CPU) ----

# 1x1x1 supercell: reproduces lambda=0.646, omega_log=278 K (~45 sec).
phonons:
	$(MACE_ENV) $(PY) -u mo5geb2_phonons.py --prefix $(PREFIX)

# 2x2x1 refinement.  SEPARATE prefix: ASE Phonons caches forces in the
# prefix directory, so reusing $(PREFIX) would silently reload 1x1x1 forces.
# This REFINES the reported numbers (omega_log=269 K, lambda=0.653).
phonons-221:
	$(MACE_ENV) $(PY) -u mo5geb2_phonons.py --supercell 2 2 1 \
	    --prefix $(PREFIX)_221 --n-ef 21.6

# ---- Plots and smoke tests ----

plot:
	$(PY) mo5geb2_plot.py --prefix $(PREFIX)

# ASCII only (no matplotlib needed) — quick check of DOS + band crossings.
verify:
	$(PY) mo5geb2_plot.py --prefix $(PREFIX) --ascii-only

mlip:
	$(MACE_ENV) $(PY) -u mo5geb2_mlip.py

smoke:
	$(MACE_ENV) $(PY) -u h2o_mlip.py

# ---- Housekeeping ----

# Remove phonon force caches and repro runs.  Keeps canonical results/
# PNGs and .gpw ground states.
clean:
	rm -rf results/$(PREFIX)/$(PREFIX)_phonon results/$(PREFIX)_221
	rm -rf results/*_repro
