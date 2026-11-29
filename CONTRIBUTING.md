# Contributing to Schrödinger Equation Solver

Thank you for contributing to the **Schrödinger Equation Solver** project.

## Scientific & Engineering Standards
1. **Scientific Correctness First:** Never trade physical accuracy or numerical reliability for convenience or visual polish.
2. **Separation of Concerns:** Keep physics models, numerical discretization, solvers, verification, visualization, and orchestration strictly decoupled.
3. **No Silent Mutation:** Verification, diagnostics, and visualization routines must never silently modify solver outputs or coerce unphysical states into valid states.
4. **Honest Classification:** Distinguish analytical verification, numerical cross-validation, and physical consistency checks. Never claim experimental validation without experimental data.
5. **Backward Compatibility:** Preserve all existing 1D, 2D, and 3D public APIs and verify all regression tests pass.
6. **Optional Dependencies Stay Optional:** Core CPU solvers must run with only `numpy`, `scipy`, and `sympy`. Guard optional imports (`matplotlib`, `plotly`, `h5py`, `numba`, `cupy`).

## Development Setup
```bash
git clone [https://github.com/debo-flow/Schrodinger-Equation-Solver.git](https://github.com/debo-flow/Schrodinger-Equation-Solver.git)
cd Schrodinger-Equation-Solver
pip install -e ".[dev]"
pytest
```

## Pull Request Checklist
- [ ] Type hints and clear docstrings added for all public classes and methods.
- [ ] Independent analytical or high-precision reference tests added for new physics/numerical code.
- [ ] All existing tests across `tests/` pass locally with `pytest`.
- [ ] Documentation updated in `docs/` and `README.md` without documenting unimplemented features.
