# Converted Numerical Methods Codes

These Python scripts were converted from MATLAB/Octave `.m` files.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python linear_advection.py
python diffusion_equation.py
python burgers_equation.py
python finite_difference_scheme.py
python iterative_methods.py
python multidimensional_diffusion.py
python von_neumann_analysis.py
```

## Notes

- The scripts use NumPy for array operations and Matplotlib for plotting.
- Periodic boundary conditions are handled with `np.roll` where appropriate.
- In `finite_difference_scheme.py`, the second-derivative stencil was corrected to the standard fourth-order centered formula because the uploaded MATLAB coefficients produced a non-convergent result.
