# Maxwell on a torus, with isogeometric analysis

3D isogeometric solvers on tokamak-shaped domains, written from scratch in
Python: Maxwell's equations, the chaotic field lines that appear when the
symmetry is broken, and a turbulent plasma in the same geometry.

**[Read the explanation (PDF)](paper/maxwell-torus.pdf)**: how the method works,
what each ripple term does, the results and their limits.

| Field lines at the edge, coils on | Turbulent plasma |
|---|---|
| ![Field lines and coils](paper/figures/field_lines.png) | ![Turbulent plasma](paper/figures/plasma.png) |

## The idea

The derivative of a spline of degree p is a spline of degree p-1. Mixing the two
degrees gives four spaces

    H1 --grad--> H(curl) --curl--> H(div) --div--> L2

on which curl grad = 0 and div curl = 0 hold exactly: grad, curl and div become
matrices with entries 0, 1 and -1. Topology lives in those matrices, geometry
only in the mass matrices. Cavities get no spurious modes, and magnetic fields
have no divergence that could act as friction on their field lines.

## Results

**Checks against exact solutions** (`validate.py`, `tokamak.py`). The static field
converges to 1/R with order p, and cavity eigenvalues with order 2p. Below
k² = 16 there are 14 modes: the solver finds 14, while equal degrees give 137.

![Convergence and spectrum](validation.png)

**A helical ripple of the wall** (`chaos.py`). Surfaces with rational q break into
islands, whose width grows like the square root of the ripple, and then into
chaos. The divergence stays near 1e-16.

![Islands and chaos](chaos.gif)

**An X-point plasma with 27 ITER-like coils** (`equilibrium.py`, `elm_coils.py`,
`edge.py`). The coil field matches Biot-Savart to 0.1 % inside the plasma edge.
The layer that loses field lines grows from the outer 2 % of the flux at 15 kAt
to 19 % at 90 kAt. The best coil phases agree with published ones; the current
needed to meet the usual overlap criterion is higher (75 against 35-50 kAt).

![Current scan](edge.png)

**Edge turbulence** (`plasma.py`, `regimes.py`). Two equations, for density and
electric potential. With a steep density step, fingers peel off the outer side;
7.5 times more conduction along the field cuts the leak to about 5 %. Switching
the coils on adds a fixed pattern but hardly changes the leak.

## Interactive 3D pages

`viewer/` (field lines against coil current) and `plasma-viewer/` (the plasma in
four regimes) need a local server and a connection for the three.js library:

    cd plasma-viewer && python -m http.server     # then open the address shown

## Run

    pip install -r requirements.txt
    python -m pytest                     # 13 checks, about half a minute
    python validate.py                   # about a minute
    python tokamak.py                    # about half a minute
    python chaos.py                      # a few minutes
    python edge.py                       # about six minutes
    python regimes.py turbulent runs     # about fifteen minutes, writes to runs/

`runs/` must exist. `regimes.py` takes a last argument, the `_last.npz` of another
run to start from. In the results, `hot` and `turbulent` started from earlier
developed states, and `coils` and `control` from the end of `hot`.
`plasma_export.py` turns runs into data for the page.

## Files

| File | Content |
|---|---|
| `derham.py` | splines, the complex, mass matrices, Betti numbers, harmonic fields, cavity modes |
| `geometry.py`, `exact.py` | toroidal maps with the exact NURBS circle; exact cavity spectrum |
| `chaos.py`, `chaos3d.py` | helical wall ripple, in section and in 3D |
| `equilibrium.py` | Grad-Shafranov equilibrium with an X-point |
| `elm_coils.py`, `edge.py` | coil field, islands, field-line tracing, current scan |
| `plasma.py`, `regimes.py`, `plasma_export.py` | turbulence model, its runs, data for the page |
| `validate.py`, `tokamak.py`, `animate.py` | checks, vacuum field and cavity modes, their animation |
| `test_maxwell.py`, `test_plasma.py` | the 13 checks |
| `paper/` | the PDF, its LaTeX source and figures |

## Limits

- The plasma does not react to the coils in the field-line study, and the height
  and radius of the coils are approximate.
- In the plasma model temperature is constant, the magnetic field is fixed, and
  the ion scale is about 60 times too large. The runs were not repeated on a finer
  mesh, so the percentages are indicative.
- The magnetic axis is not included in the domains with a smooth section.

References are in the PDF.
