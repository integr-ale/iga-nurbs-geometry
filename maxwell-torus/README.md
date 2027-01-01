# Maxwell on a torus, with isogeometric analysis

A 3D isogeometric solver for Maxwell's equations on toroidal domains, written
from scratch in Python (NumPy and SciPy). It computes two things on a
tokamak-sized torus: the static magnetic field between plasma and wall, and the
resonant modes of an empty chamber.

![Field line, poloidal field and lowest cavity mode](tokamak.png)

## The idea

Maxwell's equations live on the de Rham complex

    H1 --grad--> H(curl) --curl--> H(div) --div--> L2

and a discretisation is safe when it reproduces the whole complex, not just each
space. Splines do this naturally, because the derivative of a spline of degree p
is a spline of degree p-1. Mixing the two degrees gives four spaces for which
curl grad = 0 and div curl = 0 hold exactly: grad, curl and div become matrices
with entries 0, 1 and -1. These see only the topology. The shape of the torus
enters only through the mass matrices.

Two consequences can be read off the matrices:

- **The Betti numbers are ranks.** A solid torus has b1 = 1. The gap between
  plasma and wall is T² x I and has b1 = 2.
- **Those are the currents.** In a region without current, a static B tangent to
  the boundary is a harmonic 1-form, so b1 numbers fix it. In the gap they are
  its two circulations: by Ampère's law, the coil current and the plasma current.

## Results

`python validate.py`, on a torus with square section, where the answers are known:

![Convergence and spectrum against exact results](validation.png)

- The harmonic field converges to 1/R with order p (degrees 1, 2, 3).
- k² of the TE11 mode converges with order 2p to the root of the Bessel equation.
- Below k² = 16 there are 14 exact modes and the solver finds 14, all within 0.3 %
  on a coarse mesh. Using the same splines for all three components of E, on the
  same mesh, gives 137.

`python tokamak.py`, with major radius 6.2 m, minor radius 2 m, 5.3 T and 15 MA
(close to ITER):

- The energy of the poloidal field is bracketed by the 3D solution from above and
  by an unrelated 2D problem from below; the two agree to 2e-8.
- The safety factor on the plasma surface is q = 2.650.
- The lowest mode of the D-shaped chamber is at 21.507 MHz. A 2D problem on a fine
  mesh gives 21.5075 and the 3D solver 21.5066.

## What it does not do

There is no plasma model. The plasma surface is given, and the wall is a perfect
conductor shaped like it, so the q above is that of an idealised vacuum field and
not a prediction for a real machine. Finding the plasma shape from its pressure
and current is the Grad-Shafranov equation, the natural next step.

The chamber has four true corners. A smooth D needs either a polar axis or
several patches, which are not implemented. At the two wide corners the field is
less regular, so convergence there is slower than on the square section.

## Files

| File | Content |
|---|---|
| `derham.py` | splines, the complex, mass matrices, Betti numbers, harmonic fields, cavity modes |
| `geometry.py` | exact NURBS circle, square and D-shaped sections, plasma-wall gap |
| `exact.py` | exact spectrum of the square-section torus |
| `validate.py`, `tokamak.py` | the two experiments and their figures |
| `test_maxwell.py` | seven checks, a few seconds |

    pip install -r requirements.txt
    python -m pytest
    python validate.py     # about a minute
    python tokamak.py      # about half a minute

## Background

A. Buffa, G. Sangalli and R. Vázquez introduced spline complexes for
electromagnetism; D. N. Arnold, R. S. Falk and R. Winther's finite element
exterior calculus explains why preserving the complex is what matters.
