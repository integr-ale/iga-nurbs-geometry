# NURBS geometries for isogeometric analysis

From a numerical analysis project on isogeometric analysis (IGA). In IGA the
splines that describe a shape are also the basis in which the equation on that
shape is solved, so the first step is to write the domain exactly. NURBS can do
this for circles, which polynomials cannot.

![The five geometries with their control nets](figure.png)

The Octave functions below are the geometry step only. Solvers built on the same
idea are in [`maxwell-torus/`](maxwell-torus), in Python: Maxwell's equations in
3D on a tokamak-shaped torus, chaotic field lines, and a turbulent plasma. The
method is explained in [this PDF](maxwell-torus/paper/maxwell-torus.pdf).

![Field lines at the edge of a tokamak](maxwell-torus/paper/figures/field_lines.png)

## Geometries

| Function | Shape | Construction |
|---|---|---|
| `square_plate(L)` | square | Coons patch on four lines |
| `plate_with_hole(L, R)` | quarter of a plate with a circular hole | ruled surface, outer corner to arc |
| `rounded_plate(L, R)` | rectangle closed by a half disc | ruled surface, side to arc |
| `circular_sector(R, angle)` | circular sector | ruled surface, two sides to arc |
| `rounded_corner()` | right angle turned smoothly | quartic B-spline curve, C³ at its knot |

## Run

In GNU Octave with the `nurbs` package, or in MATLAB with the NURBS toolbox on
the path (tested in Octave only):

```matlab
check_geometry   % areas against the exact values, and no folds
plot_all         % the figure above
```

`check_geometry` integrates the Jacobian with Gauss quadrature on each knot
span. The four areas agree with the exact ones to about 1e-15.

Two of the maps are singular on the boundary, which matters if you use them in a
solver: in `circular_sector` the sides meet the arc at both ends, and in
`rounded_plate` the arc is tangent to the long sides. The Jacobian determinant is
zero at those points and positive inside.

The scripts as first written are in `original/`.
