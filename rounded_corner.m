function crv = rounded_corner()
% ROUNDED_CORNER  Quartic B-spline that turns a right angle smoothly.
%   One simple interior knot, so the curve is C^3 there.
  crv = nrbmak([ 2 -1.5 -2 -2   -2 -2; ...
                -2 -2   -2 -1.5  0  2], [0 0 0 0 0 0.5 1 1 1 1 1]);
end
