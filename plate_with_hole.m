function srf = plate_with_hole(L, R)
% PLATE_WITH_HOLE  Quarter of a square plate of side 2L with a hole of radius R.
%   Ruled surface between the outer corner and the arc of the hole. The arc is
%   an exact circle, not an approximation: this is what the weights are for.
  if nargin < 1, L = 4; end
  if nargin < 2, R = 1; end
  outer = nrbmak([0 -L -L; L L 0; 0 0 0], [0 0 0.5 1 1]);
  hole  = nrbcirc(R, [0 0 0], pi/2, pi);
  srf = nrbruled(outer, hole);
end
