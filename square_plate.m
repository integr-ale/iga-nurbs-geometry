function srf = square_plate(L)
% SQUARE_PLATE  Square [-L,0] x [0,L] as a bilinear Coons patch.
  if nargin < 1, L = 4; end
  left   = nrbline([-L 0], [-L L]);
  right  = nrbline([ 0 0], [ 0 L]);
  bottom = nrbline([-L 0], [ 0 0]);
  top    = nrbline([-L L], [ 0 L]);
  srf = nrbcoons(bottom, top, left, right);
end
