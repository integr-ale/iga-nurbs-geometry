function srf = rounded_plate(L, R)
% ROUNDED_PLATE  Rectangle [-L,0] x [-R,R] closed by a half disc of radius R.
  if nargin < 1, L = 4; end
  if nargin < 2, R = 2; end
  side = nrbline([-L -R], [-L R]);
  arc  = nrbcirc(R, [0 0], 3*pi/2, pi/2);
  srf = nrbruled(side, arc);
end
