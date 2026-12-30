function srf = circular_sector(R, angle)
% CIRCULAR_SECTOR  Sector of radius R and given angle (between pi/2 and pi).
%   Ruled surface between the two straight sides, joined at the center, and the arc.
  if nargin < 1, R = 4; end
  if nargin < 2, angle = 2*pi/3; end
  arc   = nrbcirc(R, [0 0], 0, angle);
  sides = nrbmak([R 0 R*cos(angle); 0 0 R*sin(angle)], [0 0 0.5 1 1]);
  srf = nrbruled(sides, arc);
end
