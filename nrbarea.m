function [area, detmin] = nrbarea(srf, n)
% NRBAREA  Area of a plane NURBS surface, by Gauss quadrature on each knot span.
%   detmin is the smallest Jacobian determinant at the quadrature points, signed
%   with the orientation of the surface. Positive means the map does not fold there.
  if nargin < 2, n = 12; end
  k = 1:n-1;  b = k ./ sqrt(4*k.^2 - 1);
  [V, D] = eig(diag(b, 1) + diag(b, -1));
  x = diag(D)';  w = 2*V(1,:).^2;
  [u, wu] = rule(unique(srf.knots{1}), x, w);
  [v, wv] = rule(unique(srf.knots{2}), x, w);
  [~, jac] = nrbdeval(srf, nrbderiv(srf), {u, v});
  J = squeeze(jac{1}(1,:,:).*jac{2}(2,:,:) - jac{1}(2,:,:).*jac{2}(1,:,:));
  s = wu * J * wv';
  area = abs(s);
  detmin = min(J(:) * sign(s));
end

function [p, q] = rule(knots, x, w)
  p = [];  q = [];
  for i = 1:numel(knots)-1
    h = (knots(i+1) - knots(i)) / 2;
    p = [p, knots(i) + h*(x + 1)];
    q = [q, h*w];
  end
end
