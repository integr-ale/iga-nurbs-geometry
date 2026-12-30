% PLOT_ALL  Draws every geometry: parameter lines, control net, control points.
if exist('OCTAVE_VERSION', 'builtin'), pkg load nurbs; end

names = {'square_plate', 'plate_with_hole', 'rounded_plate', 'circular_sector', 'rounded_corner'};
t = linspace(0, 1, 11);  s = linspace(0, 1, 81);
fig = figure('Position', [0 0 1500 330], 'Color', 'w');
for i = 1:numel(names)
  axes('Position', [(i-1)/5+.008 .03 .184 .82]);  hold on;
  g = feval(names{i});
  c = g.coefs;
  if iscell(g.knots)
    p = nrbeval(g, {t, s});  q = nrbeval(g, {s, t});
    plot(squeeze(p(1,:,:))', squeeze(p(2,:,:))', 'Color', [.1 .45 .7]);
    plot(squeeze(q(1,:,:)),  squeeze(q(2,:,:)),  'Color', [.1 .45 .7]);
    X = squeeze(c(1,:,:)./c(4,:,:));  Y = squeeze(c(2,:,:)./c(4,:,:));
    plot(X, Y, 'r--');  plot(X', Y', 'r--');
  else
    p = nrbeval(g, s);  plot(p(1,:), p(2,:), 'Color', [.1 .45 .7], 'LineWidth', 2);
    X = c(1,:)./c(4,:);  Y = c(2,:)./c(4,:);  plot(X, Y, 'r--');
  end
  plot(X(:), Y(:), 'r.', 'MarkerSize', 12);
  axis equal;  axis off;  title(strrep(names{i}, '_', ' '));
end
print(fig, 'figure.png', '-dpng', '-r110');
