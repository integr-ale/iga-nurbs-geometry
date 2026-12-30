% CHECK_GEOMETRY  Compares each surface with its exact area and looks for folds.
if exist('OCTAVE_VERSION', 'builtin'), pkg load nurbs; end

cases = {'square_plate',    16
         'plate_with_hole', 16 - pi/4
         'rounded_plate',   16 + 2*pi
         'circular_sector', 16*pi/3};
for i = 1:size(cases, 1)
  [a, d] = nrbarea(feval(cases{i,1}));
  err = abs(a - cases{i,2}) / cases{i,2};
  fprintf('%-16s area %.10f  relative error %.1e  min det %.3f\n', cases{i,1}, a, err, d);
  assert(err < 1e-8 && d > 0);
end

p = nrbeval(nrbcirc(1, [0 0 0], pi/2, pi), linspace(0, 1, 101));
assert(max(abs(hypot(p(1,:), p(2,:)) - 1)) < 1e-14);
disp('all checks passed');
