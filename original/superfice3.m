line=nrbline([-4 -2], [-4 2]);
nrbctrlplot(line);
hold on
circ=nrbcirc(2,[0 0],3/2*pi,pi/2);
nrbctrlplot(circ);
srf=nrbruled(line, circ);
hold off
nrbctrlplot(srf);