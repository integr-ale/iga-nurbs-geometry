clear all
circ=nrbcirc(1,[0 0 0],pi/2,pi);
% line = nrbline([-4 0 2],[-4 4 2]);
line = nrbmak([0 -4 -4; 4 4 0; 0 0 0],[0 0 0.5 1 1]);
    nrbctrlplot(line);
    hold on
    nrbctrlplot(circ);
    srf=nrbruled(line, circ);
    hold off
    nrbctrlplot(srf);