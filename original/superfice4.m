circ=nrbcirc(4,[0 0],0,2/3*pi);
nrbctrlplot(circ);
k=circ.coefs(1,2)
kk=circ.coefs(1,5)
line=nrbmak([4 0 kk; 0 0 k], [0 0 0.5 1 1]);
nrbctrlplot(line);
srf=nrbruled(line,circ);
nrbctrlplot(srf);