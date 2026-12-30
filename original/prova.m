clear all; 
crv1=nrbline([-4 0], [-4,4]);
% nrbctrlplot(crv1);
crv2=nrbline([0 0], [0 4]);
% hold on
% nrbctrlplot(crv2);
crv3=nrbline([-4 0], [0 0]);
% hold on
% nrbctrlplot(crv3);
crv4=nrbline([-4 4], [0 4]);
% hold on
% nrbctrlplot(crv4);
% 
% crv1=nrbline([0 0], [0 1]);
% crv2=nrbline([1 0], [1 1]);
% crv3=nrbline([0 0], [1 0]);
% crv4=nrbline([0 1], [1 1]);
%   
    srf = nrbcoons(crv1, crv2, crv3, crv4);
    nrbctrlplot(srf);
% 
% 
% 
% 
%  srf = nrbcoons(crv2, crv1, crv4, crv3);
%  nrbctrlplot(srf);