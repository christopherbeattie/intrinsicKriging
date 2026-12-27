function [postMu,hyCovFactL,hyCovFactR,sig2est] = IRFkrigPred(y,Gamma,F,monitor)
% Computes the posterior means and covariance for {Z(s_1),...,Z(s_n),
% Z(s_{n+1}),...,Z(s_{n+m})} based on an intrinsic prior defined by a
% variogram function gamma(s,t) and observations {y_1,y_2,...,y_n} made at
% the first n locations {s_1,...,s_n}.  The remaining m locations
% {s_{n+1},...,s_{n+m}} are unobserved prediction (kriging) locations.
% This extends the Paige reduction framework of IRFbasePost.m to many
% prediction locations; with m = 0 it reproduces IRFbasePost.
%
% Input: y - n-vector, y_i contains observation of Z(s_i), i=1..n
%        Gamma - (n+m) x (n+m) semivariogram matrix with (i,j) entry
%                gamma(s_i,s_j), gamma(s,t) = E[(Z(s)-Z(t))^2]/2, ordered
%                with the n observation locations first, then the m
%                prediction locations
%        F - n x n lower triangular factor of the observation error
%                covariance, Cov(obs error) = F*F' (e.g. its Cholesky factor)
%        monitor - (optional) function handle monitor(stage,data), called
%                as the computation proceeds (same stages as IRFbasePost):
%                  'setup'  data = struct with fields R,p,del,D,L
%                  'start'  data = initial tableau M
%                  'rowrot' data = M after each row rotation
%                  'colrot' data = M after each column rotation
%                  'sweep'  data = M after each superdiagonal sweep
%                  'final'  data = final tableau M
% Returns: postMu - (n+m)-vector containing posterior mean, so that postMu_i
%                     is the posterior expectation of Z(s_i); entries 1..n are
%                     the observation locations and n+1..n+m the prediction
%                     locations
%          hyCovFactL,hyCovFactR - hybrid posterior covariance factors:
%                hyCovFactL = (n+m) x (n+m) left inverse hybrid factor
%                hyCovFactR = (n+m) x (rn+1) right multiplicative hybrid
%                    factor, rn = min(rank of varChol factor, n+m-1),
%                    defined in such a way that when the true covariance
%                    C=L*L' has an invertible precision then
%                    L=inv(hyCovFactL)*hyCovFactR
%           sig2est - best quadratic unbiased estimator for sig in model
%                [y] = [I 0]*[Z] + sig*[F 0]*[u]
%                [0]   [ D ]           [0 G] [v]  where u,v ~ N(0,I)
%                                               and D(del-Gamma)D' = G*G'
% Requires varChol.m - diagonally pivoted Cholesky factor of variogram matrix
% ========================================================================
n=length(y); y=y(:);
N=size(Gamma,1); m=N-n;
if size(Gamma,2)~=N || m<0
    error('IRFkrigPred:size', ...
      'Gamma must be square with at least length(y) = %i rows.',n);
end
if ~isequal(size(F),[n n])
    error('IRFkrigPred:size','F must be %i x %i.',n,n);
end
doMon = nargin>=4 && ~isempty(monitor);
% Compute (upper) Cholesky factor of del*e*e'-Gamma(p,p) at all n+m locations
[R,p,del]=varChol(Gamma);
r=size(R,1); rn=min(r,N-1);
invp(p)=1:N; % inverse permutation to p (unshuffles effect of pivoting)
% ====================================================
% Difference operator: consecutive differences Z(s_{i+1})-Z(s_i), i=1..N-1,
%  acting on Z in the original (unpivoted) ordering
DD=eye(N-1,N); D=DD(:,[N 1:N-1])-DD;
    DL=D*R(:,invp)';
    [~,Rhat]=qr(DL',"econ");
    L=Rhat';
if doMon, monitor('setup',struct('R',R,'p',p,'del',del,'D',D,'L',L)); end
% ====================================================

M=[   y,  eye(n), zeros(n,m),   F,     zeros(n,rn); ...
  zeros(N-1,1),    D,    zeros(N-1,n),    L];
if doMon, monitor('start',M); end

% ====================================================
% Paige reduction
% Phase 1:Lower triangularize first n+1 columns of M, maintaining
%         triangular form of covariance factors
for i=0:n-2 % Reduce ith superdiagonal with adjacent row rotations
    ii=max(N+2+i-1,N+2);
    for k=n+1:-1:max(2-i,1)
      % Zero out current (sub)diagonal entry M(k+i-1,k)
       [J,~]=planerot([M(k+i,k);M(k+i-1,k)]);
        M([k+i,k+i-1],1:k)=J*M([k+i,k+i-1],1:k);
      % ...possibly introducing a nonzero in cov superdiagonal
        jj=min(N+1+i+k,2*n+1+m+rn);
        M([k+i,k+i-1],ii:jj)=J*M([k+i,k+i-1],ii:jj);
        if doMon, monitor('rowrot',M); end
 % Phase 2: If necessary, zero out new nonzero entry
 %           in cov superdiagonal using column rotations
     if k+i<=n+rn
      [G,~]=planerot([M(k+i-1,N+1+k+i-1);M(k+i-1,N+1+k+i)]);
      M(k+i-1:end,[N+1+k+i-1,N+1+k+i])=M(k+i-1:end,[N+1+k+i-1,N+1+k+i])*G';
      if doMon, monitor('colrot',M); end
     end
    end
    M(1:end,N+2:N+1+i)=zeros(2*n+m-1,i);
    if doMon, monitor('sweep',M); end
end
if doMon, monitor('final',M); end

hyCovFactL=M(n:end,2:N+1);
hyCovFactR=M(n:end,2*n+m+1:end);
   uhat=M(n-1,1)/M(n-1,2*n+m);
sig2est=uhat^2/(n-1);
postMu=hyCovFactL\(M(n:end,1)-uhat*M(n:end,2*n+m));
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
end % end of IRFkrigPred
