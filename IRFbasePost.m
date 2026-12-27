function [postMu,hyCovFactL,hyCovFactR,sig2est] = IRFbasePost(y,Gamma,F,monitor)
% Computes the posterior means and covariance for {Z(s_1),Z(s_2),...Z(s_n)}  
% based on an intrinsic prior defined by a variogram function gamma(s,t) and  
% observations {y_1,y_2,...,y_n} made at locations {s_1,s_2,...,s_n} 
% Input: y - n-vector y_i contains observation of Z(s_i) 
%        Gamma - n x n semivariogram matrix with (i,j) entry = gamma(s_i,s_j),
%                gamma(s,t) = E[(Z(s)-Z(t))^2]/2
%        F - n x n lower triangular factor of the observation error
%                covariance, Cov(obs error) = F*F' (e.g. its Cholesky factor)
%        monitor - (optional) function handle monitor(stage,data), called
%                as the computation proceeds (used by IRFbasePost_demo):
%                  'setup'  data = struct with fields R,p,del,D,L
%                  'start'  data = initial tableau M
%                  'rowrot' data = M after each row rotation
%                  'colrot' data = M after each column rotation
%                  'sweep'  data = M after each superdiagonal sweep
%                  'final'  data = final tableau M
% Returns: postMu - n-vector containing posterior mean so that postMu_i  
%                     is the posterior expectation of Z(s_i)
%          hyCovFactL,hyCovFactR - hybrid posterior covariance factors: 
%                hyCovFactL = n x n left inverse hybrid factor
%                hyCovFactR = n x (rn+1) right multiplicative hybrid factor,
%                    rn = min(rank of varChol factor, n-1), defined in
%                    such a way that when the true covariance C=L*L' has an
%                    invertible precision then L=inv(hyCovFactL)*hyCovFactR
%           sig2est - best quadratic unbiased estimator for sig in model
%                [y] = [I]*[Z] + sig*[F 0]*[u]
%                [0]   [D]           [0 G] [v]  where u,v ~ N(0,I)
%                                               and D(del-Gamma)D' = G*G'
% Requires varChol.m - diagonally pivoted Cholesky factor of variogram matrix 
% ========================================================================
n=size(Gamma,1); e=ones(n-1,1); 
% Compute (upper) Cholesky factor of del*e*e'-Gamma(p,p)
[R,p,del]=varChol(Gamma); 
doMon = nargin>=4 && ~isempty(monitor);
r=size(R,1); rn=min(r,n-1); 
invp(p)=1:n; % inverse permutation to p (unshuffles effect of pivoting)
% ====================================================
% Define difference operator wrt a fixed reference node s_ref = s_p(1)
%  (the first Cholesky pivot). Rows of Do are Z(s_i)-Z(s_ref), i~=p(1),
%  and Do acts on Z in the original (unpivoted) ordering.
eyen=eye(n);
Do=[eye(n-1,p(1)-1),-e,eyen(2:n,p(1)+1:end)];
    D=Do;
    DL=D*R(:,invp)'; % 
    [~,Rhat]=qr(DL',"econ");
    L=Rhat'; 
if doMon, monitor('setup',struct('R',R,'p',p,'del',del,'D',D,'L',L)); end
% ====================================================

M=[   y,       eye(n),   F,  zeros(n,rn); ...
  zeros(n-1,1), D, zeros(n-1,n),    L];
if doMon, monitor('start',M); end

% ====================================================
% Paige reduction
% Phase 1:Lower triangularize first n+2 columns of M, maintaining
%         triangular form of covariance factors
for i=0:n-2 % Reduce ith superdiagonal with adjacent row rotations
    ii=max(n+2+i-1,n+2);
    for k=n+1:-1:max(2-i,1)
      % Zero out current (sub)diagonal entry M(k+i-1,k) 
       [J,~]=planerot([M(k+i,k);M(k+i-1,k)]); 
        M([k+i,k+i-1],1:k)=J*M([k+i,k+i-1],1:k); 
      % ...possibly introducing a nonzero in cov superdiagonal 
        jj=min(n+1+i+k,2*n+1+rn);
        M([k+i,k+i-1],ii:jj)=J*M([k+i,k+i-1],ii:jj);
        if doMon, monitor('rowrot',M); end
 % Phase 2: If necessary, zero out new nonzero entry  
 %           in cov superdiagonal using column rotations
     if k+i<=n+rn
      [G,~]=planerot([M(k+i-1,n+1+k+i-1);M(k+i-1,n+1+k+i)]);
      M(k+i-1:end,[n+1+k+i-1,n+1+k+i])=M(k+i-1:end,[n+1+k+i-1,n+1+k+i])*G';
      if doMon, monitor('colrot',M); end
     end
    end
    M(1:end,n+2:n+1+i)=zeros(2*n-1,i);
    if doMon, monitor('sweep',M); end
end
if doMon, monitor('final',M); end

hyCovFactL=M(n:end,2:n+1);
hyCovFactR=M(n:end,2*n+1:end);
   uhat=M(n-1,1)/M(n-1,2*n); %
sig2est=uhat^2/(n-1); 
postMu=hyCovFactL\(M(n:end,1)-uhat*M(n:end,2*n));
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
end % end of IRFbasePost

