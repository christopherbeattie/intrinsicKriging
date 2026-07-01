function [postMu,hyCovFactL,hyCovFactR,sig2est] = IRFbasePost(y,Gamma,F)
% Computes the posterior means and covariance for {Z(s_1),Z(s_2),...Z(s_n)}  
% based on an intrisic prior defined by a variogram function gamma(s,t) and  
% observations {y_1,y_2,...,y_n} made at locations {s_1,s_2,...,s_n} 
% Input: y - n-vector y_i contains observation of Z(s_i) 
%        Gamma - n x n matrix with (i,j) entry = gamma(s_i,s_j)
%        F - n x n matrix containing observation error covariance
% Returns: postMu - n-vector containing posterior mean so that postMu_i  
%                     is the posterior expectation of Z(s_i)
%          hyCovFactL,hyCovFactR - hybrid posterior covariance factors: 
%                hyCovFactL = n x n left inverse hybrid factor
%                hyCovFactR = right multiplicative hybrid factor defined in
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
[R,p,~]=varChol(Gamma); 
r=size(R,1); rn=min(r,n-1); 
invp(p)=1:n; % inverse permutation to p (unshuffles effect of pivoting)
intrIndx=invp(2:end)-1; intrIndx=intrIndx(intrIndx>0);
% Unshuffles effect of pivoting in the differences Z(s_i)-Z(s_ref)
% ====================================================
% Define difference operator wrt a fixed reference node s_ref  
%  determined by the highest variance Cholesky pivot = p(1)
eyen=eye(n);  % Difference operator acting on original ordering
Do=[eye(n-1,p(1)-1),-e,eyen(2:n,p(1)+1:end)];
% Difference operator acting on pivoted ordering
    D=Do(intrIndx,invp); 
    DL=D*R(:,invp)'; % 
    [~,Rhat]=qr(DL',"econ");
    L=Rhat'; 
% ====================================================

M=[   y,       eye(n),   F,  zeros(n,rn); ...
  zeros(n-1,1), D, zeros(n-1,n),    L];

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
 % Phase 2: If necessary, zero out new nonzero entry  
 %           in cov superdiagonal using column rotations
     if k+i<=n+rn
      [G,~]=planerot([M(k+i-1,n+1+k+i-1);M(k+i-1,n+1+k+i)]);
      M(k+i-1:end,[n+1+k+i-1,n+1+k+i])=M(k+i-1:end,[n+1+k+i-1,n+1+k+i])*G';
     end
    end
    M(1:end,n+2:n+1+i)=zeros(2*n-1,i);
end

hyCovFactL=M(n:end,2:n+1);
hyCovFactR=M(n:end,2*n+1:end);
   uhat=M(n-1,1)/M(n-1,2*n); %
sig2est=uhat^2/(n-1); 
postMu=hyCovFactL\(M(n:end,1)-uhat*M(n:end,2*n));
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
end % end of IRFbasePost

