function IRFbasePost_demo
% ====================================================
grt=get(groot);
FigWidth=min(grt.ScreenSize(4),grt.ScreenSize(3));
FigHeight=3*grt.ScreenSize(4)/4;
Left=grt.ScreenSize(1)+(grt.ScreenSize(3)-grt.ScreenSize(1))/4;
Bott=grt.ScreenSize(2)+(grt.ScreenSize(4)-grt.ScreenSize(2))/8;
close all;
% %%%%%%%%%%%%%%%%%%%%%%%%%
ProbSize=[10 20 40 40 40];
BMsigma=[1 2 5 8 10]; % smoothing kernel SD for smoothed BM variogram
BMvarz=12;            % variance scale of smoothed BM variogram
ObsVar=[0.1 0.1 0.1 0.1 0.1];
showRed=[true true false false false]; 
% Set to true to show detailed display of Paige reduction
% %%%%%%%%%%%%%%%%%%%%%%%%%
for caseNum=1:length(ProbSize)
    figure(Position=[Left Bott FigWidth FigHeight]);
    pltptr=tiledlayout(5, 6);
    n=ProbSize(caseNum);
    title(pltptr,['Smoothed Brownian Motion intrinsic prior: \sigma=' ...
        num2str(BMsigma(caseNum)) ', varz=' num2str(BMvarz) ', ProbSize=' num2str(n) ', obsVar=' ...
        num2str(ObsVar(caseNum))]);
    dN = 1:(n+1); dist=sqrpdist(dN(:));
  GammaPlus = gamma_smoothed_bm(dist,BMsigma(caseNum),BMvarz); 
  Gamma=GammaPlus(1:n,1:n);
% ====================================================
fprintf(['Smoothed Brownian Motion intrinsic prior: prob size=%i\n' ...
    ' Kernel SD (sigma): %4.2f, variance scale (varz): %4.2f\n Obs error variance (iid): %4.2f\n'], ...
     n,BMsigma(caseNum),BMvarz,ObsVar(caseNum));
% ====================================================
% Generate observation data consistent with prior and obs error
    [R,p,del]=varChol(Gamma);
    r=size(R,1); 
    invp=zeros(n,1); invp(p)=1:n; % inverse permutation to p
    F=sqrt(ObsVar(caseNum))*eye(n); % obs errors iid with var = ObsVar
     y=R(:,invp)'*randn(r,1)+F*randn(n,1); % Generate observations
  % Assumes y(k)-y(0) ~ N(0,F*F'+R'*R) with y(0)=0
  % Compute posterior mean and hybrid covariance
 IRFbasePost_verbose(y,Gamma,F);
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function D=sqrpdist(X)
m=size(X,1);
D=zeros(m);
for i=1:m
    for j=1:i
        D(i,j)=norm(X(i,:)-X(j,:));
    end
end
 D=D+D';
end
% 
function g = gamma_smoothed_bm(d, sigma, varz)
%GAMMA_SMOOTHED_BM  1-D smoothed Brownian motion variogram with Normal kernel.
%   g = gamma_smoothed_bm(d, sigma, varz)
%
%   Inputs:
%     d     : distance(s), scalar or array
%     sigma : kernel SD (default 15)
%     varz  : variance scale (default 12)
%
%   Output:
%     g     : variogram value(s), same size as d

    if nargin < 2 || isempty(sigma), sigma = 15; end
    if nargin < 3 || isempty(varz),  varz  = 12; end

    % block1 = sigma/sqrt(pi) * (exp(-d^2/(4*sigma^2)) - 1)
    block1 = sigma ./ sqrt(pi) .* (exp(-(d.^2) ./ (4*sigma.^2)) - 1);

    % block2 = d/2 * (pnorm(d/(sqrt(2)*sigma)) - pnorm(-d/(sqrt(2)*sigma)))
    % In MATLAB: pnorm(x) = normcdf(x)
    normcdf=@(z)(1/2)*erfc(-z/sqrt(2));
    x = d ./ (sqrt(2) .* sigma);
    block2 = (d ./ 2) .* (normcdf(x) - normcdf(-x));

    g = varz .* (block1 + block2);
     
end

function [postMu,hyCovFactL,hyCovFactR,sig2est] = IRFbasePost_verbose(y,Gamma,F)
% Computes the posterior means and covariance for {Z(s_1),Z(s_2),...Z(s_n)}  
% based on an intrisic prior defined by a variogram function gamma(s,t) and  
% observations {y_1,y_2,...,y_n} made at locations {s_1,s_2,...,s_n} 
% Input: y - n-vector y_i contains observation of Z(s_i) 
%        Gamma - n x n semivariogram matrix with (i,j) entry = gamma(s_i,s_j),
%                gamma(s,t) = E[(Z(s)-Z(t))^2]/2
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
% ========================================================================
n=size(Gamma,1); e=ones(n-1,1); 
% Compute (upper) Cholesky factor of del*e*e'-Gamma(p,p)
[R,p,del]=varChol(Gamma); 
r=size(R,1); rn=min(r,n-1); 
invp(p)=1:n; % inverse permutation to p (unshuffles effect of pivoting)
% ====================================================
nexttile(pltptr,[2 2]);
  plot(R(:,invp)'); 
  title('Columns of chol(\delta-\Gamma)');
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
% ====================================================
nexttile(pltptr,[2 2]);
    plot(L);
    title('Columns of L=chol(D(del-Gamma)D'')');
  fprintf('  Cholesky rank =%i \n',r);
  fprintf('  ||L*L''-D(del-Gamma)D''||=%8.4e\n',norm(L*L'-D*(del-Gamma)*D'));
  % 
  [Q,RR]=qr(L,"econ");
  QQ=Q*diag(diag(RR));
nexttile(pltptr,[2 2]);
    plot(QQ);
    title('Orthogonalized and rescaled columns of L');

% ====================================================

M=[   y,       eye(n),   F,  zeros(n,rn); ...
  zeros(n-1,1), D, zeros(n-1,n),    L];

% ====================================================

nexttile(pltptr,[3,3]);
    spy(abs(M)>1.e-8); drawnow;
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
        if showRed(caseNum), spy(abs(M)>1.e-8); drawnow; end 
 % Phase 2: If necessary, zero out new nonzero entry  
 %           in cov superdiagonal using column rotations
     if k+i<=n+rn
      [G,~]=planerot([M(k+i-1,n+1+k+i-1);M(k+i-1,n+1+k+i)]);
      M(k+i-1:end,[n+1+k+i-1,n+1+k+i])=M(k+i-1:end,[n+1+k+i-1,n+1+k+i])*G';
      if showRed(caseNum), spy(abs(M)>1.e-8); drawnow; end
     end
    end
    M(1:end,n+2:n+1+i)=zeros(2*n-1,i);
    spy(abs(M)>1.e-8); drawnow; 
end
    title('Paige reduction: Final tableau');

hyCovFactL=M(n:end,2:n+1);
hyCovFactR=M(n:end,2*n+1:end);
   uhat=M(n-1,1)/M(n-1,2*n); %
sig2est=uhat^2/(n-1); 
postMu=hyCovFactL\(M(n:end,1)-uhat*M(n:end,2*n));

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

fprintf('  Estimator for sig^2 = %8.4e\n',sig2est);
nexttile(pltptr,[3 3]);
    plot(postMu,LineWidth=4); hold on;
    plot(y,'o');
    title('Posterior realizations')
for k=1:20
     u=postMu+hyCovFactL\(hyCovFactR*randn(rn+1,1));
     plot(u)
end

% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

end % end of IRFbasePost_verbose

end % end of IRFbasePost_demo



