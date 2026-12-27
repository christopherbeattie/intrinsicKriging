% run_IRFbasePost
% Sample Driver for IRFbasePost
% ====================================================
grt=get(groot);
FigWidth=min(grt.ScreenSize(4),grt.ScreenSize(3));
FigHeight=3*grt.ScreenSize(4)/4;
Left=grt.ScreenSize(1)+(grt.ScreenSize(3)-grt.ScreenSize(1))/4;
Bott=grt.ScreenSize(2)+(grt.ScreenSize(4)-grt.ScreenSize(2))/8;
close all;
% %%%%%%%%%%%%%%%%%%%%%%%%%
ProbSize=[20 20 40 40];
BMsigma=[2 5 10  10]; % smoothing kernel SD for smoothed BM variogram
BMvarz=12;           % variance scale of smoothed BM variogram
ObsVar=[0.1 0.1 0.1 0.1];
% %%%%%%%%%%%%%%%%%%%%%%%%%
figure(Position=[Left Bott FigWidth FigHeight]);
m=ceil(length(ProbSize)/2);
pltptr=tiledlayout(2, m);
title(pltptr,'Gaussian Process Regression with an Intrinsic Prior (Smoothed Brownian Motion)')
% ====================================================
for caseNum=1:length(ProbSize)
    n=ProbSize(caseNum);
    dN = 1:n; dist=distmat(dN(:));
  Gamma = gamma_smoothed_bm(dist,BMsigma(caseNum),BMvarz); 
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
 % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  % Compute posterior mean and hybrid covariance
  [postMu,hyCovFactL,hyCovFactR,sig2est] = IRFbasePost(y,Gamma,F);
 % %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  r=size(hyCovFactR,2);
        nexttile(pltptr);
            plot(postMu,LineWidth=4); hold on;
            plot(y,'o');
            title(['Posterior realizations - \sigma=' num2str(BMsigma(caseNum)) ', varz=' num2str(BMvarz) ...
            ', ProbSize=' num2str(n) ', obsVar=' num2str(ObsVar(caseNum))])
  % Generate realizations
        for k=1:20
             u=postMu+hyCovFactL\(hyCovFactR*randn(r,1));
             plot(u)
        end
end
% end of run_IRFbasePost
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function D=distmat(X)
% Matrix of Euclidean distances between the rows of X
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
