% run_IRFkrigPredFast
% Sample Driver for IRFkrigPredFast: the 2-d test problem of run_IRFkrigPred
% (same observations and smoothed Brownian motion intrinsic prior), with
% posterior means, SDs and joint posterior draws on a large prediction grid
% ====================================================
grt=get(groot);
FigWidth=min(grt.ScreenSize(4),grt.ScreenSize(3));
FigHeight=3*grt.ScreenSize(4)/4;
Left=grt.ScreenSize(1)+(grt.ScreenSize(3)-grt.ScreenSize(1))/4;
Bott=grt.ScreenSize(2)+(grt.ScreenSize(4)-grt.ScreenSize(2))/8;
close all;
% %%%%%%%%%%%%%%%%%%%%%%%%%
BMsigma=0.25; % smoothing kernel SD for smoothed BM variogram
BMvarz=12;    % variance scale of smoothed BM variogram (as in run_IRFkrigPred)
ObsVar=0.01;  % observation error variance (iid)
NumGrid=401;  % prediction grid is NumGrid x NumGrid on the unit square
NumDraws=3;   % number of joint posterior draws to plot
% %%%%%%%%%%%%%%%%%%%%%%%%%
% Prediction locations: NumGrid x NumGrid grid on the unit square
gx=linspace(0,1,NumGrid); [x1grid,x2grid]=meshgrid(gx,gx);
Xpred=[x1grid(:) x2grid(:)];
% Observation locations: n=20 points, not on the grid (as in run_IRFkrigPred)
ux2=linspace(.02,.98,10);
x2obs=[ux2 ux2]';
ux1=linspace(.02,.98,20)';
x1obs=ux1([2 8 9 4 1 5 3 6 7 10  15 13 18 20 12 11 19 16 17 14]);
zobs=MetaHecht(x1obs,x2obs);
Xobs=[x1obs x2obs];
n=size(Xobs,1); m=size(Xpred,1);
gam=@(d) gamma_smoothed_bm(d,BMsigma,BMvarz); % semivariogram as a function of distance
% ====================================================
fprintf(['Smoothed Brownian Motion intrinsic prior on a 2-d test surface\n' ...
    ' Observations: %i, prediction locations: %i (%i x %i grid)\n' ...
    ' Kernel SD (sigma): %4.2f, variance scale (varz): %4.2f\n' ...
    ' Obs error variance (iid): %4.2f\n'], n,m,NumGrid,NumGrid,BMsigma,BMvarz,ObsVar);
% ====================================================
% Noisy observations of the test surface
F=sqrt(ObsVar)*eye(n); % obs errors iid with var = ObsVar
y=zobs+F*randn(n,1);
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Posterior means and pointwise variances at all prediction locations
tic;
[muObs,muPred,varPred,sig2est,info] = IRFkrigPredFast(y,F,Xobs,Xpred,gam);
tFast=toc;
% Joint posterior draws (6th output), using the joint covariance
tic;
[~,~,~,~,~,draws] = IRFkrigPredFast(y,F,Xobs,Xpred,gam,[],struct('nDraws',NumDraws));
tDraws=toc;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('  Estimator for sig^2 = %8.4e\n',sig2est);
fprintf('  Observation pivots: %i, time: %.2f s\n',info.rankObs,tFast);
fprintf(['  Joint draws: rank of conditional prior factor %i, ' ...
    'max truncated variance %8.1e, time: %.2f s\n'], ...
    draws.rankPred,draws.maxResidVar,tDraws);
zgrid=MetaHecht(Xpred(:,1),Xpred(:,2)); % true surface on the grid
fprintf('  RMS error of posterior mean vs true surface: %8.4e\n', ...
    sqrt(mean((muPred-zgrid).^2)));
% ====================================================
% Consistency check against IRFkrigPred on the 11 x 11 subgrid
if mod(NumGrid-1,10)==0
    sub=1:(NumGrid-1)/10:NumGrid; [i1,i2]=meshgrid(sub,sub);
    isub=sub2ind([NumGrid NumGrid],i1(:),i2(:));
    Xs=[Xobs; Xpred(isub,:)];
    [muS,hyL,hyR]=IRFkrigPred(y,gam(distmat(Xs)),F);
    Ls=hyL\hyR; varS=sum(Ls(n+1:end,:).^2,2);
    fprintf(['  Check vs IRFkrigPred on the 11 x 11 subgrid: max rel diff ' ...
        'mean %8.1e, var %8.1e\n'], ...
        norm(muPred(isub)-muS(n+1:end))/norm(muS(n+1:end)), ...
        norm(varPred(isub)-varS)/norm(varS));
end
% ====================================================
figure(Position=[Left Bott FigWidth FigHeight]);
pltptr=tiledlayout(2,3);
title(pltptr,['Kriging with an Intrinsic Prior (Smoothed Brownian Motion): \sigma=' ...
    num2str(BMsigma) ', varz=' num2str(BMvarz) ', obsVar=' num2str(ObsVar) ...
    ', NumObs=' num2str(n) ', NumPred=' num2str(m)]);
nexttile(pltptr,1);
    surf(gx,gx,reshape(zgrid,NumGrid,NumGrid),EdgeColor='none'); hold on;
    plot3(x1obs,x2obs,zobs,'.k','MarkerSize',20);
    title('True surface z(x1,x2) w/ obs locations'); setview;
nexttile(pltptr,2);
    surf(gx,gx,reshape(muPred,NumGrid,NumGrid),EdgeColor='none'); hold on;
    plot3(x1obs,x2obs,y,'.k','MarkerSize',20);
    title('Posterior mean w/ (noisy) obs'); setview;
nexttile(pltptr,4);
    surf(gx,gx,reshape(sqrt(varPred),NumGrid,NumGrid),EdgeColor='none'); hold on;
    plot3(x1obs,x2obs,zeros(n,1),'.k','MarkerSize',20);
    title('Posterior SD (sig=1)'); setview; zlabel('SD');
nexttile(pltptr,5);
    surf(gx,gx,reshape(muPred-zgrid,NumGrid,NumGrid),EdgeColor='none'); hold on;
    plot3(x1obs,x2obs,zeros(n,1),'.k','MarkerSize',20);
    title('Posterior mean - true surface'); setview; zlabel('error');
nexttile(pltptr,3);
    surf(gx,gx,reshape(draws.pred(:,1),NumGrid,NumGrid),EdgeColor='none'); hold on;
    plot3(x1obs,x2obs,y,'.k','MarkerSize',20);
    title('A joint posterior draw w/ (noisy) obs'); setview;
nexttile(pltptr,6);
  % Plot all draws on a coarse subgrid so the surfaces stay readable
    sub=1:(NumGrid-1)/20:NumGrid; [i1,i2]=meshgrid(sub,sub); isub=sub2ind([NumGrid NumGrid],i1,i2);
    for k=1:NumDraws
        u=draws.pred(:,k);
        mesh(gx(sub),gx(sub),u(isub)); hold on;
    end
    plot3(x1obs,x2obs,y,'.k','MarkerSize',20);
    title(sprintf('%i joint posterior draws (21 x 21 subgrid)',NumDraws)); setview;
% end of run_IRFkrigPredFast
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function setview
view([140.5 30]); xlabel('x1'); ylabel('x2'); zlabel('z'); axis tight;
end
function yhat = MetaHecht(xin,thetain)
% Smooth 2-d test function: returns yhat at the points (xin,thetain),
% which must be column vectors of the same length
sdbump=.2;
xlocs = (-.2:.2:1.2)';                     % knot locations
v0 = [3.5 5 8.5 8.6 10.0 7.2 10.9 15.3]';  % knot values
dv = [.35 .3 .21 .15 .15 .45 .2 .5]';      % theta effects
K = exp(-.5*((xin-xlocs')/sdbump).^2)/(sqrt(2*pi)*sdbump); % normal density bumps
eta0 = K*(v0./10);
eta1 = sum(((thetain-.5)*dv').*K,2);
yhat = -(eta0+eta1-4.57)/.68;
end
%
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
