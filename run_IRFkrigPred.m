% run_IRFkrigPred
% Sample Driver for IRFkrigPred: Gaussian Process Regression with an
% Intrinsic Prior (smoothed Brownian motion variogram) on a 2-d test
% surface, with prediction (kriging) at many unobserved grid locations
% ====================================================
grt=get(groot);
FigWidth=min(grt.ScreenSize(4),grt.ScreenSize(3));
FigHeight=3*grt.ScreenSize(4)/4;
Left=grt.ScreenSize(1)+(grt.ScreenSize(3)-grt.ScreenSize(1))/4;
Bott=grt.ScreenSize(2)+(grt.ScreenSize(4)-grt.ScreenSize(2))/8;
close all;
% %%%%%%%%%%%%%%%%%%%%%%%%%
BMsigma=0.25; % smoothing kernel SD for smoothed BM variogram
BMvarz=12;    % variance scale of smoothed BM variogram
% (BMsigma,BMvarz) tuned for this surface: among pairs for which the
%  estimated noise variance sig2est*ObsVar averages ObsVar (sig2est ~ 1)
%  over noise draws, this one maximizes the average REML likelihood
ObsVar=0.01;  % observation error variance (iid)
% %%%%%%%%%%%%%%%%%%%%%%%%%
% Prediction locations: 11 x 11 grid on the unit square
gx=0:.1:1; [x1grid,x2grid]=meshgrid(gx,gx);
zgrid=MetaHecht(x1grid(:),x2grid(:)); % true surface on the grid
% Observation locations: n=20 points, not on the grid
ux2=linspace(.02,.98,10);
x2obs=[ux2 ux2]';
ux1=linspace(.02,.98,20)';
x1obs=ux1([2 8 9 4 1 5 3 6 7 10  15 13 18 20 12 11 19 16 17 14]);
zobs=MetaHecht(x1obs,x2obs);
n=length(x1obs); m=numel(x1grid);
% All locations, observation locations first, then prediction locations
X=[x1obs x2obs; x1grid(:) x2grid(:)];
Gamma=gamma_smoothed_bm(distmat(X),BMsigma,BMvarz);
% ====================================================
fprintf(['Smoothed Brownian Motion intrinsic prior on a 2-d test surface\n' ...
    ' Observations: %i, prediction locations: %i\n' ...
    ' Kernel SD (sigma): %4.2f, variance scale (varz): %4.2f\n' ...
    ' Obs error variance (iid): %4.2f\n'], n,m,BMsigma,BMvarz,ObsVar);
% ====================================================
% Noisy observations of the test surface
F=sqrt(ObsVar)*eye(n); % obs errors iid with var = ObsVar
y=zobs+F*randn(n,1);
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Compute posterior mean and hybrid covariance at all n+m locations
[postMu,hyCovFactL,hyCovFactR,sig2est] = IRFkrigPred(y,Gamma,F);
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
fprintf('  Estimator for sig^2 = %8.4e\n',sig2est);
% Posterior covariance factor, posterior mean and SD at the prediction grid
Lpost=hyCovFactL\hyCovFactR;
predMu=reshape(postMu(n+1:end),size(x1grid));
predSD=reshape(sqrt(sum(Lpost(n+1:end,:).^2,2)),size(x1grid));
% ====================================================
figure(Position=[Left Bott FigWidth FigHeight]);
pltptr=tiledlayout(2,2);
title(pltptr,['Kriging with an Intrinsic Prior (Smoothed Brownian Motion): \sigma=' ...
    num2str(BMsigma) ', varz=' num2str(BMvarz) ', obsVar=' num2str(ObsVar) ...
    ', NumObs=' num2str(n) ', NumPred=' num2str(m)]);
nexttile(pltptr);
    mesh(gx,gx,reshape(zgrid,size(x1grid))); hold on;
    plot3(x1obs,x2obs,zobs,'.g','MarkerSize',28);
    title('True surface z(x1,x2) w/ obs locations'); setview;
nexttile(pltptr);
    mesh(gx,gx,predMu); hold on;
    plot3(x1obs,x2obs,y,'.g','MarkerSize',28);
    title('Posterior mean at prediction locations w/ (noisy) obs'); setview;
nexttile(pltptr);
    mesh(gx,gx,predSD); hold on;
    plot3(x1obs,x2obs,zeros(n,1),'.g','MarkerSize',28);
    title('Posterior SD at prediction locations (sig=1)'); setview;
    zlabel('SD');
nexttile(pltptr);
  % Generate realizations
    for k=1:20
         u=postMu+hyCovFactL\(hyCovFactR*randn(size(hyCovFactR,2),1));
         mesh(gx,gx,reshape(u(n+1:end),size(x1grid))); hold on;
    end
    plot3(x1obs,x2obs,y,'.g','MarkerSize',28);
    title('Posterior realizations w/ (noisy) obs'); setview;
% end of run_IRFkrigPred
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function setview
view([140.5 30]); xlabel('x1'); ylabel('x2'); zlabel('z'); axis tight;
end
%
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
