function [muObs,muPred,varPred,sig2est,info,draws] = IRFkrigPredFast(y,F,Xobs,Xpred,gam,ref,opts)
% Posterior means and pointwise variances of an intrinsic Gaussian process
% at many prediction locations, without forming the IRFkrigPred tableau.
%
% The Paige reduction in IRFkrigPred is determined entirely by its first
% 2n-1 rows (observations and observation increments); prediction rows are
% only carried along by the column rotations.  Here the reduction is run on
% the observation block alone, the column rotations are accumulated in W,
% and each prediction location p is then handled independently.  Using
% star increments Z(p)-Z(s_ref) for the prediction locations makes the
% Z-block of the reduced tableau an arrowhead [T 0; -e*e_ref' I], so
%     postMu(p)  = muObs(ref) - uhat * Lpo(p,:)*W_u
%     factor(p)  = Lpo(p,:)*W_R + Lobs(ref,:)
%     varPred(p) = ||factor(p)||^2 + S(p)
% where Lpo(p,:) is the row of the increment-covariance factor for p and
% S(p) is its prior variance conditional on the observation increments.
% The variogram is evaluated on demand: about (n+m)*r entries for r
% observation pivots, never an (n+m) x (n+m) matrix.
%
% Input: y - n-vector, y_i contains observation of Z(s_i), s_i = Xobs(i,:)
%        F - n x n lower triangular factor of the observation error
%                covariance, Cov(obs error) = F*F'
%        Xobs - n x d observation locations
%        Xpred - m x d prediction locations
%        gam - function handle, gam(d) = semivariogram at distance(s) d
%                (elementwise), gamma(s,t) = E[(Z(s)-Z(t))^2]/2
%        ref - (optional) index of the observation location used as the
%                reference node for increments; default: the observation
%                location closest to the centroid of Xobs
%        opts - (optional) struct with fields
%                 tol   - pivoted Cholesky truncation tolerance, relative to
%                         the largest increment variance (default n*eps)
%                 batch - number of prediction locations per batch
%                         (default 20000); memory is O(batch*r) unless
%                         draws are requested
%               used only when the 6th output (draws) is requested:
%                 nDraws      - number of joint posterior draws (default 20)
%                 tolPred     - truncation tolerance for the pivoted Cholesky
%                               factor of the conditional prior covariance
%                               among prediction locations, relative to its
%                               largest diagonal entry (default 1e-10)
%                 maxRankPred - maximum rank of that factor (default 1000)
% Returns: muObs - n-vector of posterior means at the observation locations
%          muPred - m-vector of posterior means at the prediction locations
%          varPred - m-vector of posterior variances at the prediction
%                    locations (for sig = 1; multiply by sig2est to rescale)
%          sig2est - best quadratic unbiased estimator for sig^2 in model
%                [y] = [I]*[Z] + sig*[F 0]*[u]
%                [0]   [D]           [0 G] [v]  where u,v ~ N(0,I)
%                    (the same estimator as IRFbasePost and IRFkrigPred)
%          info - struct with fields rankObs (number of observation
%                 pivots), ref, Lobs (posterior covariance factor at the
%                 observation locations, as inv(hyCovFactL)*hyCovFactR)
%          draws - (optional; computed only if requested) struct with fields
%                 pred - m x nDraws joint posterior draws at the prediction
%                        locations (for sig = 1; rescale deviations from
%                        muPred by sqrt(sig2est) if desired)
%                 obs  - n x nDraws draws at the observation locations,
%                        jointly with pred
%                 Lpred, Hpred, residVar - factors of the joint posterior
%                        covariance at the prediction locations,
%                          Cov = Lpred*Lpred' + Hpred*Hpred' + diag(residVar)
%                        where Lpred = factor(p) rows above (m x (r+1)),
%                        Hpred (m x rankPred) is a pivoted Cholesky factor of
%                        the conditional prior covariance S among prediction
%                        locations, and residVar is the part of diag(S) left
%                        after truncation (added to the draws as independent
%                        noise, so marginal variances are exact)
%                 rankPred, maxResidVar - rank of Hpred, max(residVar)
%               The posterior factor at the observation locations is
%               [info.Lobs, 0], so Cov(obs,pred) = info.Lobs*Lpred'.
%               Cost: O(m*rankPred*(r+rankPred)) work and O(m*(r+rankPred))
%               memory, with the variogram again evaluated on demand.
% ========================================================================
n=length(y); y=y(:); m=size(Xpred,1);
if size(Xobs,1)~=n
    error('IRFkrigPredFast:size','Xobs must have length(y) = %i rows.',n);
end
if size(Xpred,2)~=size(Xobs,2)
    error('IRFkrigPredFast:size','Xobs and Xpred must have the same number of columns.');
end
if ~isequal(size(F),[n n])
    error('IRFkrigPredFast:size','F must be %i x %i.',n,n);
end
if nargin<6 || isempty(ref)
    [~,ref]=min(sum((Xobs-mean(Xobs,1)).^2,2));
end
if nargin<7 || isempty(opts), opts=struct; end
tol=getopt(opts,'tol',n*eps); batch=getopt(opts,'batch',2e4);
% Semivariogram between the rows of A and the rows of B
gx=@(A,B) gam(sqrt(max(0,sum(A.^2,2)+sum(B.^2,2)'-2*(A*B'))));
xr=Xobs(ref,:);
oth=[1:ref-1, ref+1:n];            % non-reference observation nodes
Xo=Xobs(oth,:); gor=gx(Xo,xr);     % gamma(s_i,s_ref), i ~= ref
% ====================================================
% Pivoted Cholesky of the increment covariance
%   K(a,b) = gamma(a,ref) + gamma(b,ref) - gamma(a,b)
% with pivots restricted to the n-1 observation increments
dg=2*gor; refPiv=max(dg);
G=zeros(n-1,n-1); piv=zeros(1,n-1); r=0;
for k=1:n-1
    [pv,j]=max(dg);
    if pv<=tol*refPiv, break; end
    r=k;
    col=gor+gor(j)-gx(Xo,Xo(j,:)) - G(:,1:k-1)*G(j,1:k-1)';
    G(:,k)=col/sqrt(pv); dg=dg-G(:,k).^2; dg(j)=0; piv(k)=j;
end
G=G(:,1:r); piv=piv(1:r);
[Q,Rt]=qr(G',0); Loo=Rt';          % Loo = G*Q is lower trapezoidal
Gpp=G(piv,:)';                     % r x r upper triangular
% ====================================================
% Paige reduction of the observation block (the IRFbasePost tableau with
% star increments wrt s_ref), with an identity block appended below the
% covariance columns to accumulate the column rotations W
Do=zeros(n-1,n); Do(:,ref)=-1; Do(sub2ind([n-1 n],1:n-1,oth))=1;
rn=r; nc=n+rn;
M=[   y,       eye(n),   F,  zeros(n,rn); ...
  zeros(n-1,1), Do, zeros(n-1,n),    Loo; ...
  zeros(nc,1+n),         eye(nc)          ];
for i=0:n-2 % Reduce ith superdiagonal with adjacent row rotations
    ii=max(n+2+i-1,n+2);
    for k=n+1:-1:max(2-i,1)
       [J,~]=planerot([M(k+i,k);M(k+i-1,k)]);
        M([k+i,k+i-1],1:k)=J*M([k+i,k+i-1],1:k);
        jj=min(n+1+i+k,2*n+1+rn);
        M([k+i,k+i-1],ii:jj)=J*M([k+i,k+i-1],ii:jj);
     if k+i<=n+rn
      [Gr,~]=planerot([M(k+i-1,n+1+k+i-1);M(k+i-1,n+1+k+i)]);
      M(k+i-1:end,[n+1+k+i-1,n+1+k+i])=M(k+i-1:end,[n+1+k+i-1,n+1+k+i])*Gr';
     end
    end
    M(:,n+2:n+1+i)=0;
end
rows=n:2*n-1;
hyCovFactL=M(rows,2:n+1); hyCovFactR=M(rows,2*n+1:end);
uhat=M(n-1,1)/M(n-1,2*n);
sig2est=uhat^2/(n-1);
muObs=hyCovFactL\(M(rows,1)-uhat*M(rows,2*n));
Lobs=hyCovFactL\hyCovFactR; c=Lobs(ref,:);
W=M(2*n:end,n+2:end);              % accumulated column rotations
Wu=W(n+1:end,n-1);                 % prediction rows are zero in the F columns,
WR=W(n+1:end,n:end);               %  so only the L rows of W are needed
% ====================================================
% Prediction locations, in independent batches
muPred=zeros(m,1); varPred=zeros(m,1);
doDraws = nargout>=6;
if doDraws  % keep the factor rows for the joint covariance
    GpAll=zeros(m,r); LpAll=zeros(m,rn+1); gprAll=zeros(m,1); Sall=zeros(m,1);
end
for b0=1:batch:m
    idx=b0:min(m,b0+batch-1); Xp=Xpred(idx,:);
    gpr=gx(Xp,xr);
    Kpo=gpr+gor(piv)'-gx(Xp,Xo(piv,:)); % cross increment covariances (pivots only)
    Gp=Kpo/Gpp;                        % rows of the pivoted Cholesky factor
    Lpo=Gp*Q;
    muPred(idx)=muObs(ref)-uhat*(Lpo*Wu);
    Lp=Lpo*WR+c;
    S=2*gpr-sum(Gp.^2,2);              % conditional prior variance
    varPred(idx)=sum(Lp.^2,2)+max(S,0);
    if doDraws
        GpAll(idx,:)=Gp; LpAll(idx,:)=Lp; gprAll(idx)=gpr; Sall(idx)=S;
    end
end
info=struct('rankObs',r,'ref',ref,'Lobs',Lobs);
if ~doDraws, return; end
% ====================================================
% Joint posterior draws.  The posterior factor rows at the prediction
% locations are [Lpred, Spp^(1/2)], with Spp the prior covariance of the
% prediction increments conditional on the observation increments,
%   Spp(a,b) = K(a,b) - Gp(a,:)*Gp(b,:)',
% i.e. the Schur complement left by the observation pivots.  Continue the
% pivoted Cholesky factorization with pivots among the prediction locations.
nD=getopt(opts,'nDraws',20); tolP=getopt(opts,'tolPred',1e-10);
maxRp=min(m,getopt(opts,'maxRankPred',1000));
dS=max(Sall,0); refS=max(dS);
H=zeros(m,maxRp); rp=0;
while rp<maxRp
    [pv,j]=max(dS);
    if pv<=tolP*refS || pv<=0, break; end
    rp=rp+1;
    col=gprAll+gprAll(j)-gx(Xpred,Xpred(j,:)) ...
        - GpAll*GpAll(j,:)' - H(:,1:rp-1)*H(j,1:rp-1)';
    H(:,rp)=col/sqrt(pv); dS=dS-H(:,rp).^2; dS(j)=0;
end
H=H(:,1:rp); residVar=max(dS,0);
if rp==maxRp && max(residVar)>tolP*refS
    warning('IRFkrigPredFast:rankPred', ...
      ['maxRankPred = %i reached; conditional prior variance not ' ...
       'represented by Hpred is up to %.3e (%.1e relative). Draws keep ' ...
       'exact marginal variances but miss that part of the covariance.'], ...
       maxRp, max(residVar), max(residVar)/refS);
end
Z1=randn(rn+1,nD);
draws=struct('pred', muPred + LpAll*Z1 + H*randn(rp,nD) + sqrt(residVar).*randn(m,nD), ...
             'obs', muObs + Lobs*Z1, ...
             'Lpred',LpAll,'Hpred',H,'residVar',residVar, ...
             'rankPred',rp,'maxResidVar',max(residVar));
end % end of IRFkrigPredFast
%
function v=getopt(s,f,d)
if isfield(s,f) && ~isempty(s.(f)), v=s.(f); else, v=d; end
end
