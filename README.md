
# intrinsicKriging: Gaussian Process Regression with an Intrinsic Prior

Gaussian processes (GPs) with priors defined in terms of intrinsic random fields provide a flexible framework for modeling spatial phenomena.  This repository provides a partial toolkit of computational methods that facilitate fitting and prediction of such GPs.  

This directory in particular contains principally two tools realized as matlab functions `varChol.m` and `IRFbasePost.m` 
that facilitate Gaussian Process Regression assuming an Intrinsic Prior defined via a variogram function.  

- `varChol.m`  computes a (potentially truncated) Cholesky factorization of a shifted variogram matrix  
>            P'*(del*ones(n)-Gamma)P = R' * R  + residual  
> where  `Gamma(i,j)=E[(Z(s_i)-Z(s_j))^2]/2` is a (semi)variogram matrix    
>            `del` is computed to be sufficiently large to assure positive (semi)definiteness  
>            `P` is a permutation matrix that reflects diagonal pivoting
>               - recorded in a permutation index vector `p` so that `P'*Gamma*P=Gamma(p,p)`
`varChol.m` returns `del`, `p`, and an upper triangular r x n matrix `R` (the upper Cholesky factor).
The main computational process is a Cholesky factorization with diagonal pivoting and the truncation
'residual' is typically very small (O(machine eps))

-  `IRFbasePost.m` computes the posterior mean and covariance for a Gaussian process
              {Z(s<sub>1</sub>),Z(s<sub>2</sub>),…,Z(s<sub>n</sub>)} based on an intrinsic prior defined by a variogram function `gamma(s,t)`  
              and observations {y<sub>1</sub>,y<sub>2</sub>,...,y<sub>n</sub>} made at locations {s<sub>1</sub>,s<sub>2</sub>,...,s<sub>n</sub>}   
    Input: `y` - the ith component, `y<sub>i</sub>`, contains (scalar) observation of Z(s<sub>i</sub>)   
         `Gamma` - an n x n variogram matrix with (i,j) entry = gamma(s<sub>i</sub>,s<sub>j</sub>)  
          `F` - an n x n lower triangular factor of the observation error covariance, `Cov(obs error) = F*F'`   
   Returns: `postMu` - a vector containing an estimate of the posterior mean so that `postMu<sub>i</sub>`   
                              is the posterior expectation of Z(s<sub>i</sub>) (conditioned on observations)  
               `hyCovFactL` and `hyCovFactR` - hybrid representation of posterior covariance factors:   
                           `hyCovFactL` = n x n left inverse hybrid factor
                           `hyCovFactR` = n x (rn+1) right multiplicative hybrid factor, where `rn = min(r, n-1)` and `r` is the rank returned by `varChol`   
               These are defined in such a way that when the true posterior covariance `C=L*L'` has an 
                invertible precision then the posterior covariance factor `L=inv(hyCovFactL)*hyCovFactR`  
          `sig2est` - best quadratic unbiased estimator for variance scaling in data/observation model

- `IRFkrigPred.m` extends `IRFbasePost.m` to prediction (kriging) at many unobserved locations.
              It takes `y` (observations at the first n locations), an (n+m) x (n+m) variogram matrix `Gamma`
              ordered with the n observation locations first and the m prediction locations last, and `F` as in `IRFbasePost.m`.
              It returns `postMu`, `hyCovFactL`, `hyCovFactR` and `sig2est` as in `IRFbasePost.m`, now for all n+m locations:
              entries n+1,...,n+m of `postMu` (and rows n+1,...,n+m of `inv(hyCovFactL)*hyCovFactR`) are the predictions.
              With m = 0 it reproduces `IRFbasePost.m`.

- `run_IRFkrigPred.m` is a sample driver for `IRFkrigPred.m`: it observes a smooth 2-d test surface with noise at 20 scattered
            locations, uses a smoothed Brownian motion intrinsic prior, and plots the posterior mean, posterior standard deviation
            and posterior realizations on an 11 x 11 prediction grid.

- `IRFkrigPredFast.m` computes the same posterior means and pointwise posterior variances as `IRFkrigPred.m`
              at very many prediction locations. The Paige reduction is run on the observation block only, and each
              prediction location is then handled independently, using increments relative to a reference observation
              location and a pivoted Cholesky factor restricted to observation pivots. It takes locations and a
              semivariogram function rather than a variogram matrix, so its work and memory grow linearly in the number
              of prediction locations. On request (a sixth output) it also returns joint posterior draws and factors of
              the joint posterior covariance, Cov = Lpred*Lpred' + Hpred*Hpred' + diag(residVar), where Hpred is a pivoted
              Cholesky factor of the prior covariance among prediction locations conditional on the observation increments.

- `run_IRFkrigPredFast.m` is a sample driver for `IRFkrigPredFast.m`: the problem of `run_IRFkrigPred.m` on a
            401 x 401 prediction grid, including joint posterior draws, with a consistency check against `IRFkrigPred.m`
            on the 11 x 11 subgrid.

- `run_IRFbasePost.m` is a sample driver that generates data for a one dimensional process defined 
           with a Brownian Motion Intrinsic Prior, it then calls `varChol.m` and `IRFbasePost.m`, and generates 
            realizations from the resulting posterior means and covariances. 

- `IRFbasePost_demo.m`  is a script (calling `varChol.m` and `IRFbasePost.m`) that demonstrates Gaussian Process Regression 
         with an Intrinsic Prior on the same problem found in `run_IRFbasePost.m` but with a more
         detailed graphical description of both the prior and the Paige reduction process.

## Usage example

Prediction at many locations with `IRFkrigPredFast.m`, including joint posterior draws. Requesting the sixth output
(`draws`) adds the joint draws and the factors of the joint posterior covariance; without it the call returns only
posterior means and pointwise variances. Draws and variances are for `sig = 1`; rescale by `sig2est` if desired.

```matlab
% Noisy observations of a test function at 50 random locations
rng(1);
n = 50; ObsVar = 0.01;
Xobs = rand(n,2);
f = @(X) sin(3*X(:,1)) + cos(2*X(:,2));
F = sqrt(ObsVar)*eye(n);               % factor of the observation error covariance
y = f(Xobs) + F*randn(n,1);

% Prediction locations: a 201 x 201 grid on the unit square
[x1,x2] = meshgrid(linspace(0,1,201));
Xpred = [x1(:) x2(:)];

% Intrinsic prior: smoothed Brownian motion semivariogram (sigma = 0.25, varz = 12)
sigma = 0.25; varz = 12;
gam = @(d) varz*(sigma/sqrt(pi)*(exp(-d.^2/(4*sigma^2))-1) + (d/2).*erf(d/(2*sigma)));

% Posterior means and pointwise variances, plus 5 joint posterior draws
opts = struct('nDraws',5);
[muObs,muPred,varPred,sig2est,info,draws] = IRFkrigPredFast(y,F,Xobs,Xpred,gam,[],opts);

% Joint posterior covariance between prediction locations i and j
i = 1; j = 2;
Cij = draws.Lpred(i,:)*draws.Lpred(j,:)' + draws.Hpred(i,:)*draws.Hpred(j,:)';

% Plot the posterior mean and one joint draw
tiledlayout(1,2);
nexttile; surf(x1,x2,reshape(muPred,size(x1)),EdgeColor='none'); title('Posterior mean');
nexttile; surf(x1,x2,reshape(draws.pred(:,1),size(x1)),EdgeColor='none'); title('A joint posterior draw');
```

This takes about 2.5 s for the 40,401 prediction locations (tested with MATLAB R2026b).

> **Note on joint draws with rough variograms.** The joint draws need a pivoted Cholesky factor `Hpred` of the
> prior covariance among prediction locations conditional on the observations. For smooth variograms such as the
> smoothed Brownian motion above its rank stays small and essentially independent of the grid size (86-89 on
> 51 x 51 to 201 x 201 grids). For rough variograms such as `gam = @(d) d` (Brownian motion) or `gam = @(d) d.^1.5`
> the rank grows with the number of prediction locations, and the factorization costs O(m*rankPred^2) work and
> O(m*rankPred) memory, so cap it with `opts.maxRankPred` (default 1000). When the cap is reached,
> `IRFkrigPredFast` warns (`IRFkrigPredFast:rankPred`) and adds the unrepresented part of the conditional variance,
> `draws.residVar`, as independent noise: marginal variances stay exact, but short-range correlation is partly
> lost. Check `draws.rankPred` and `draws.maxResidVar` against `varPred`. In the example above on a 101 x 101 grid,
> with cap 1000 the unrepresented variance is up to 8% of the largest posterior variance for `d` and 2% for
> `d.^1.5`; raising the cap to 4000 lowers this to 4% and 0.7% but takes 120-160 s instead of about 7 s. Posterior
> means and pointwise variances are exact for any variogram and unaffected by the cap.

> :memo: **For details, background, and discussion on the problem formulation and solution strategies adopted here, see** [Rational approximation and intrinsic Gaussian processes (arXiv:2605.17168)](https://arxiv.org/abs/2605.17168).

