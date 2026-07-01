## intrinsicKriging
Gaussian processes (GPs) with priors defined in terms of intrinsic random fields provide a flexible framework for modeling spatial phenomena.  
This repository provides a partial toolkit of computational methods that facilitate fitting and prediction of such GPs.

# Gaussian Process Regression with an Intrinsic Prior
%
This directory contains principally two matlab functions varChol.m and IRFbasePost.m 
that facilitate Gaussian Process Regression assuming an Intrinsic Prior defined via a variogram.
%
(1) varChol.m  computes a (potentially truncated) Cholesky factorization of a shifted variogram matrix
            P'*(del*ones(n)-Gamma)P = R' * R  + residual
where  Gamma(i,j)=E[(Z(s_i)-Z(s_j))^2] is a variogram matrix  
            del is computed to be sufficiently large to assure positive (semi)definiteness
            P is a permutation matrix that reflects diagonal pivoting
               - recorded in a permutation index vector p so that P'*Gamma*P=Gamma(p,p)
The function returns an upper triangular r x n matrix R.
The main computational process is Cholesky with diagonal pivoting and the truncation
'residual' is typically very small (O(machine eps))
%
(2)  IRFbasePost.m computes the posterior means and covariance for a Gaussian process
              {Z(s_1),Z(s_2),…Z(s_n)} based on an intrinsic prior defined by a variogram function gamma(s,t)  
              and observations {y_1,y_2,...,y_n} made at locations {s_1,s_2,...,s_n} 
    Input: y - the ith component, y_i, contains (scalar) observation of Z(s_i) 
         Gamma - an n x n variogram matrix with (i,j) entry = gamma(s_i,s_j)
          F - an n x n (lower triangular) matrix containing observation error covariance factor
   Returns: postMu - a vector containing an estimate of the posterior mean so that postMu_i  
                              is the posterior expectation of Z(s_i) (conditioned on observations)
               hyCovFactL and yCovFactR - hybrid representation of posterior covariance factors: 
                           hyCovFactL = n x n left inverse hybrid factor
                           hyCovFactR = right multiplicative hybrid factor 
               These are defined in such a way that when the true posterior covariance C=L*L' has an 
                invertible precision then the posterior covariance factor L=inv(hyCovFactL)*hyCovFactR
          sig2est - best quadratic unbiased estimator for variance scaling in data/observation model
%
(3) run_IRFbasePost.m is a sample driver that generates data for a one dimensional process defined 
           with a Brownian Motion Intrinsic Prior, calls varChol.m and IRFbasePost.m, and generates 
            realizations from the resulting posterior means and covariances. 
%
(4)  IRFbasePost_demo.m  is a stand-alone script that demonstrates Gaussian Process Regression 
         with an Intrinsic Prior on the same problem found in run_IRFbasePost.m but with a more
         detailed graphical description of the prior and the Paige reduction process. 

