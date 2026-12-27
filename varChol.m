function [R,p,del]=varChol(Gamma)
% Compute (truncated) Cholesky factorization of a shifted variogram matrix
%             P'*(del*ones(n)-Gamma)P = R' * R  + residual
% where 
%    Gamma(i,j)=E[(Z(s_i)-Z(s_j))^2]/2 is a (semi)variogram matrix, so that
%       del*ones(n)-Gamma is the covariance of a process with these increments  
%    del is chosen sufficiently large to assure a stable factorization
%    p is permutation index vector (length n) representing 
%        the permutation matrix P: P'*Gamma*P=Gamma(p,p)
%    R is an upper triangular r x n matrix
% The truncation 'residual' is typically very small (O(machine eps))
% Main computational process is Cholesky with diagonal pivoting
n=size(Gamma,1); 
% Construct Temple quotient as an upper bound to the single positive 
%  evalue of Gamma & use it as an elementwise perturbation 
    eGe=sum(sum(Gamma));
    Ge=sum(Gamma)';
    nrm2Ge=Ge'*Ge;   
    if ~(eGe > 0)
        error('varChol:badGamma', ...
          'sum(Gamma(:)) must be positive for a nonzero semivariogram matrix.');
    end
    del=nrm2Ge/(eGe); % Expected (over)estimate of threshold; checked below
   rankG=0;
  A=del*ones(n)-Gamma; 
  dgA = diag(A); % initialize diagonal
  refPiv=max(dgA);
    p = 1:n;       % initial permutation vector
    R = zeros(n);  % storage for upper-triangular factor
% 
   for k = 1:n
    % Choose pivot: largest remaining diagonal element
        [piv, jrel] = max(dgA(k:n));
         j = jrel + k - 1;
    % Truncate when remaining diag entries are negligible
        if piv <= n*eps*refPiv
            break   
        else
            rankG = rankG + 1;
        end
    % Apply permutation k <-> j to A and p (dgA is recomputed from A
    %  after each reduction step, so it need not be permuted here)
        if j ~= k
            % Permute rows and columns of A
            A([k j], :) = A([j k], :);
            A(:, [k j]) = A(:, [j k]);
            % Record permutation 
            p([k j]) = p([j k]);
            % Permute previous columns of R for consistency
            if k > 1
                R(1:k-1,[k j]) = R(1:k-1,[j k]);
            end
        end
    % Reduction step:
    % Compute k-th diagonal entry of R
        R(k,k) = sqrt(A(k,k));
    % Compute k-th row of R (above diagonal in columns k+1..n)
        if k < n
            R(k, k+1:n) = A(k, k+1:n) / R(k,k);
        % Schur complement update of trailing submatrix
            A(k+1:n, k+1:n) = A(k+1:n, k+1:n) - R(k, k+1:n).' * R(k, k+1:n);
        % Update diagonal of updated A
            dgA(k+1:n) = diag(A(k+1:n, k+1:n));
        end
   end % reduction loop
   %
 % Check that del was large enough for del*ones(n)-Gamma to be positive
 %  semidefinite. If it is, the trailing Schur complement left at
 %  truncation is PSD with diagonal <= n*eps*refPiv, so every entry is
 %  bounded by that in magnitude. A clearly negative diagonal entry or a
 %  large off-diagonal entry means the factorization stopped at an
 %  indefinite remainder and R'*R misses part of the matrix.
    if rankG < n
        S = A(rankG+1:n, rankG+1:n);
        tol = sqrt(eps)*refPiv;
        if min(diag(S)) < -tol || max(abs(S(:))) > tol
            warning('varChol:delTooSmall', ...
              ['del = %g appears too small: del*ones(n)-Gamma is not ' ...
               'positive semidefinite (truncated Schur complement has ' ...
               'min diag %.3e, max |entry| %.3e). R''*R is not a valid ' ...
               'factorization.'], del, min(diag(S)), max(abs(S(:))));
        end
    end
   % 
 % Truncate R
    R = R(1:rankG,:);  
end %varChol