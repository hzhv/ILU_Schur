function [x, flag, relres, iters, resvec, alpha_vec] = min_res_sd(a, b, tol, maxit, M1, M2, x0)
    n = size(a,1);
    if nargin < 7 || isempty(x0)
        x = zeros(n, 1);
    else
        x = x0;
    end
    
    if isempty(M2)
        M2 = @(v) v; 
    end
    
    alpha_vec = [];
    iters = 0;
    r = b - a*x;
    resvec = [norm(r)];
    flag = 0;
    
    while norm(r)/norm(b) > tol
        kr = M2(r);     % kr = precond * r
        p = a*kr;       % Schur s=A00-A01A11^{-1}A10
                        % apply_S = @(x) Schur
                        % min_res_sd(apply_S, b); % 2 sync per 1 iter

        alpha = (p' * r) / (p' * p);
        alpha_vec = [alpha_vec; alpha];

        x = x + kr*alpha;
        r = r - p * alpha;
        % r = b - a*x;  % less numerical errors
        resvec = [resvec; norm(r)];
        iters = iters + 1;
        if iters >= maxit
            fprintf("Not converged to %f, reach the maxit %d\n", tol, maxit);
            fprintf("Last relres = %d\n\n", norm(r)/norm(b));
            flag = 1;
            break;
        end
    end
    
    relres = norm(r)/norm(b);
end
