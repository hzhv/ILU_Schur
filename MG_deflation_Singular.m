function [sol_x, res_inner, inner_iter_vec, resvec_outer, outer_iters] = MG_deflation_Singular( ...
    A, rhs, u, v, ...
    tol_inner, maxit_inner, ...
    tol_outer, maxit_outer, ...
    precond, M_smo, solver)

if nargin < 10 || isempty(solver) || strcmpi(solver, 'bicgstab')
    solver = @(A,b,tol,maxit,M1,M2,x0) bicgstab(A,b,tol,maxit,[],M2,x0);
else
    solver = @(A,b,tol,maxit,M1,M2,x0) min_res_sd(A,b,tol,maxit,[],M2,x0);
end

res_inner = {};
inner_iter_vec = [];
total_inner_iters = 0;   

if precond == 0      % unprec
    M2 = [];
elseif precond == 1  % deflation w/ unprec. smoother
    M2 = @(x) MGDeflation(x, []);
elseif precond == 2  % M2 = ilu0 
    M2 = M_smo;
elseif precond == 3  % deflation w/ ilu(0) smoother
    M2 = @(x) MGDeflation(x, M_smo);
elseif precond == 4  
    M2 = M_smo;      % M2 = other preconds
elseif precond == 5  % deflation w/ other precond smoothers
    M2 = @(x) MGDeflation(x, M_smo);
end
% % grid level 1
[sol_x, ~, relres, outer_iters, resvec_outer] = solver(A, rhs, tol_outer, maxit_outer, [], M2, []); % A M^{-1} y = rhs
                                                                                                    % x = M^{-1}y
% fprintf('Outer iters: %d\n', outer_iters);
% fprintf('Last Relative Residual: %d\n', relres)
% fprintf('Total iters: %d\n', total_iters);

    function y = MGDeflation(b_in, M2) 
        % u * inv(v'Au) v' * b_in
        vtAu = v'*A*u;
        if size(u, 2) <= 2048
            inv_time = @(x) vtAu \ x;         % u is actually v of A, s.vec of inv(A)
            coarse = u * inv_time(v'*b_in);   % course, y_coarse = A^{-1} P b
            
            P = @(x) A * (u*inv_time(v'*x));
            % rtilde = b_in - P(b_in);        % smoother, z = A^{-1} (I - P) b resvec_inner
        else

            % % u * inv(v'Au) v' * b_in
            invvt = solve_coarse(vtAu, v'*b_in);
            coarse = u * invvt;
        end
         
        % % inv(A)b = inv(A)Pb + inv(A)(I-P)b
        % % grid level 2
        [y, flag, relres2, it2, resvec2] = gmres(A, b_in, maxit_inner, tol_inner, 1, [], M2, coarse);
        % if flag~= 0 
        %     fprintf("Level 2 gmres didn't converge, last relres = %f\n", it2, relres2);
        % end
        gmres_iter = (it2(1)-1)*maxit_inner + it2(2);
        
        total_inner_iters = total_inner_iters + gmres_iter;       

        res_inner{end+1} = resvec2;
        inner_iter_vec(end+1) = gmres_iter;
    end

    function inv_time = solve_coarse(op, rhs)
        % grid level 3
        disp("start solving coarse operator...")
        [inv_time, flag, relres3, it3] = gmres(op, rhs, 10, 0.01, 100, [], M_smo);
        if flag~= 0 
            fprintf("Level 3 (coarse) solver didn't converge, last relres = %f\n", it3, relres3);
        end
    end 

end