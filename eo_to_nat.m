function [p,P,A_nat] = eo_to_nat(A_eo, Nx,Ny,Nz,Nt, bs)   
    % Transform the eo permuted operater which from CHROMA to natural ordering
    Nxh = Nx / 2;
    V = Nx * Ny * Nz * Nt;
    N = bs * V;

    p = zeros(N,1);

    for t = 0:Nt-1
        for z = 0:Nz-1
            for y = 0:Ny-1
                for x = 0:Nx-1
                    X  = mod(x + y + z + t, 2);
                    xh = floor(x / 2);

                    nat_site = x  + Nx  * (y + Ny * (z + Nz * t));
                    eo_site  = xh + Nxh * (y + Ny * (z + Nz * (t + Nt * X)));

                    nat_block = nat_site * bs + (1:bs);
                    eo_block  = eo_site  * bs + (1:bs);

                    p(nat_block) = eo_block;
                end
            end
        end
    end

    P = sparse(1:N, p, 1, N, N);
    A_nat = A_eo(p, p);
end
