% function hx = getSyncs(res_cell, sync_cell)
%     % Schur Complement takes 2 sync, s = A00-A01*inv(A11)*A10
%     % ilu0 takes 6, 3 sync for each fector, U\L\x
%     % dd takes 0 sync
%     % fsai takes 2, 1 sync for each factor
%     % MinRes takes 1 sync
% 
%     replica = @(v, n) repelem(v, n);
%     hx = cellfun (replica, res_cell, sync_cell, 'UniformOutput', false);
% end

r_H_64       = load("./fig/results/results_Heather_64_all.mat").r;
r_H_1024defl = load("./fig/results/results_Heather_1024_Defl.mat").r;
r_H_defl     = [r_H_64{6:9}, r_H_64{16:19}, r_H_1024defl];

r_L2_64defl = load("./fig/results/results_L2_64_Defl.mat").r;
r_L2_1024   = load("./fig/results/results_L2_1024s_all.mat").r;
r_L2_defl   = [r_L2_64defl, r_L2_1024{6:9}, r_L2_1024{16:19}];

r_L1_64 = load("./fig/results/results_L1_64S_all.mat").r_L1_64;
r_L1_1024defl = load("./fig/results/results_L1_1024_Defl.mat").r;
r_L1_16384defl = load("./fig/results/results_L1_16384_Defl.mat").r;
r_L1_defl = [r_L1_64{5:8}, r_L1_64{13:16}, r_L1_1024defl, r_L1_16384defl]; 

sync_L2_factor = ...
{
    2;     %  MinRes(S)
    2+6;   % "MinRes(S, ilu0(S))"
    2;     % "MinRes(S, DD(S, [1 1 2 4]))"
    2+2;   % "MinRes(S, ubf(S))"
    2+2;   % "minRes(S, ubf(S, [1 1 2 4]))"
    2;     %  MinRes(S, defl)
    8;     % "MinRes(S, defl(ilu0(S)))"
    2;     % "MinRes(S, defl(DD(S, [1 1 2 4])))"
    4;     % "MinRes(S, defl(ubf(S)))"
    4      % "minRes(S, defl(ubf(S, [1 1 2 4])))"

    1;     %  MinRes(A)
    1+6;   % "MinRes(A, ilu0(A))"
    1;     % "MinRes(A, DD(A, [1 1 2 4]))"
    1+2;   % "MinRes(A, ubf(A))"
    1+2;   % "minRes(A, ubf(A, [1 1 2 4]))"
    1;     %  MinRes(A, defl)
    7;     % "MinRes(A, defl(ilu0(A)))"
    1;     % "MinRes(A, defl(DD(A, [1 1 2 4])))"
    3;     % "MinRes(A, defl(ubf(A)))"
    3      % "MinRes(A, defl(ubf(A, [1 1 2 4])))"
 };


sync_L1_factor = ...
{
    2;   %  MinRes(S)
    2+6; % "MinRes(S, ilu0(S))"
    2;   % "MinRes(S, DD(S, [1 1 2 4]))"
    2+2; % "MinRes(S, ubf(S))"
    2;     %  MinRes(S, defl)
    8;     % "MinRes(S, defl(ilu0(S)))"
    2;     % "MinRes(S, defl(DD(S, [1 1 2 4])))"
    4;     % "MinRes(S, defl(ubf(S)))"

    1;     %  MinRes(A)
    1+6;   % "MinRes(A, ilu0(A))"
    1;     % "MinRes(A, DD(A, [1 1 2 4]))"
    1+2;   % "MinRes(A, ubf(A))"
    1;     %  MinRes(A, defl)
    7;     % "MinRes(A, defl(ilu0(A)))"
    1;     % "MinRes(A, defl(DD(A, [1 1 2 4])))"
    3;     % "MinRes(A, defl(ubf(A)))"
 };

sync_L1_defl_factor = ...
{   
    % 64
    2;     %  MinRes(S, defl)
    8;     % "MinRes(S, defl(ilu0(S)))"
    2;     % "MinRes(S, defl(DD(S, [1 1 2 4])))"
    4;     % "MinRes(S, defl(ubf(S)))"
    1;     %  MinRes(A, defl)
    7;     % "MinRes(A, defl(ilu0(A)))"
    1;     % "MinRes(A, defl(DD(A, [1 1 2 4])))"
    3;     % "MinRes(A, defl(ubf(A)))"
    
    % 1024
    2;     %  MinRes(S, defl)
    8;     % "MinRes(S, defl(ilu0(S)))"
    2;     % "MinRes(S, defl(DD(S, [1 1 2 4])))"
    4;     % "MinRes(S, defl(ubf(S)))"
    1;     %  MinRes(A, defl)
    7;     % "MinRes(A, defl(ilu0(A)))"
    1;     % "MinRes(A, defl(DD(A, [1 1 2 4])))"
    3;     % "MinRes(A, defl(ubf(A)))"
    
    % 16384
    2;     %  MinRes(S, defl)
    8;     % "MinRes(S, defl(ilu0(S)))"
    2;     % "MinRes(S, defl(DD(S, [1 1 2 4])))"
    4;     % "MinRes(S, defl(ubf(S)))"
    1;     %  MinRes(A, defl)
    7;     % "MinRes(A, defl(ilu0(A)))"
    1;     % "MinRes(A, defl(DD(A, [1 1 2 4])))"
    3;     % "MinRes(A, defl(ubf(A)))"
 };


sync_L2_defl_factor = ...
{
    % 64
    2;     %  MinRes(S, defl)
    8;     % "MinRes(S, defl(ilu0(S)))"
    2;     % "MinRes(S, defl(DD(S, [1 1 2 4])))"
    4;     % "MinRes(S, defl(ubf(S)))"
    % 1+2+2; % "minRes(S, defl(ubf(S, [1 1 2 4])))"
    1;     %  MinRes(A, defl)
    7;     % "MinRes(A, defl(ilu0(A)))"
    1;     % "MinRes(A, defl(DD(A, [1 1 2 4])))"
    3;     % "MinRes(A, defl(ubf(A)))"
    % 3  ;   % "minRes(A, defl(ubf(A, [1 1 2 4])))"

    % 1024
    2;     %  MinRes(S, defl)
    8;     % "MinRes(S, defl(ilu0(S)))"
    2;     % "MinRes(S, defl(DD(S, [1 1 2 4])))"
    4;     % "MinRes(S, defl(ubf(S)))"
    % 1+2+2; % "minRes(S, defl(ubf(S, [1 1 2 4])))"
    1;     %  MinRes(A, defl)
    7;     % "MinRes(A, defl(ilu0(A)))"
    1;     % "MinRes(A, defl(DD(A, [1 1 2 4])))"
    3;     % "MinRes(A, defl(ubf(A)))"
    % 3  ;   % "minRes(A, defl(ubf(A, [1 1 2 4])))"
 };


lb_L1_defl = {
"MinRes(S, defl\_64)",
"MinRes(S, defl\_64(ilu0(S)))",
"minRes(S, defl\_64(DD(S, [1 1 2 4])))",
"minRes(S, defl\_64(ubf(S)))",
"MinRes(A, defl\_64)",
"MinRes(A, defl\_64(ilu0(A)))",
"MinRes(A, defl\_64(DD(A, [1 1 2 4])))",
"minRes(A, defl\_64(ubf(A)))",
"MinRes(S, defl\_1024)",
"MinRes(S, defl\_1024(ilu0(S)))",
"MinRes(S, defl\_1024(DD(S)))",
"minRes(S, defl\_1024(ubf(S)))",
"MinRes(A, defl\_1024)",
"MinRes(A, defl\_1024(ilu0(A)))",
"MinRes(A, defl\_1024(DD(A)))",
"minRes(A, defl\_1024(ubf(A)))",
"MinRes(S, defl\_16384)",
"MinRes(S, defl\_16384(ilu0(S)))",
"MinRes(S, defl\_16384(DD(S)))",
"minRes(S, defl\_16384(ubf(S)))",
"MinRes(A, defl\_16384)",
"MinRes(A, defl\_16384(ilu0(A)))",
"MinRes(A, defl\_16384(DD(A)))",
"minRes(A, defl\_16384(ubf(A)))"
};

lb_L2_defl = {
"MinRes(S, defl\_64)",
"MinRes(S, defl\_64(ilu0(S)))",
"minRes(S, defl\_64(DD(S, [1 1 2 4])))",
"minRes(S, defl\_64(ubf(S)))",
% "minRes(S, defl\_64(ubf(S, [1 1 2 4])))",
"MinRes(A, defl\_64)",
"MinRes(A, defl\_64(ilu0(A)))",
"MinRes(A, defl\_64(DD(A, [1 1 2 4])))",
"minRes(A, defl\_64(ubf(A)))",
% "minRes(A, defl\_64(ubf(A, [1 1 2 4])))",
"MinRes(S, defl\_1024)",
"MinRes(S, defl\_1024(ilu0(S)))",
"MinRes(S, defl\_1024(DD(S)))",
"minRes(S, defl\_1024(ubf(S)))",
% "minRes(S, defl\_1024(ubf(S, [1 1 2 4])))",
"MinRes(A, defl\_1024)",
"MinRes(A, defl\_1024(ilu0(A)))",
"MinRes(A, defl\_1024(DD(A)))",
"minRes(A, defl\_1024(ubf(A)))",
% "minRes(A, defl\_1024(ubf(A, [1 1 2 4])))",
};

lb_L2 = {
    "MinRes(S)",
    "MinRes(S, ilu0(S))",
    "MinRes(S, DD(S,[1 1 2 4]))",
    "MinRes(S, ubf(S))",
    "MinRes(S, ubf(S, [1 1 2 4]))",
    "MinRes(S, defl)",
    "MinRes(S, defl(ilu0(S)))",
    "minRes(S, defl(DD(S, [1 1 2 4])))",
    "minRes(S, defl(ubf(S)))",
    "minRes(S, defl(ubf(S, [1 1 2 4])))",

    "MinRes(A)",
    "MinRes(A, ilu0(A))",
    "MinRes(A, DD(A,[1 1 2 4]))",
    "MinRes(A, ubf(A))",
    "MinRes(A, ubf(A, [1 1 2 4]))",
    "MinRes(A, defl)",
    "MinRes(A, defl(ilu0(A)))",
    "minRes(A, defl(DD(A, [1 1 2 4])))",
    "minRes(A, defl(ubf(A)))",
    "minRes(A, defl(ubf(A, [1 1 2 4])))"
    };

lb_L1 = {
    "MinRes(S)",
    "MinRes(S, ilu0(S))",
    "MinRes(S, DD(S,[1 1 2 4]))",
    "MinRes(S, ubf(S))",
    "MinRes(S, defl)",
    "MinRes(S, defl(ilu0(S)))",
    "minRes(S, defl(DD(S, [1 1 2 4])))",
    "minRes(S, defl(ubf(S)))",

    "MinRes(A)",
    "MinRes(A, ilu0(A))",
    "MinRes(A, DD(A,[1 1 2 4]))",
    "MinRes(A, ubf(A))",
    "MinRes(A, defl)",
    "MinRes(A, defl(ilu0(A)))",
    "minRes(A, defl(DD(A, [1 1 2 4])))",
    "minRes(A, defl(ubf(A)))"
    };