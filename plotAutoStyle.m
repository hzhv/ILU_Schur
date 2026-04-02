function plotAutoStyle(Y, lineWidth, linestyle, marker, sync_factor)
    colors = {'m', 'r', 'g', 'b', 'c'};
    % markers = {'<','d','v','>','^','p','h'};
    if nargin < 5 || isempty(sync_factor) == 1, 
        for i = 1:numel(Y)
            c = colors{mod(i-1, numel(colors))+1};
            semilogy(Y{i}, ...
                 'Color', c, ...
                 'Marker', marker, ...
                 'LineStyle', linestyle, ...
                 'LineWidth', lineWidth, ...
                 'MarkerSize', 3);
            hold on;
        end
    else
        for i = 1:numel(Y)
            c = colors{mod(i-1, numel(colors))+1};
            semilogy( ...
                 [1, (2:size(Y{i},1))*sync_factor{i}], ...
                 Y{i}, ...
                 'Color', c, ...
                 'Marker', marker, ...
                 'LineStyle', linestyle, ...
                 'LineWidth', lineWidth, ...
                 'MarkerSize', 3);
            hold on;
        end
    end
    
    
    grid on;
    % 
    % if size(Y) > 12
        lb_defl = {
            "MinRes(S, defl\_64)", 
            "MinRes(S, defl\_64(ilu0(S)))",
            "MinRes(S, defl\_64(DD(S, [1 1 2 4])))", 
            "MinRes(S, defl\_64(ubf(S)))", 
            "MinRes(A, defl\_64)", 
            "MinRes(A, defl\_64(ilu0(A)))",
            "MinRes(A, defl\_64(DD(A, [1 1 2 4])))", 
            "MinRes(A, defl\_64(ubf(A)))", 
            "MinRes(S, defl\_1024)", 
            "MinRes(S, defl\_1024(ilu0(S)))",
            "MinRes(S, defl\_1024(DD(S, [1 1 2 4])))", 
            "MinRes(S, defl\_1024(ubf(S)))", 
            "MinRes(A, defl\_1024)", 
            "MinRes(A, defl\_1024(ilu0(A)))",
            "MinRes(A, defl\_1024(DD(A, [1 1 2 4])))", 
            "MinRes(A, defl\_1024(ubf(A)))", 
            "MinRes(S, defl\_16384)", 
            "MinRes(S, defl\_16384(ilu0(S)))",
            "MinRes(S, defl\_16384(DD(S, [1 1 2 4])))", 
            "MinRes(S, defl\_16384(ubf(S)))", 
            "MinRes(A, defl\_16384)", 
            "MinRes(A, defl\_16384(ilu0(A)))",
            "MinRes(A, defl\_16384(DD(A, [1 1 2 4])))", 
            "MinRes(A, defl\_16384(ubf(A)))"};
  
    % 
    %    lb_l2 = {
    %        "MinRes(S)",
    %        "MinRes(S, ilu0(S))",
    %        "MinRes(S, DD(S, [1 1 2 4]))",
    %        "MinRes(S, defl)",
    %        "MinRes(S, defl(ilu0(S)))",
    %        "MinRes(S, defl(DD(S, [1 1 2 4])))",
    %        "MinRes(A)",
    %        "MinRes(A, ilu0(A))",
    %        "MinRes(A, DD(S, [1 1 2 4]))",
    %        "MinRes(A, defl)",
    %        "MinRes(A, defl(ilu0(A)))",
    %        "MinRes(A, defl(DD(A, [1 1 2 4])))"
    %    }
    % end

    
end