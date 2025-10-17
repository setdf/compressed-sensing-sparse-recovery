clear; clc; close all;
load hw7.mat

%% Subset Selection
tic;
N0 = 3;
N = size(D, 2);
combinations = nchoosek(1:N, N0);
num_comb = size(combinations, 1);
errors = zeros(num_comb, 1);

for i = 1:num_comb
    cols = combinations(i, :);
    D_sub = D(:, cols);
    s_sub = pinv(D_sub) * x;
    errors(i) = norm(x - D_sub * s_sub);
end    

[~, best_idx] = min(errors);
disp('Subset Selection')
best_columns_subsel = combinations(best_idx, :)
s_sub_subsel = (pinv(D(:, best_columns_subsel)) * x)'
toc
%% norm 2
s_norm2 = pinv(D) * x;
%% Matching Pursuit
% knowing N0
xr = x;
best_columns_mp = zeros(1, N0);
s_sub_mp = zeros(1, N0);
for i = 1:N0
    inner_prods = D' * xr;
    [~, max_idx] = max(abs(inner_prods));
    best_columns_mp(i) = max_idx;
    s_sub_mp(i) = inner_prods(max_idx);
    xr = xr - inner_prods(max_idx) * D(:, max_idx);
end
disp('Matching Pursuit')
best_columns_mp
s_sub_mp
% not knowing N0
xr = x;
best_columns_mp = [];
s_sub_mp = [];
while true
    inner_prods = D' * xr;
    [max_val, max_idx] = max(abs(D' * xr));
    best_columns_mp = [best_columns_mp max_idx];
    s_sub_mp = [s_sub_mp inner_prods(max_idx)];
    xr = xr - inner_prods(max_idx) * D(:, max_idx);
    sr = pinv(D(:, best_columns_mp)) * x;
    error = norm(x - D(:, best_columns_mp) * sr) ^ 2 / norm(x) ^ 2;
    if error < 0.01
        break
    end
end
disp('Matching Pursuit without N0')
best_columns_mp
s_sub_mp
%% Orthogonal Matching Pursuit
xr = x;
best_columns_omp = zeros(1, N0);
for i = 1:N0
    inner_prods = D' * xr;
    [~, max_idx] = max(abs(inner_prods));
    best_columns_omp(i) = max_idx;
    if i == 1
        s_sub_omp = inner_prods(max_idx);
        xr = xr - inner_prods(max_idx) * D(:, max_idx);
    else
        s_sub_omp = pinv(D(:, best_columns_omp(1:i))) * x;
        xr = x - D(:, best_columns_omp(1:i)) * s_sub_omp;
    end
end
disp('Orthogonal Matching Pursuit')
best_columns_omp
s_sub_omp'
% not knowing N0
xr = x;
best_columns_omp = [];
i = 1;
while true
    inner_prods = D' * xr;
    [~, max_idx] = max(abs(inner_prods));
    best_columns_omp = [best_columns_omp max_idx];
    if i == 1
        s_sub_omp = inner_prods(max_idx);
        xr = xr - inner_prods(max_idx) * D(:, max_idx);
    else
        s_sub_omp = pinv(D(:, best_columns_omp(1:i))) * x;
        xr = x - D(:, best_columns_omp(1:i)) * s_sub_omp;
    end
    error = norm(x - D(:, best_columns_omp) * s_sub_omp) ^ 2 / norm(x) ^ 2;
    if error < 0.01
        break
    end
    i = i + 1;
end
disp('Matching Pursuit without N0')
best_columns_omp
s_sub_omp = (pinv(D(:, best_columns_omp)) * x)'
%% Basis Pursuit
f = ones(2*N,1);
Aeq=[D -D];
lb = zeros(2*N,1);
beq = x;
options = optimoptions('linprog','Display','none');
y_hat = linprog(f, [], [], Aeq, beq, lb, [], options);
sn_plus = y_hat(1:N);
sn_minus = y_hat(N+1:end);
s_bp = sn_plus - sn_minus;
disp('Basis Pursuit')
best_columns_bp = find(s_bp ~= 0)'
s_sub_bp = s_bp(best_columns_bp)'

%% Iteratively Reweighted Least Square
w = ones(N, 1);
for itr = 1:10
    s_n = inv(diag(w)) * D' * inv(D * inv(diag(w)) * D') * x;
    w = 1 ./ abs(s_n);
end
disp('Iteratively Reweighted Least Square')
best_columns_irls = find(abs(s_n) > 0.1)'
s_sub_irls = s_n(best_columns_irls)'
