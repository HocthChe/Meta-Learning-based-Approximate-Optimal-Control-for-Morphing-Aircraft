%%
% No_CL.m
% Identification comparison with and without concurrent learning (CL).
%
% The CL estimator follows the paper:
%   xhat_dot = Phi(x) * ahat + g(x) * u + Gx * (x - xhat)
%   ahat_dot = Pi_a * Phi(x)' * (x - xhat)
%            + Pi_a * g_a * sum_j Phi(x_j)' * (y_j - Phi(x_j) * ahat)
%
% Put this file in the same folder as xi.m. The morphing command is called
% directly from that local xi.m file.

function [result, metrics, metricsTable, cfg] = No_CL(No_CL_overrides)

if nargin < 1 || isempty(No_CL_overrides)
    No_CL_overrides_local = struct();
else
    No_CL_overrides_local = No_CL_overrides;
end
close all;
clc;

global m g Ix Iy Iz rho qbar Ma Ca S Td a xi_b %#ok<NUSED,GVMIS>

scriptDir = fileparts(mfilename('fullpath'));
if isempty(scriptDir)
    scriptDir = pwd;
end
oldDir = pwd;
cleanupObj = onCleanup(@() cd(oldDir)); %#ok<NASGU>
cd(scriptDir);

%% 加载共同表示函数
load('weight_SSML.mat', 'W_phi', 'B_phi');
tf = {'poslin', 'poslin', 'purelin', 'purelin'};

W = cellfun(@(x) x * 1, W_phi, 'UniformOutput', false);
B = B_phi;

%% Tunable estimator and history-stack parameters
cfg.dt = 0.01;
cfg.Nt = 12000;
cfg.featureLayer = 4;

cfg.Gx = 10 * eye(5);
cfg.Pi_a = 0.01 * eye(25);
cfg.g_a = 0.03;
cfg.ahat0 = 0.1 * ones(25, 1);

cfg.historySize = 50;
cfg.minHistoryCount = 5;
cfg.minLambdaForCL = 1e-8;
cfg.stackSeparation = 1e-6;
cfg.stackUpdateStride = 1;
cfg.historyMode = 'recent';
cfg.clStopTime = 40;
cfg.clStartTime = 0;
cfg.clRampTime = 0;
cfg.clNormalizeHistory = false;
cfg.clFilterAlpha = 0.02;
cfg.clTermMaxNorm = 1e4;
cfg.ahatDotMaxNorm = inf;
cfg.plotSmoothWindow = 201;

cfg.resultsDir = fullfile(scriptDir, 'No_CL_CL_results');
cfg.figureVisible = 'on';
cfg.lineWidth = 1.15;
cfg.xn0 = [35; 0.01; 0.01; 0; 4980];
cfg.makePlots = true;
cfg.quiet = false;

cfg = applyOverrides(cfg, No_CL_overrides_local);

if ~exist(cfg.resultsDir, 'dir')
    mkdir(cfg.resultsDir);
end

model = buildMorphingModel();
result = simulateEstimators(model, W, B, tf, cfg);
[metricsTable, metrics] = summarizeMetrics(result, cfg);

if ~cfg.quiet
    disp(metricsTable);
end
save(fullfile(cfg.resultsDir, 'No_CL_CL_results.mat'), 'result', 'metrics', 'metricsTable', 'cfg');
writetable(metricsTable, fullfile(cfg.resultsDir, 'Table3_CL_ablation.csv'));

if cfg.makePlots
    plotPaperFigures(result, metricsTable, cfg);
end

if cfg.quiet
    return;
end

if metrics.rmseCL < metrics.rmseNoCL && metrics.iaeCL < metrics.iaeNoCL
    fprintf('CL improves estimation: RMSE %.6g -> %.6g, IAE %.6g -> %.6g, final error %.6g -> %.6g.\\n', ...
        metrics.rmseNoCL, metrics.rmseCL, metrics.iaeNoCL, metrics.iaeCL, metrics.finalNoCL, metrics.finalCL);
else
    warning('CL did not beat the no-CL estimator with the current gains. Tune cfg.g_a, cfg.Pi_a, or history-stack settings.');
end

end

%% Local functions
function cfg = applyOverrides(cfg, overrides)
    if isempty(overrides) || ~isstruct(overrides)
        return;
    end

    names = fieldnames(overrides);
    for i = 1:numel(names)
        cfg.(names{i}) = overrides.(names{i});
    end
end

function model = buildMorphingModel()
    syms x1 x2 x3 x4 x5 xi_b;

    m = 1247;
    g = 9.8;
    Iy = 4067.5;
    Td = 21.3;
    Ca = 1.74;
    S = 17.09;

    xe = [40; ...
        -0.0546 * xi_b^3 + 0.1626 * xi_b^2 - 0.2282 * xi_b + 0.1655; ...
        -0.0546 * xi_b^3 + 0.1626 * xi_b^2 - 0.2282 * xi_b + 0.1655; ...
        0; ...
        5000];
    ur = [0.0071 * xi_b^3 - 0.0254 * xi_b^2 - 0.0969 * xi_b - 0.2687; ...
        -31.4718 * xi_b^3 + 79.9797 * xi_b^2 - 75.5495 * xi_b + 54.9813];

    V = x1 + xe(1);
    alpha = x2 + xe(2);
    theta = x3 + xe(3);
    q = x4 + xe(4);
    h = (x5 + xe(5)) / 1000;
    a = 20.0468 * sqrt(288.15 - 6.5 * h);
    Ma = V / a;
    rho = 1.225 * ((1 - h / 44.3308)^4.2559);
    qbar = 0.5 * rho * V^2;

    CL_a0 = 0.0098 * Ma + 0.4890 * xi_b + 0.3340;
    CL_a = -0.0001 * h - 1.0597 * Ma + 6.0872 * xi_b + 5.9792;
    CL_de = -0.0013 * h + 0.0316 * Ma + 0.4099;
    CL_q = 0.8710 * Ma + 5.1386 * xi_b + 9.6995;

    CD_a0 = 0.0005 * h - 0.0277 * Ma + 0.0142 * xi_b + 0.0288;
    CD_a = 0.0001 * h + 0.0325 * Ma + 0.0906 * xi_b + 0.1883;
    CD_a2 = -0.0011 * h - 1.2434 * Ma + 0.1408 * xi_b + 2.1775;

    CM_a0 = -0.0001 * h + 0.0031 * Ma - 0.2436 * xi_b + 0.0121;
    CM_a = -0.0001 * h - 0.0922 * Ma - 1.4954 * xi_b - 1.6444;
    CM_d = 0.0030 * h - 0.1256 * Ma - 0.9766;
    CM_q = -0.6857 * Ma - 1.0762 * xi_b - 18.1012;

    f = [(-1 / m) * qbar * S * (CD_a0 + CD_a * alpha + CD_a2 * alpha^2) - g * sin(theta - alpha); ...
        (-1 / (m * V)) * qbar * S * (CL_a0 + CL_a * alpha + CL_q * (Ca / (2 * V) * q)) + q + g / V * cos(theta - alpha); ...
        q; ...
        (1 / Iy) * qbar * S * Ca * (CM_a0 + CM_a * alpha + CM_q * (Ca / (2 * V) * q)); ...
        V * sin(theta - alpha)];
    gfun = [0, 1 / m * Td * cos(alpha); ...
        (-1 / (m * V)) * qbar * S * CL_de, (-1 / (m * V)) * Td * sin(alpha); ...
        0, 0; ...
        (1 / Iy) * qbar * S * Ca * CM_d, 0; ...
        0, 0];

    model.f = matlabFunction(f, 'Vars', {x1, x2, x3, x4, x5, xi_b});
    model.g = matlabFunction(gfun, 'Vars', {x1, x2, x3, x4, x5, xi_b});
    model.ur = matlabFunction(ur, 'Vars', {xi_b});
    model.xe = matlabFunction(xe, 'Vars', {xi_b});
end

function result = simulateEstimators(model, W, B, tf, cfg)
    nx = 5;
    nParam = size(cfg.Pi_a, 1);

    Nt = cfg.Nt;
    dt = cfg.dt;
    tt = zeros(1, Nt);
    xxi = zeros(1, Nt);
    xs = zeros(nx, Nt);
    xeq = zeros(nx, Nt);
    fk = zeros(nx, Nt);
    fhatNoCL = zeros(nx, Nt);
    fhatCL = zeros(nx, Nt);
    xhatNoCL = zeros(nx, Nt);
    xhatCL = zeros(nx, Nt);
    ahatNoCL = zeros(nParam, Nt);
    ahatCL = zeros(nParam, Nt);
    u = zeros(2, Nt);
    efNoCL = zeros(1, Nt);
    efCL = zeros(1, Nt);
    exNoCL = zeros(1, Nt);
    exCL = zeros(1, Nt);
    stackCount = zeros(1, Nt);
    lambdaPhi = zeros(1, Nt);

    xxi(1) = xi(tt(1));
    xeq(:, 1) = model.xe(xxi(1));
    x0 = cfg.xn0 - xeq(:, 1);
    xs(:, 1) = x0;
    xhatNoCL(:, 1) = x0;
    xhatCL(:, 1) = x0;
    ahatNoCL(:, 1) = cfg.ahat0;
    ahatCL(:, 1) = cfg.ahat0;

    [phi0, ~] = makeRegressor(W, B, tf, xs(:, 1), cfg.featureLayer);
    stack = initHistoryStack(length(phi0), nx, cfg.historySize);
    clTermFiltered = zeros(nParam, 1);

    for k = 2:Nt
        kk = k - 1;
        u(:, kk) = excitationInput(kk);

        f_x = model.f(xs(1, kk), xs(2, kk), xs(3, kk), xs(4, kk), xs(5, kk), xxi(kk));
        g_x = model.g(xs(1, kk), xs(2, kk), xs(3, kk), xs(4, kk), xs(5, kk), xxi(kk));
        ue = model.ur(xxi(kk));
        fk(:, kk) = f_x + g_x * ue;

        [phi, Phi] = makeRegressor(W, B, tf, xs(:, kk), cfg.featureLayer);
        stack = updateHistoryStack(stack, phi, fk(:, kk), kk, cfg);
        stackCount(kk) = stack.count;
        lambdaPhi(kk) = stack.lambdaMin;

        Ac = fk(:, kk) + g_x * u(:, kk);
        xs(:, k) = xs(:, kk) + Ac * dt;

        errNoCL = xs(:, kk) - xhatNoCL(:, kk);
        fhatNoCL(:, kk) = Phi * ahatNoCL(:, kk);
        ahatNoCL(:, k) = ahatNoCL(:, kk) + dt * (cfg.Pi_a * Phi' * errNoCL);
        xhatNoCL(:, k) = xhatNoCL(:, kk) + dt * (fhatNoCL(:, kk) + g_x * u(:, kk) + cfg.Gx * errNoCL);

        errCL = xs(:, kk) - xhatCL(:, kk);
        fhatCL(:, kk) = Phi * ahatCL(:, kk);
        if tt(kk) <= cfg.clStopTime && stack.count >= cfg.minHistoryCount && stack.lambdaMin > cfg.minLambdaForCL
            clTermRaw = stack.PhiTY - stack.PhiTPhi * ahatCL(:, kk);
            if cfg.clNormalizeHistory
                clTermRaw = clTermRaw / max(stack.count, 1);
            end
            clTermRaw = clActivationScale(tt(kk), cfg) * clTermRaw;
        else
            clTermRaw = zeros(nParam, 1);
        end
        clTermNorm = norm(clTermRaw, 2);
        if isfinite(cfg.clTermMaxNorm) && clTermNorm > cfg.clTermMaxNorm
            clTermRaw = (cfg.clTermMaxNorm / (clTermNorm + eps)) * clTermRaw;
        end
        clTermFiltered = (1 - cfg.clFilterAlpha) * clTermFiltered + cfg.clFilterAlpha * clTermRaw;
        clTerm = clTermFiltered;
        ahatDotCL = cfg.Pi_a * Phi' * errCL + cfg.Pi_a * cfg.g_a * clTerm;
        ahatDotNorm = norm(ahatDotCL, 2);
        if isfinite(cfg.ahatDotMaxNorm) && ahatDotNorm > cfg.ahatDotMaxNorm
            ahatDotCL = (cfg.ahatDotMaxNorm / (ahatDotNorm + eps)) * ahatDotCL;
        end
        ahatCL(:, k) = ahatCL(:, kk) + dt * ahatDotCL;
        xhatCL(:, k) = xhatCL(:, kk) + dt * (fhatCL(:, kk) + g_x * u(:, kk) + cfg.Gx * errCL);

        efNoCL(kk) = norm(fk(:, kk) - fhatNoCL(:, kk), 2);
        efCL(kk) = norm(fk(:, kk) - fhatCL(:, kk), 2);
        exNoCL(kk) = norm(errNoCL, 2);
        exCL(kk) = norm(errCL, 2);

        tt(k) = tt(kk) + dt;
        xxi(k) = xi(tt(k));
        xeq(:, k) = model.xe(xxi(k));
    end

    u(:, Nt) = excitationInput(Nt);
    f_x = model.f(xs(1, Nt), xs(2, Nt), xs(3, Nt), xs(4, Nt), xs(5, Nt), xxi(Nt));
    g_x = model.g(xs(1, Nt), xs(2, Nt), xs(3, Nt), xs(4, Nt), xs(5, Nt), xxi(Nt));
    ue = model.ur(xxi(Nt));
    fk(:, Nt) = f_x + g_x * ue;
    [~, Phi] = makeRegressor(W, B, tf, xs(:, Nt), cfg.featureLayer);
    fhatNoCL(:, Nt) = Phi * ahatNoCL(:, Nt);
    fhatCL(:, Nt) = Phi * ahatCL(:, Nt);
    efNoCL(Nt) = norm(fk(:, Nt) - fhatNoCL(:, Nt), 2);
    efCL(Nt) = norm(fk(:, Nt) - fhatCL(:, Nt), 2);
    exNoCL(Nt) = norm(xs(:, Nt) - xhatNoCL(:, Nt), 2);
    exCL(Nt) = norm(xs(:, Nt) - xhatCL(:, Nt), 2);
    stackCount(Nt) = stack.count;
    lambdaPhi(Nt) = stack.lambdaMin;

    result.tt = tt;
    result.xi = xxi;
    result.xs = xs;
    result.xn = xs + xeq;
    result.xeq = xeq;
    result.u = u;
    result.fk = fk;
    result.fhatNoCL = fhatNoCL;
    result.fhatCL = fhatCL;
    result.xhatNoCL = xhatNoCL;
    result.xhatCL = xhatCL;
    result.ahatNoCL = ahatNoCL;
    result.ahatCL = ahatCL;
    result.efNoCL = efNoCL;
    result.efCL = efCL;
    result.exNoCL = exNoCL;
    result.exCL = exCL;
    result.stackCount = stackCount;
    result.lambdaPhi = lambdaPhi;
    result.historyStack = stack;
end

function [metricsTable, metrics] = summarizeMetrics(result, cfg)
    tt = result.tt;
    Q = diag([2, 2000, 2000, 2000, 2]);
    R = diag([800, 5]);

    xCost = sum(result.xs .* (Q * result.xs), 1);
    uCost = sum(result.u .* (R * result.u), 1);
    J = trapz(tt, xCost + uCost);

    metrics.rmseNoCL = sqrt(mean(result.efNoCL.^2));
    metrics.rmseCL = sqrt(mean(result.efCL.^2));
    metrics.finalNoCL = result.efNoCL(end);
    metrics.finalCL = result.efCL(end);
    metrics.iaeNoCL = trapz(tt, result.efNoCL);
    metrics.iaeCL = trapz(tt, result.efCL);
    metrics.stateRmseNoCL = sqrt(mean(result.exNoCL.^2));
    metrics.stateRmseCL = sqrt(mean(result.exCL.^2));
    metrics.minLambdaPhiNoCL = 0;
    metrics.minLambdaPhiCL = max(result.lambdaPhi);
    metrics.controlCost = J;

    Method = ["Without CL"; "With CL"];
    RMSE_ef = [metrics.rmseNoCL; metrics.rmseCL];
    Final_ef = [metrics.finalNoCL; metrics.finalCL];
    IAE_ef = [metrics.iaeNoCL; metrics.iaeCL];
    State_RMSE = [metrics.stateRmseNoCL; metrics.stateRmseCL];
    Control_cost_J = [J; J];
    Min_lambda_Phi = [0; metrics.minLambdaPhiCL];
    g_a = [0; cfg.g_a];

    metricsTable = table(Method, RMSE_ef, Final_ef, IAE_ef, State_RMSE, ...
        Control_cost_J, Min_lambda_Phi, g_a);
end

function plotPaperFigures(result, metricsTable, cfg)
    tt = result.tt;
    lw = cfg.lineWidth;
    fhatCLPlot = result.fhatCL;
    if cfg.plotSmoothWindow > 1
        fhatCLPlot = movmean(fhatCLPlot, cfg.plotSmoothWindow, 2);
    end

    fig = figure('Name', 'Fig6_measured_vs_dynamic_estimation', 'Color', 'w', 'Visible', cfg.figureVisible);
    subplotPositions = {[1, 2, 5, 6], [3, 4, 7, 8], ...
        [9, 10, 13, 14], [11, 12, 15, 16], [18, 19, 22, 23]};
    for i = 1:5
        subplot(6, 4, subplotPositions{i});
        plot(tt, result.fk(i, :), 'k-', 'LineWidth', lw);
        hold on;
        plot(tt, fhatCLPlot(i, :), 'r--', 'LineWidth', lw);
        ylabel(sprintf('f_%d', i));
        grid on;
        if i == 1
            legend('Measured y', 'CL estimate', 'Location', 'best');
        end
        if i == 5
            xlabel('t/s');
        end
    end
    saveFigure(fig, cfg.resultsDir, 'Fig6_measured_vs_dynamic_estimation');

    fig = figure('Name', 'FigX_coefficient_evolution', 'Color', 'w', 'Visible', cfg.figureVisible);
    tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    selectedIdx = unique(round(linspace(1, size(result.ahatCL, 1), 6)));
    nexttile;
    plot(tt, result.ahatCL(selectedIdx, :)', 'LineWidth', lw);
    grid on;
    ylabel('selected ahat_i');
    legend(compose('ahat_%d', selectedIdx), 'Location', 'best');
    nexttile;
    plot(tt, vecnorm(result.ahatCL, 2, 1), 'b-', 'LineWidth', lw);
    grid on;
    xlabel('t/s');
    ylabel('$||\hat{a}||$','Interpreter','latex');
    saveFigure(fig, cfg.resultsDir, 'FigX_coefficient_evolution');

    fig = figure('Name', 'FigY_reconstruction_error_comparison', 'Color', 'w', 'Visible', cfg.figureVisible);
    efNoCLPlot = result.efNoCL;
    efCLPlot = result.efCL;
    if cfg.plotSmoothWindow > 1
        efNoCLPlot = movmean(efNoCLPlot, cfg.plotSmoothWindow, 2);
        efCLPlot = movmean(efCLPlot, cfg.plotSmoothWindow, 2);
    end
    plot(tt, efNoCLPlot, 'k--', 'LineWidth', lw);
    hold on;
    plot(tt, efCLPlot, 'r-', 'LineWidth', lw);
    grid on;
    xlabel('t/s');
    ylabel('$e_f = ||y - \Phi(x)\hat{a}||$','Interpreter','latex');
    legend('Without CL', 'With CL', 'Location', 'best');
    title(sprintf('RMSE %.4f -> %.4f, final %.3f -> %.3f', ...
        metricsTable.RMSE_ef(1), metricsTable.RMSE_ef(2), ...
        metricsTable.Final_ef(1), metricsTable.Final_ef(2)));
    saveFigure(fig, cfg.resultsDir, 'FigY_reconstruction_error_comparison');

    fig = figure('Name', 'Fig3_wingspan_deformation_command', 'Color', 'w', 'Visible', cfg.figureVisible);
    plot(tt, result.xi, 'b-', 'LineWidth', lw);
    grid on;
    xlabel('t/s');
    ylabel('xi');
    ylim([-0.05, 1.05]);
    saveFigure(fig, cfg.resultsDir, 'Fig3_wingspan_deformation_command');

    fig = figure('Name', 'FigCL_history_stack_condition', 'Color', 'w', 'Visible', cfg.figureVisible);
    tiledlayout(2, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    nexttile;
    plot(tt, result.stackCount, 'LineWidth', lw);
    grid on;
    ylabel('stack size');
    nexttile;
    plot(tt, result.lambdaPhi, 'LineWidth', lw);
    grid on;
    xlabel('t/s');
    ylabel('lambda_Phi');
    saveFigure(fig, cfg.resultsDir, 'FigCL_history_stack_condition');


    fig = figure('Name', 'FigTable3_ablation_metrics', 'Color', 'w', 'Visible', cfg.figureVisible);
    metricNames = categorical({'RMSE(e_f)', 'Final e_f', 'IAE(e_f)', 'State RMSE'});
    metricNames = reordercats(metricNames, {'RMSE(e_f)', 'Final e_f', 'IAE(e_f)', 'State RMSE'});
    noCL = [metricsTable.RMSE_ef(1), metricsTable.Final_ef(1), ...
        metricsTable.IAE_ef(1), metricsTable.State_RMSE(1)];
    withCL = [metricsTable.RMSE_ef(2), metricsTable.Final_ef(2), ...
        metricsTable.IAE_ef(2), metricsTable.State_RMSE(2)];
    bar(metricNames, [ones(1, 4); withCL ./ noCL]');
    grid on;
    ylim([0, 1.1]);
    ylabel('normalized value');
    legend('Without CL', 'With CL', 'Location', 'southoutside', 'Orientation', 'horizontal');
    saveFigure(fig, cfg.resultsDir, 'FigTable3_ablation_metrics');
end

function [phi, Phi] = makeRegressor(W, B, tf, x, featureLayer)
    [~, A] = predictBP(W, B, tf, x);
    phi = A{featureLayer}(:);
    Phi = kron(eye(5), phi');
end

function stack = initHistoryStack(featureDim, outputDim, historySize)
    stack.featureDim = featureDim;
    stack.outputDim = outputDim;
    stack.historySize = historySize;
    stack.count = 0;
    stack.phi = zeros(featureDim, historySize);
    stack.y = zeros(outputDim, historySize);
    stack.PhiTPhi = zeros(featureDim * outputDim);
    stack.PhiTY = zeros(featureDim * outputDim, 1);
    stack.lambdaMin = 0;
    stack.minSingular = 0;
    stack.nextIndex = 1;
end

function stack = updateHistoryStack(stack, phi, y, sampleIndex, cfg)
    if mod(sampleIndex, cfg.stackUpdateStride) ~= 0
        return;
    end
    if any(~isfinite(phi)) || any(~isfinite(y)) || norm(phi) < eps
        return;
    end

    if strcmpi(cfg.historyMode, 'recent')
        if stack.count < stack.historySize
            stack.count = stack.count + 1;
            insertIndex = stack.count;
        else
            insertIndex = stack.nextIndex;
        end
        stack = setHistoryPoint(stack, insertIndex, phi, y);
        stack.nextIndex = mod(insertIndex, stack.historySize) + 1;
        stack = refreshHistoryMatrices(stack);
        return;
    end

    if stack.count == 0
        stack = setHistoryPoint(stack, 1, phi, y);
        stack.count = 1;
        stack = refreshHistoryMatrices(stack);
        return;
    end

    normalizedDistances = sum((stack.phi(:, 1:stack.count) - phi).^2, 1) / (norm(phi)^2 + eps);
    minDistance = min(normalizedDistances);

    if stack.count < stack.historySize
        if minDistance > cfg.stackSeparation
            stack.count = stack.count + 1;
            stack = setHistoryPoint(stack, stack.count, phi, y);
            stack = refreshHistoryMatrices(stack);
        end
        return;
    end

    if minDistance <= cfg.stackSeparation
        return;
    end

    oldScore = stack.minSingular;
    bestScore = oldScore;
    bestIndex = 0;
    for j = 1:stack.historySize
        trialPhi = stack.phi(:, 1:stack.historySize);
        trialPhi(:, j) = phi;
        trialScore = min(svd(trialPhi'));
        if trialScore > bestScore
            bestScore = trialScore;
            bestIndex = j;
        end
    end

    if bestIndex > 0
        stack = setHistoryPoint(stack, bestIndex, phi, y);
        stack = refreshHistoryMatrices(stack);
    end
end

function stack = setHistoryPoint(stack, index, phi, y)
    stack.phi(:, index) = phi;
    stack.y(:, index) = y;
end

function stack = refreshHistoryMatrices(stack)
    if stack.count == 0
        return;
    end

    phiUsed = stack.phi(:, 1:stack.count);
    yUsed = stack.y(:, 1:stack.count);

    smallGram = phiUsed * phiUsed';
    stack.PhiTPhi = kron(eye(stack.outputDim), smallGram);
    stack.PhiTY = zeros(stack.featureDim * stack.outputDim, 1);
    for j = 1:stack.count
        stack.PhiTY = stack.PhiTY + kron(yUsed(:, j), phiUsed(:, j));
    end

    if stack.count >= stack.featureDim
        symGram = (smallGram + smallGram') / 2;
        eigVals = eig(symGram);
        stack.lambdaMin = max(0, min(eigVals));
        stack.minSingular = min(svd(phiUsed'));
    else
        stack.lambdaMin = 0;
        stack.minSingular = 0;
    end
end

function u = excitationInput(k)
    u = [0.5 * 0.698132 * sin(k / 300); ...
        25 * (cos(k / 300) + 1)];
end

function scale = clActivationScale(t, cfg)
    if t <= cfg.clStartTime
        scale = 0;
        return;
    end
    if cfg.clRampTime <= 0
        scale = 1;
        return;
    end

    tau = min(max((t - cfg.clStartTime) / cfg.clRampTime, 0), 1);
    scale = tau * tau * (3 - 2 * tau);
end

function saveFigure(fig, outDir, baseName)
    exportgraphics(fig, fullfile(outDir, [baseName, '.png']), 'Resolution', 300);
    savefig(fig, fullfile(outDir, [baseName, '.fig']));
end

