%% main_3d_dashboard.m
%  UAV Secure Communication — 3D Ground Control Station (GCS)
%  ──────────────────────────────────────────────────────────────────────
%  A fully programmatic MATLAB uifigure app that acts as a real-time
%  Ground Control Station for the UAV Secure Communication AI system.
%
%  The GUI calls the Python headless backend (demo_headless.py) via
%  MATLAB's pyenv bridge to animate the drone and update all metrics.
%
%  Requirements:
%    - MATLAB R2025a (or later) with UAV Toolbox
%    - Python 3.13 with NumPy, scikit-learn
%    - demo_headless.py and all project modules in the same folder
%
%  Usage:
%    >> main_3d_dashboard
%
%  ──────────────────────────────────────────────────────────────────────

%% ══════════════════════════════════════════════════════════════════════
%  1. PYTHON BRIDGE INITIALIZATION
%  ══════════════════════════════════════════════════════════════════════

% --- Ensure Python is available and configured ---
pe = pyenv;
if pe.Status == "NotLoaded"
    fprintf('[GCS] Python environment: %s\n', pe.Version);
end

% --- Add the project directory to Python's sys.path ---
projDir = fileparts(mfilename('fullpath'));
if isempty(projDir)
    projDir = pwd;
end
pyPathList = cell(py.sys.path);
if ~any(strcmp(pyPathList, projDir))
    py.sys.path().insert(int32(0), projDir);
    fprintf('[GCS] Added to Python path: %s\n', projDir);
end

% --- Import the headless backend module ---
fprintf('[GCS] Importing demo_headless ...\n');
backend = py.importlib.import_module('demo_headless');
fprintf('[GCS] Backend loaded successfully.\n');

% --- Read initial state and environment bounds ---
initState = py.demo_headless.get_state();
bounds    = py.demo_headless.get_env_bounds();
maxSteps  = double(py.demo_headless.get_max_steps());

X_MIN = double(bounds{'x_min'});  X_MAX = double(bounds{'x_max'});
Y_MIN = double(bounds{'y_min'});  Y_MAX = double(bounds{'y_max'});
Z_MIN = double(bounds{'z_min'});  Z_MAX = double(bounds{'z_max'});

% --- Read available policy names ---
pyPolicyList = py.demo_headless.get_policy_names();
policyNames  = string(cell(pyPolicyList));

fprintf('[GCS] Environment: X[%.0f–%.0f] Y[%.0f–%.0f] Z[%.0f–%.0f]\n', ...
    X_MIN,X_MAX, Y_MIN,Y_MAX, Z_MIN,Z_MAX);
fprintf('[GCS] Policies: %s\n', strjoin(policyNames, ', '));

%% ══════════════════════════════════════════════════════════════════════
%  2. COLOUR PALETTE (matches Python demo dark theme)
%  ══════════════════════════════════════════════════════════════════════

COL.bg_dark   = [0.051 0.067 0.090];   % #0d1117
COL.bg_panel  = [0.086 0.106 0.133];   % #161b22
COL.bg_widget = [0.129 0.149 0.176];   % #21262d
COL.border    = [0.188 0.212 0.239];   % #30363d
COL.uav       = [0.345 0.651 1.000];   % #58a6ff  (cyan-blue)
COL.trail     = [0.220 0.545 0.992];   % #388bfd
COL.user      = [0.337 0.827 0.392];   % #56d364  (green)
COL.eve       = [0.973 0.318 0.286];   % #f85149  (red)
COL.sec       = [0.890 0.702 0.255];   % #e3b341  (gold)
COL.text      = [0.788 0.820 0.851];   % #c9d1d9
COL.muted     = [0.545 0.580 0.620];   % #8b949e
COL.accent    = [0.702 0.573 0.941];   % #b392f0  (purple)

%% ══════════════════════════════════════════════════════════════════════
%  3. CREATE MAIN UI FIGURE
%  ══════════════════════════════════════════════════════════════════════

fig = uifigure('Name', 'UAV Secure Communication — 3D Ground Control Station', ...
    'Position', [60, 60, 1520, 900], ...
    'Color', COL.bg_dark, ...
    'Resize', 'on');

% Store application state in the figure's UserData
app.paused   = true;
app.maxSteps = maxSteps;
app.COL      = COL;

%% ══════════════════════════════════════════════════════════════════════
%  4. LEFT PANEL — Controls, Metrics, Position Inputs
%  ══════════════════════════════════════════════════════════════════════

leftPanel = uipanel(fig, ...
    'Position', [0, 0, 340, 900], ...
    'BackgroundColor', COL.bg_panel, ...
    'BorderType', 'none');

% ── Title ─────────────────────────────────────────────────────────────
uilabel(leftPanel, 'Position', [10, 855, 320, 35], ...
    'Text', '  Ground Control Station', ...
    'FontSize', 16, 'FontWeight', 'bold', ...
    'FontColor', COL.uav, ...
    'BackgroundColor', COL.bg_panel);

% ── Section: PLAYBACK ─────────────────────────────────────────────────
uilabel(leftPanel, 'Position', [15, 825, 310, 18], ...
    'Text', 'PLAYBACK', 'FontSize', 9, 'FontWeight', 'bold', ...
    'FontColor', COL.muted, 'BackgroundColor', COL.bg_panel);

app.btnPlay = uibutton(leftPanel, 'push', ...
    'Position', [15, 778, 150, 40], ...
    'Text', '▶  Play', ...
    'FontSize', 13, 'FontWeight', 'bold', ...
    'FontColor', COL.user, ...
    'BackgroundColor', COL.bg_widget);

app.btnPause = uibutton(leftPanel, 'push', ...
    'Position', [175, 778, 150, 40], ...
    'Text', '⏸  Pause', ...
    'FontSize', 13, 'FontWeight', 'bold', ...
    'FontColor', COL.sec, ...
    'BackgroundColor', COL.bg_widget);

app.btnStep = uibutton(leftPanel, 'push', ...
    'Position', [15, 730, 150, 40], ...
    'Text', '⏭  Step', ...
    'FontSize', 12, ...
    'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

app.btnReset = uibutton(leftPanel, 'push', ...
    'Position', [175, 730, 150, 40], ...
    'Text', '↺  Reset', ...
    'FontSize', 12, ...
    'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% ── Section: POLICY ───────────────────────────────────────────────────
uilabel(leftPanel, 'Position', [15, 695, 310, 18], ...
    'Text', 'POLICY', 'FontSize', 9, 'FontWeight', 'bold', ...
    'FontColor', COL.muted, 'BackgroundColor', COL.bg_panel);

app.ddPolicy = uidropdown(leftPanel, ...
    'Position', [15, 660, 310, 30], ...
    'Items', policyNames, ...
    'Value', policyNames(1), ...
    'FontSize', 12, ...
    'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% ── Section: METRICS ──────────────────────────────────────────────────
uilabel(leftPanel, 'Position', [15, 625, 310, 18], ...
    'Text', 'METRICS', 'FontSize', 9, 'FontWeight', 'bold', ...
    'FontColor', COL.muted, 'BackgroundColor', COL.bg_panel);

% Secrecy Rate (large display)
uilabel(leftPanel, 'Position', [15, 597, 310, 18], ...
    'Text', 'Secrecy Rate (bits/s/Hz)', ...
    'FontSize', 9, 'FontColor', COL.muted, ...
    'BackgroundColor', COL.bg_panel);

app.lblSecrecy = uilabel(leftPanel, 'Position', [15, 555, 310, 42], ...
    'Text', '0.000', ...
    'FontSize', 32, 'FontWeight', 'bold', ...
    'FontColor', COL.sec, ...
    'HorizontalAlignment', 'center', ...
    'BackgroundColor', COL.bg_dark);

% Bob SNR
app.lblBobSNR = uilabel(leftPanel, 'Position', [15, 525, 310, 24], ...
    'Text', '  Bob SNR:   —  dB', ...
    'FontSize', 12, 'FontWeight', 'bold', ...
    'FontColor', COL.user, ...
    'BackgroundColor', COL.bg_panel);

% Eve SNR
app.lblEveSNR = uilabel(leftPanel, 'Position', [15, 497, 310, 24], ...
    'Text', '  Eve SNR:   —  dB', ...
    'FontSize', 12, 'FontWeight', 'bold', ...
    'FontColor', COL.eve, ...
    'BackgroundColor', COL.bg_panel);

% Advantage
app.lblAdv = uilabel(leftPanel, 'Position', [15, 469, 310, 24], ...
    'Text', '  Advantage: —  dB', ...
    'FontSize', 11, 'FontWeight', 'bold', ...
    'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_panel);

% Distance to Bob / Eve
app.lblDistBob = uilabel(leftPanel, 'Position', [15, 462, 155, 22], ...
    'Text', '  Dist Bob: — m', ...
    'FontSize', 10, 'FontColor', COL.user, ...
    'BackgroundColor', COL.bg_panel);

app.lblDistEve = uilabel(leftPanel, 'Position', [175, 462, 150, 22], ...
    'Text', '  Dist Eve: — m', ...
    'FontSize', 10, 'FontColor', COL.eve, ...
    'BackgroundColor', COL.bg_panel);

% Step / Episode
app.lblStep = uilabel(leftPanel, 'Position', [15, 438, 155, 22], ...
    'Text', 'Step: 0 / 100', ...
    'FontSize', 11, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_panel);

app.lblEpisode = uilabel(leftPanel, 'Position', [175, 438, 150, 22], ...
    'Text', 'Episode: 1', ...
    'FontSize', 11, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_panel);

% ── Section: STATUS LED ───────────────────────────────────────────────
uilabel(leftPanel, 'Position', [15, 405, 310, 18], ...
    'Text', 'STATUS', 'FontSize', 9, 'FontWeight', 'bold', ...
    'FontColor', COL.muted, 'BackgroundColor', COL.bg_panel);

app.lamp = uilamp(leftPanel, ...
    'Position', [15, 378, 22, 22], ...
    'Color', [0.9 0.85 0.2]);

app.lblStatus = uilabel(leftPanel, 'Position', [45, 375, 270, 24], ...
    'Text', 'PAUSED — Awaiting Command', ...
    'FontSize', 11, 'FontWeight', 'bold', ...
    'FontColor', COL.sec, ...
    'BackgroundColor', COL.bg_panel);

% ── Section: POSITIONS ────────────────────────────────────────────────
uilabel(leftPanel, 'Position', [15, 345, 310, 18], ...
    'Text', 'POSITION CONTROLS', 'FontSize', 9, 'FontWeight', 'bold', ...
    'FontColor', COL.muted, 'BackgroundColor', COL.bg_panel);

% Bob X
uilabel(leftPanel, 'Position', [15, 315, 60, 20], ...
    'Text', 'Bob X:', 'FontSize', 10, ...
    'FontColor', COL.user, 'BackgroundColor', COL.bg_panel);
app.spnBobX = uispinner(leftPanel, ...
    'Position', [75, 315, 80, 22], ...
    'Value', double(initState{'user_x'}), ...
    'Limits', [X_MIN+5, X_MAX-5], 'Step', 10, ...
    'FontSize', 10, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% Bob Y
uilabel(leftPanel, 'Position', [170, 315, 60, 20], ...
    'Text', 'Bob Y:', 'FontSize', 10, ...
    'FontColor', COL.user, 'BackgroundColor', COL.bg_panel);
app.spnBobY = uispinner(leftPanel, ...
    'Position', [230, 315, 80, 22], ...
    'Value', double(initState{'user_y'}), ...
    'Limits', [Y_MIN+5, Y_MAX-5], 'Step', 10, ...
    'FontSize', 10, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% Eve X
uilabel(leftPanel, 'Position', [15, 282, 60, 20], ...
    'Text', 'Eve X:', 'FontSize', 10, ...
    'FontColor', COL.eve, 'BackgroundColor', COL.bg_panel);
app.spnEveX = uispinner(leftPanel, ...
    'Position', [75, 282, 80, 22], ...
    'Value', double(initState{'eve_x'}), ...
    'Limits', [X_MIN+5, X_MAX-5], 'Step', 10, ...
    'FontSize', 10, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% Eve Y
uilabel(leftPanel, 'Position', [170, 282, 60, 20], ...
    'Text', 'Eve Y:', 'FontSize', 10, ...
    'FontColor', COL.eve, 'BackgroundColor', COL.bg_panel);
app.spnEveY = uispinner(leftPanel, ...
    'Position', [230, 282, 80, 22], ...
    'Value', double(initState{'eve_y'}), ...
    'Limits', [Y_MIN+5, Y_MAX-5], 'Step', 10, ...
    'FontSize', 10, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% Eve Z (Altitude)
uilabel(leftPanel, 'Position', [15, 252, 60, 20], ...
    'Text', 'Eve Z:', 'FontSize', 10, ...
    'FontColor', COL.eve, 'BackgroundColor', COL.bg_panel);
app.spnEveZ = uispinner(leftPanel, ...
    'Position', [75, 252, 80, 22], ...
    'Value', double(initState{'eve_z'}), ...
    'Limits', [0, Z_MAX], 'Step', 5, ...
    'FontSize', 10, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% Drone Start X
uilabel(leftPanel, 'Position', [15, 218, 65, 20], ...
    'Text', 'UAV X:', 'FontSize', 10, ...
    'FontColor', COL.uav, 'BackgroundColor', COL.bg_panel);
app.spnDroneX = uispinner(leftPanel, ...
    'Position', [75, 218, 80, 22], ...
    'Value', double(initState{'start_x'}), ...
    'Limits', [X_MIN+5, X_MAX-5], 'Step', 10, ...
    'FontSize', 10, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% Drone Start Y
uilabel(leftPanel, 'Position', [170, 218, 65, 20], ...
    'Text', 'UAV Y:', 'FontSize', 10, ...
    'FontColor', COL.uav, 'BackgroundColor', COL.bg_panel);
app.spnDroneY = uispinner(leftPanel, ...
    'Position', [230, 218, 80, 22], ...
    'Value', double(initState{'start_y'}), ...
    'Limits', [Y_MIN+5, Y_MAX-5], 'Step', 10, ...
    'FontSize', 10, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% Drone Start Z (Altitude)
uilabel(leftPanel, 'Position', [15, 188, 65, 20], ...
    'Text', 'UAV Z:', 'FontSize', 10, ...
    'FontColor', COL.accent, 'BackgroundColor', COL.bg_panel);
app.spnDroneZ = uispinner(leftPanel, ...
    'Position', [75, 188, 80, 22], ...
    'Value', double(initState{'start_z'}), ...
    'Limits', [Z_MIN, Z_MAX], 'Step', 5, ...
    'FontSize', 10, 'FontColor', COL.text, ...
    'BackgroundColor', COL.bg_widget);

% Apply Positions button
app.btnApply = uibutton(leftPanel, 'push', ...
    'Position', [15, 150, 310, 34], ...
    'Text', '📍  Apply Positions & Reset', ...
    'FontSize', 11, 'FontWeight', 'bold', ...
    'FontColor', COL.accent, ...
    'BackgroundColor', COL.bg_widget);

% ── Section: Secrecy Rate Timeline (small chart) ─────────────────────
uilabel(leftPanel, 'Position', [15, 145, 310, 18], ...
    'Text', 'SECRECY RATE TIMELINE', 'FontSize', 9, 'FontWeight', 'bold', ...
    'FontColor', COL.muted, 'BackgroundColor', COL.bg_panel);

app.axTimeline = uiaxes(leftPanel, ...
    'Position', [10, 10, 320, 135]);
app.axTimeline.Color = COL.bg_dark;
app.axTimeline.XColor = COL.muted;
app.axTimeline.YColor = COL.muted;
app.axTimeline.XLabel.String = 'Step';
app.axTimeline.YLabel.String = 'bits/s/Hz';
app.axTimeline.XLabel.FontSize = 8;
app.axTimeline.YLabel.FontSize = 8;
app.axTimeline.FontSize = 8;
app.axTimeline.XLim = [0, maxSteps];
app.axTimeline.YLim = [0, 5];
app.axTimeline.Box = 'on';
grid(app.axTimeline, 'on');
app.axTimeline.GridColor = COL.border;
app.axTimeline.GridAlpha = 0.5;
hold(app.axTimeline, 'on');
app.hSecLine = plot(app.axTimeline, NaN, NaN, ...
    'Color', COL.sec, 'LineWidth', 2);

%% ══════════════════════════════════════════════════════════════════════
%  5. RIGHT PANEL — 3D VISUALIZATION
%  ══════════════════════════════════════════════════════════════════════

% ── Create 3D axes in the right portion of the figure ─────────────────
app.ax3d = uiaxes(fig, 'Position', [350, 10, 1155, 880]);
app.ax3d.Color = [0.04 0.05 0.07];
app.ax3d.XColor = COL.muted;
app.ax3d.YColor = COL.muted;
app.ax3d.ZColor = COL.muted;
app.ax3d.XLabel.String = 'X (m)';
app.ax3d.YLabel.String = 'Y (m)';
app.ax3d.ZLabel.String = 'Altitude Z (m)';
app.ax3d.XLabel.FontSize = 10;
app.ax3d.YLabel.FontSize = 10;
app.ax3d.ZLabel.FontSize = 10;
app.ax3d.FontSize = 9;
title(app.ax3d, 'UAV Secure Communication — 3D Scene', ...
    'Color', COL.text, 'FontSize', 13, 'FontWeight', 'bold');
app.ax3d.XLim = [X_MIN, X_MAX];
app.ax3d.YLim = [Y_MIN, Y_MAX];
app.ax3d.ZLim = [0, Z_MAX + 10];
grid(app.ax3d, 'on');
app.ax3d.GridColor = COL.border;
app.ax3d.GridAlpha = 0.3;
view(app.ax3d, -35, 25);
hold(app.ax3d, 'on');

% ── Draw ground plane ─────────────────────────────────────────────────
[gx, gy] = meshgrid(linspace(X_MIN, X_MAX, 5), linspace(Y_MIN, Y_MAX, 5));
gz = zeros(size(gx));
surface(app.ax3d, gx, gy, gz, ...
    'FaceColor', [0.08 0.10 0.13], ...
    'FaceAlpha', 0.6, ...
    'EdgeColor', COL.border, ...
    'EdgeAlpha', 0.25, ...
    'LineWidth', 0.5);

% ── Draw street outlines on floor ─────────────────────────────────────
% Horizontal street (Y = 200–240)
plot3(app.ax3d, [0 600 600 0 0], [200 200 240 240 200], [0.1 0.1 0.1 0.1 0.1], ...
    '--', 'Color', [COL.border, 0.6], 'LineWidth', 0.8);
% Vertical street (X = 280–320)
plot3(app.ax3d, [280 320 320 280 280], [0 0 440 440 0], [0.1 0.1 0.1 0.1 0.1], ...
    '--', 'Color', [COL.border, 0.6], 'LineWidth', 0.8);

% ── Read initial positions ────────────────────────────────────────────
dronePos = [double(initState{'pos_x'}), double(initState{'pos_y'}), ...
            double(initState{'pos_z'})];
bobPos   = [double(initState{'user_x'}), double(initState{'user_y'}), ...
            double(initState{'user_z'})];
evePos   = [double(initState{'eve_x'}), double(initState{'eve_y'}), ...
            double(initState{'eve_z'})];

% ── Safety Volumes: translucent spheres ───────────────────────────────
[sx, sy, sz] = sphere(24);
SAFE_RADIUS = 40;

% Bob Safe-Zone (green sphere)
app.hBobSphere = surf(app.ax3d, ...
    bobPos(1) + SAFE_RADIUS*sx, ...
    bobPos(2) + SAFE_RADIUS*sy, ...
    max(bobPos(3) + SAFE_RADIUS*sz, 0), ...
    'FaceColor', COL.user, 'FaceAlpha', 0.08, ...
    'EdgeColor', COL.user, 'EdgeAlpha', 0.06);

% Eve Danger-Zone (red sphere)
EVE_RADIUS = 50;
app.hEveSphere = surf(app.ax3d, ...
    evePos(1) + EVE_RADIUS*sx, ...
    evePos(2) + EVE_RADIUS*sy, ...
    max(evePos(3) + EVE_RADIUS*sz, 0), ...
    'FaceColor', COL.eve, 'FaceAlpha', 0.08, ...
    'EdgeColor', COL.eve, 'EdgeAlpha', 0.06);

% ── Actors: Bob (User) — green triangle ───────────────────────────────
app.hBob = scatter3(app.ax3d, bobPos(1), bobPos(2), bobPos(3), ...
    220, COL.user, '^', 'filled', ...
    'MarkerEdgeColor', 'w', 'LineWidth', 1.2);

% Bob label
app.hBobLabel = text(app.ax3d, bobPos(1), bobPos(2), bobPos(3)+8, ...
    'Bob', 'Color', COL.user, 'FontSize', 10, 'FontWeight', 'bold', ...
    'HorizontalAlignment', 'center');

% ── Actors: Eve (Eavesdropper) — red cross ────────────────────────────
app.hEve = scatter3(app.ax3d, evePos(1), evePos(2), evePos(3), ...
    220, COL.eve, 'x', 'LineWidth', 3);

app.hEveLabel = text(app.ax3d, evePos(1), evePos(2), evePos(3)+8, ...
    'Eve', 'Color', COL.eve, 'FontSize', 10, 'FontWeight', 'bold', ...
    'HorizontalAlignment', 'center');

% ── Actors: Drone (UAV) — blue diamond ────────────────────────────────
app.hDrone = scatter3(app.ax3d, dronePos(1), dronePos(2), dronePos(3), ...
    350, COL.uav, 'd', 'filled', ...
    'MarkerEdgeColor', 'w', 'LineWidth', 1.5);

app.hDroneLabel = text(app.ax3d, dronePos(1), dronePos(2), dronePos(3)+6, ...
    sprintf('UAV  Z=%.0fm', dronePos(3)), ...
    'Color', COL.uav, 'FontSize', 9, 'FontWeight', 'bold', ...
    'HorizontalAlignment', 'center');

% ── Drop-line (drone to ground) ───────────────────────────────────────
app.hDropLine = plot3(app.ax3d, ...
    [dronePos(1), dronePos(1)], ...
    [dronePos(2), dronePos(2)], ...
    [0, dronePos(3)], ...
    '--', 'Color', [COL.uav, 0.5], 'LineWidth', 1.5);

% ── Ground shadow dot ─────────────────────────────────────────────────
app.hShadow = scatter3(app.ax3d, dronePos(1), dronePos(2), 0.2, ...
    120, COL.uav, 'o', 'filled', ...
    'MarkerFaceAlpha', 0.25, 'MarkerEdgeColor', 'none');

% ── Flight trail ──────────────────────────────────────────────────────
app.hTrail = plot3(app.ax3d, NaN, NaN, NaN, ...
    '-', 'Color', [COL.trail, 0.7], 'LineWidth', 2);

% ── Connection line: Drone → Bob (green dashed) ──────────────────────
app.hLineBob = plot3(app.ax3d, ...
    [dronePos(1), bobPos(1)], ...
    [dronePos(2), bobPos(2)], ...
    [dronePos(3), bobPos(3)], ...
    ':', 'Color', [COL.user, 0.3], 'LineWidth', 1);

% ── Connection line: Drone → Eve (red dashed) ────────────────────────
app.hLineEve = plot3(app.ax3d, ...
    [dronePos(1), evePos(1)], ...
    [dronePos(2), evePos(2)], ...
    [dronePos(3), evePos(3)], ...
    ':', 'Color', [COL.eve, 0.3], 'LineWidth', 1);

% ── Start position marker (purple star) ──────────────────────────────
app.hStart = scatter3(app.ax3d, dronePos(1), dronePos(2), dronePos(3), ...
    180, COL.accent, 'p', 'filled', ...
    'MarkerEdgeColor', 'w', 'LineWidth', 0.6, ...
    'MarkerFaceAlpha', 0.5);

% ── Legend ────────────────────────────────────────────────────────────
legend(app.ax3d, ...
    [app.hDrone, app.hBob, app.hEve, app.hTrail, app.hStart], ...
    {'UAV (Drone)', 'Bob (User)', 'Eve (Eaves.)', 'Flight Path', 'Start Pos'}, ...
    'TextColor', COL.text, 'Color', COL.bg_panel, ...
    'EdgeColor', COL.border, 'FontSize', 9, ...
    'Location', 'northeast');

% ── Sphere data for position updates (cached) ────────────────────────
app.sphereX = sx;
app.sphereY = sy;
app.sphereZ = sz;
app.SAFE_RADIUS = SAFE_RADIUS;
app.EVE_RADIUS  = EVE_RADIUS;
app.maxSteps    = maxSteps;

%% ══════════════════════════════════════════════════════════════════════
%  6. WIRE UP CALLBACKS
%  ══════════════════════════════════════════════════════════════════════

% Store app state in figure
fig.UserData = app;

% --- Playback callbacks ---
app.btnPlay.ButtonPushedFcn   = @(~,~) onPlay(fig);
app.btnPause.ButtonPushedFcn  = @(~,~) onPause(fig);
app.btnStep.ButtonPushedFcn   = @(~,~) onStep(fig);
app.btnReset.ButtonPushedFcn  = @(~,~) onReset(fig);

% --- Policy dropdown callback ---
app.ddPolicy.ValueChangedFcn  = @(~,~) onPolicyChange(fig);

% --- Apply positions button ---
app.btnApply.ButtonPushedFcn  = @(~,~) onApplyPositions(fig);

% Update stored state
fig.UserData = app;

%% ══════════════════════════════════════════════════════════════════════
%  7. CREATE TIMER FOR ANIMATION LOOP
%  ══════════════════════════════════════════════════════════════════════

simTimer = timer( ...
    'Name',            'GCS_SimTimer', ...
    'ExecutionMode',   'fixedRate', ...
    'Period',          0.6, ...
    'TimerFcn',        @(~,~) onTimerTick(fig), ...
    'ErrorFcn',        @(~,e) fprintf('[Timer Error] %s\n', e.Data.message));

% Store timer handle and set up cleanup on figure close
setappdata(fig, 'SimTimer', simTimer);
fig.CloseRequestFcn = @(~,~) cleanupAndClose(fig);

fprintf('[GCS] Dashboard ready. Press Play to begin simulation.\n');

%% ══════════════════════════════════════════════════════════════════════
%  LOCAL FUNCTIONS — Callbacks and Helpers
%  ══════════════════════════════════════════════════════════════════════

% ── PLAY ──────────────────────────────────────────────────────────────
function onPlay(fig)
    if ~isvalid(fig); return; end
    app = fig.UserData;

    % If episode is done, reset before resuming
    state = py.demo_headless.get_state();
    if double(state{'done'}) == 1
        py.demo_headless.reset_episode();
        set(app.hTrail, 'XData', NaN, 'YData', NaN, 'ZData', NaN);
        set(app.hSecLine, 'XData', NaN, 'YData', NaN);
    end

    app.paused = false;
    fig.UserData = app;

    % Update status indicator
    app.lamp.Color = [0.2, 0.9, 0.3];
    app.lblStatus.Text = 'RUNNING — Simulation Active';
    app.lblStatus.FontColor = app.COL.user;

    % Start the timer if not already running
    t = getappdata(fig, 'SimTimer');
    if ~isempty(t) && isvalid(t) && strcmp(t.Running, 'off')
        start(t);
    end
end

% ── PAUSE ─────────────────────────────────────────────────────────────
function onPause(fig)
    if ~isvalid(fig); return; end
    app = fig.UserData;
    app.paused = true;
    fig.UserData = app;

    app.lamp.Color = [0.9, 0.85, 0.2];
    app.lblStatus.Text = 'PAUSED — Awaiting Command';
    app.lblStatus.FontColor = app.COL.sec;

    t = getappdata(fig, 'SimTimer');
    if ~isempty(t) && isvalid(t) && strcmp(t.Running, 'on')
        stop(t);
    end
end

% ── STEP (single) ────────────────────────────────────────────────────
function onStep(fig)
    if ~isvalid(fig); return; end
    app = fig.UserData;

    % If episode is done, reset first
    state = py.demo_headless.get_state();
    if double(state{'done'}) == 1
        py.demo_headless.reset_episode();
    end

    result = py.demo_headless.do_step();
    updateDashboard(fig, result);
end

% ── RESET ─────────────────────────────────────────────────────────────
function onReset(fig)
    if ~isvalid(fig); return; end

    % Pause if running
    onPause(fig);

    py.demo_headless.reset_episode();
    result = py.demo_headless.get_state();
    updateDashboard(fig, result);

    % Clear the flight trail
    app = fig.UserData;
    set(app.hTrail, 'XData', NaN, 'YData', NaN, 'ZData', NaN);
    set(app.hSecLine, 'XData', NaN, 'YData', NaN);
    fig.UserData = app;
end

% ── POLICY CHANGE ─────────────────────────────────────────────────────
function onPolicyChange(fig)
    if ~isvalid(fig); return; end
    app = fig.UserData;
    newPolicy = char(app.ddPolicy.Value);
    py.demo_headless.set_policy(newPolicy);
    py.demo_headless.reset_episode();
    result = py.demo_headless.get_state();
    updateDashboard(fig, result);

    % Clear trail
    set(app.hTrail, 'XData', NaN, 'YData', NaN, 'ZData', NaN);
    set(app.hSecLine, 'XData', NaN, 'YData', NaN);
end

% ── APPLY POSITIONS ───────────────────────────────────────────────────
function onApplyPositions(fig)
    if ~isvalid(fig); return; end
    app = fig.UserData;

    % Read spinner values
    bx = app.spnBobX.Value;   by = app.spnBobY.Value;
    ex = app.spnEveX.Value;   ey = app.spnEveY.Value;
    ez = app.spnEveZ.Value;
    dx = app.spnDroneX.Value; dy = app.spnDroneY.Value;
    dz = app.spnDroneZ.Value;

    % Push new positions to Python backend
    py.demo_headless.set_user_pos(bx, by);
    py.demo_headless.set_eve_pos(ex, ey, ez);
    py.demo_headless.set_drone_start(dx, dy, dz);

    % Read updated state
    result = py.demo_headless.get_state();

    % Update Bob sphere and marker
    R = app.SAFE_RADIUS;
    set(app.hBobSphere, ...
        'XData', bx + R*app.sphereX, ...
        'YData', by + R*app.sphereY, ...
        'ZData', max(1.5 + R*app.sphereZ, 0));
    set(app.hBob, 'XData', bx, 'YData', by, 'ZData', 1.5);
    set(app.hBobLabel, 'Position', [bx, by, 10]);

    % Update Eve sphere and marker
    RE = app.EVE_RADIUS;
    set(app.hEveSphere, ...
        'XData', ex + RE*app.sphereX, ...
        'YData', ey + RE*app.sphereY, ...
        'ZData', max(ez + RE*app.sphereZ, 0));
    set(app.hEve, 'XData', ex, 'YData', ey, 'ZData', ez);
    set(app.hEveLabel, 'Position', [ex, ey, ez + 10]);

    % Update start marker
    set(app.hStart, 'XData', dx, 'YData', dy, 'ZData', dz);

    % Clear trail and update dashboard
    set(app.hTrail, 'XData', NaN, 'YData', NaN, 'ZData', NaN);
    set(app.hSecLine, 'XData', NaN, 'YData', NaN);

    updateDashboard(fig, result);
end

% ── TIMER TICK (called each period while playing) ────────────────────
function onTimerTick(fig)
    if ~isvalid(fig); return; end
    app = fig.UserData;
    if app.paused; return; end

    try
        % Check if episode is done
        state = py.demo_headless.get_state();
        if double(state{'done'}) == 1
            % Episode finished — pause and wait for user
            app.paused = true;
            fig.UserData = app;
            app.lamp.Color = [0.9, 0.85, 0.2];
            app.lblStatus.Text = 'Episode Finished — Press Play or Reset';
            app.lblStatus.FontColor = app.COL.sec;
            t = getappdata(fig, 'SimTimer');
            if ~isempty(t) && isvalid(t) && strcmp(t.Running, 'on')
                stop(t);
            end
            return;
        end

        % Execute one simulation step
        result = py.demo_headless.do_step();
        updateDashboard(fig, result);

    catch ME
        fprintf('[GCS] Timer error: %s\n', ME.message);
    end
end

% ── UPDATE DASHBOARD (master refresh function) ───────────────────────
function updateDashboard(fig, state)
    if ~isvalid(fig); return; end
    app = fig.UserData;

    % --- Extract metrics from Python dict ---
    px   = double(state{'pos_x'});
    py_  = double(state{'pos_y'});     % py is reserved keyword
    pz   = double(state{'pos_z'});
    sec  = double(state{'secrecy_rate'});
    snrU = double(state{'snr_user_db'});
    snrE = double(state{'snr_eve_db'});
    dBob = double(state{'dist_bob'});
    dEve = double(state{'dist_eve'});
    goalReached = double(state{'goal_reached'});
    step = double(state{'step_num'});
    ep   = double(state{'episode'});
    done = double(state{'done'});
    ms   = app.maxSteps;

    % --- Update metric labels ---
    app.lblSecrecy.Text = sprintf('%.3f', sec);
    if sec >= 2.0
        app.lblSecrecy.FontColor = app.COL.user;
    elseif sec >= 0.5
        app.lblSecrecy.FontColor = app.COL.sec;
    else
        app.lblSecrecy.FontColor = app.COL.eve;
    end

    app.lblBobSNR.Text  = sprintf('  Bob SNR:  %+.1f dB', snrU);
    app.lblEveSNR.Text  = sprintf('  Eve SNR:  %+.1f dB', snrE);
    adv = snrU - snrE;
    app.lblAdv.Text     = sprintf('  Advantage: %+.1f dB', adv);
    if adv > 0
        app.lblAdv.FontColor = app.COL.user;
    else
        app.lblAdv.FontColor = app.COL.eve;
    end

    % --- Distance labels ---
    app.lblDistBob.Text = sprintf('  Dist Bob: %.0f m', dBob);
    app.lblDistEve.Text = sprintf('  Dist Eve: %.0f m', dEve);
    if dEve < 50
        app.lblDistEve.FontColor = [1 0.2 0.2];  % bright red warning
    else
        app.lblDistEve.FontColor = app.COL.eve;
    end

    app.lblStep.Text    = sprintf('Step: %d / %d', step, ms);
    app.lblEpisode.Text = sprintf('Episode: %d', ep);

    % --- Update Status LED ---
    if goalReached == 1
        app.lamp.Color = [0.1, 1.0, 0.4];         % bright green
        app.lblStatus.Text = '★ GOAL REACHED — Bob Secured!';
        app.lblStatus.FontColor = app.COL.user;
    elseif sec > 0.5 && snrU > snrE
        app.lamp.Color = [0.2, 0.95, 0.35];        % green
    elseif sec > 0
        app.lamp.Color = [0.9, 0.85, 0.2];         % yellow
    else
        app.lamp.Color = [0.97, 0.3, 0.28];        % red
    end

    if done == 1 && ~app.paused && goalReached == 0
        app.lblStatus.Text = 'Episode Complete — Auto-Resetting...';
        app.lblStatus.FontColor = app.COL.accent;
    end

    % --- Update 3D drone position ---
    set(app.hDrone, 'XData', px, 'YData', py_, 'ZData', pz);
    set(app.hDroneLabel, 'Position', [px, py_, pz + 6], ...
        'String', sprintf('UAV  Z=%.0fm', pz));

    % --- Update drop-line ---
    set(app.hDropLine, 'XData', [px, px], 'YData', [py_, py_], ...
        'ZData', [0, pz]);

    % --- Update ground shadow ---
    set(app.hShadow, 'XData', px, 'YData', py_, 'ZData', 0.2);

    % --- Update connection lines ---
    bobX = double(state{'user_x'});  bobY = double(state{'user_y'});
    bobZ = double(state{'user_z'});
    eveX = double(state{'eve_x'});   eveY = double(state{'eve_y'});
    eveZ = double(state{'eve_z'});
    set(app.hLineBob, 'XData', [px, bobX], 'YData', [py_, bobY], ...
        'ZData', [pz, bobZ]);
    set(app.hLineEve, 'XData', [px, eveX], 'YData', [py_, eveY], ...
        'ZData', [pz, eveZ]);

    % --- Update flight trail ---
    traj = py.demo_headless.get_trajectory();
    tx = cell(traj{'x'});  ty = cell(traj{'y'});  tz = cell(traj{'z'});
    if ~isempty(tx)
        txArr = cellfun(@double, tx);
        tyArr = cellfun(@double, ty);
        tzArr = cellfun(@double, tz);
        set(app.hTrail, 'XData', txArr, 'YData', tyArr, 'ZData', tzArr);
    end

    % --- Update secrecy timeline ---
    hist = py.demo_headless.get_history();
    secHist = cell(hist{'secrecy'});
    if ~isempty(secHist)
        secArr = cellfun(@double, secHist);
        steps  = 1:length(secArr);
        set(app.hSecLine, 'XData', steps, 'YData', secArr);
        app.axTimeline.YLim = [0, max(max(secArr)*1.25, 1.5)];
    end

    fig.UserData = app;
    drawnow limitrate;
end

% ── CLEANUP on figure close ──────────────────────────────────────────
function cleanupAndClose(fig)
    t = getappdata(fig, 'SimTimer');
    if ~isempty(t) && isvalid(t)
        if strcmp(t.Running, 'on')
            stop(t);
        end
        delete(t);
    end
    fprintf('[GCS] Dashboard closed. Timer cleaned up.\n');
    delete(fig);
end
