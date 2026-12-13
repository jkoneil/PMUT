function quick_3D_visualization_V6(mergedFile, opts)
% This script is used to visualize the 3D data collected by hexagon
% transducer array
% V6: confirmed that the MIP images does not need flipping, but the YDir
% needs to be corrected.
% Y. Tang
%
% Called from pmut_gui:  quick_3D_visualization_V6(mergedFile, opts)
%   mergedFile : <name>_PMUT_61_channels_64.mat   (the dataset picked in the GUI)
%   opts.zero       : MATLAB row of time zero     (the GUI's time zero + 1; was 605)
%   opts.coordsFile : element coordinates .mat   (chosen in the GUI; was hex61_1mm.mat)
% Only those lines are changed (marked "% GUI:"); everything else is the original.

interp_flag = 0;

% load the array information
load(mergedFile) % PA data                                          % GUI: file from the GUI
% load('hex61_pitch80.mat');
load(opts.coordsFile);                                             % GUI: was load('hex61_1mm.mat')
locations_x_y = coords;

% adda a rotation matrix, for #18 and #31
theta = 45*(pi/180);
R = [cos(theta), -sin(theta);
    sin(theta), cos(theta)];

locations_x_y_rot = R * locations_x_y';
locations_x_y_new = locations_x_y_rot';

% use the interpolated data

zero = opts.zero;                                                  % GUI: from the GUI
signal_start = 690;
signal_end = 720;

if interp_flag == 1
    zero = zero * upsampleFactor;
    signal_start = signal_start * upsampleFactor;
    signal_end = signal_end * upsampleFactor;
end

signal_start_offset = signal_start - zero + 1;
signal_end_offset = signal_end - zero + 1;

selected_data = data_raw(signal_start:signal_end,:);
% selected_data_interp = data_raw_interp(signal_start:signal_end,:);

selected_data_env = abs(hilbert(selected_data));
% selected_data_env = abs(hilbert(selected_data_interp));

% plot out all coordinates on a 2D plane
x = locations_x_y_new(:,1)';
y = locations_x_y_new(:,2)';

figure
scatter(x,y,36,'filled');
% scatter(x(31),y(31),36,'filled');
grid on
axis equal tight
xlabel('x');ylabel('y');title('Points');

% hold on; plot(x,y,'-');hold off;

% label each point
labels = compose('P%d',1:numel(x));
text(x, y, labels, 'VerticalAlignment','bottom','HorizontalAlignment','right')
%% Parameters
num_samples = size(selected_data_env, 1);

% Create and crop grid to only cover the hexagon
% margin = 10; % small padding

grid_size_x = 8;
grid_size_y = 8;
grid_range_x = min(x) : grid_size_x : max(x);
grid_range_y = min(y) : grid_size_y : max(y);
[grid_x, grid_y] = meshgrid(grid_range_x, grid_range_y);

% Allocate 3D volume
volume_3d = zeros(length(grid_range_y), length(grid_range_x), num_samples);
pMUT_base = zeros(length(grid_range_y), length(grid_range_x),1);

%% Loop through all depths
for depth_idx = 1:num_samples
    known_x = [x];
    known_y = [y];

    int = selected_data_env(depth_idx, :); % 1x61 slice
    % interpolation algorithm
    known_intensity = [int];
    % interpolate to the 2D grid
    slice = griddata(known_x, known_y, known_intensity, grid_x, grid_y, 'cubic');
    slice(isnan(slice)) = 0;   % replace NaNs with 0

    volume_3d(:, :, depth_idx) = slice;

end

% make the pMUT
known_x = [x];
known_y = [y];
int = 100*ones(1,61);
% interpolation algorithm
known_intensity = [int];
% interpolate to the 2D grid
slice = griddata(known_x, known_y, known_intensity, grid_x, grid_y, 'cubic');
slice(isnan(slice)) = 0;   % replace NaNs with 0
pMUT_base = slice;

%% MIP along X-axis (side view, result is Y×Z image)

mip_x = max(volume_3d, [], 3);
mip_x = squeeze(mip_x); % Remove singleton dimension

mip_x_stat = mip_x(:);
mip_x_stat = mip_x_stat(mip_x_stat ~= 0);
mip_max = max(mip_x_stat(:))
mip_min = min(mip_x_stat(:))
mip_mean = mean(mip_x_stat(:))

figure;
imagesc(grid_range_x,grid_range_y,mip_x,[0 150]);
set(gca, 'YDir', 'normal'); % necessary
xlabel('Unit: \mum', 'Interpreter', 'tex', 'FontSize', 18);
ylabel('Unit: \mum', 'Interpreter', 'tex', 'FontSize', 18)
colormap hot; axis image; colorbar;
title('Z projection (top view)');

hold on;
scatter(x, y, 50, 'white', 'filled');
axis equal
labels = compose('P%d',1:numel(x));
text(x, y, labels, 'VerticalAlignment','bottom','HorizontalAlignment','right','Color', 'white');

%% Apply simple depth-only smoothing
% sigma_xy = 1e-6;    % almost no blur in x/y
% sigma_z = 1e-10;       % blur along depth
% volume_3d_smoothed = imgaussfilt3(volume_3d, [sigma_xy sigma_xy sigma_z]);
% volume_3d_smoothed = volume_3d;
% normalize the smoothed volume
% volume_3d_smoothed = volume_3d_smoothed / max(volume_3d_smoothed(:));

% threshold
% maxVal = max(volume_3d(:));
% volume_3d(volume_3d < maxVal*0.2) = 0;

% assemble with the pMUT base
entire_volume = zeros(length(grid_range_y), length(grid_range_x), signal_end-zero+1);
entire_volume(:,:,1) = pMUT_base;
entire_volume(:,:,signal_start_offset:signal_end_offset) = volume_3d;


% Plot the 3D interpolated images
figure;

sx = grid_size_x;
sy = grid_size_y;
sz = 1/62.5e6*1480e6;

if interp_flag == 1
    sz = 1/62.5e6*1480e6/upsampleFactor; % if use interpolated data
end

A = [sx 0  0  0;
     0  sy 0  0;
     0  0  sz 0;
     0  0  0  1];

tform = affinetform3d(A);
viewer = viewer3d;
% h = volshow(entire_volume, 'Colormap', hot);
h = volshow(entire_volume, 'Colormap', hot,Parent=viewer, Transformation=tform);
h.Alphamap = linspace(0,0.6,256)'.^1.5;  % min opacityf  = 0.

end
