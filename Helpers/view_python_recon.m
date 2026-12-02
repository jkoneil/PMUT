% VIEW_PYTHON_RECON  Display a Python reconstruction with the lab's MATLAB display code
% (display section of the lab's TRHexArray3D1mmpMUT_TK: Y-plane slice + abs isosurface at half max).
%
% Make the .mat first (Python savemat block, or the one-line conversion of img_reconstruction.npy),
% then click Run here and pick that file.
clear; close all;

%% load the Python result
[f, p] = uigetfile('*reconstruction.mat', 'Pick a reconstruction');
if isequal(f, 0), error('No file selected'); end
load(fullfile(p, f));                       % Img (z,x,y), xo, yo, zo, coord
Img = double(Img);

atPeak = true;    % true = slice through the brightest voxel; false = plane Y = 0
% (the lab script used a hardcoded index, 117, chosen for its target)

%% choose the slice
if atPeak
    [~, k] = max(abs(Img(:)));
    [~, ~, iy0] = ind2sub(size(Img), k);
else
    [~, iy0] = min(abs(yo));
end

%% image display
% visualize a 2D slice (plane Y = yo(iy0))
figure
imagesc(xo, zo, Img(:, :, iy0))             % colormap-based image of a 2D slice
colorbar;
ImgMax = max(Img(:));                       % global 3D image brightness max
clim([0 ImgMax])                            % do not display the negative brightness values (artifactual)
%clim([0.5*ImgMax ImgMax])                  % optional: only display within -6 dB of brightness
ax = gca;
ax.YDir = 'normal';
axis image
colormap hot
xlabel('X (mm)'); ylabel('Z (mm)')
title(sprintf('%s   y = %.2f mm', strrep(f, '_', '\_'), yo(iy0)))

% visualize a 3D isosurface at -6 dB (or half) brightness level
figure
Img1 = permute(Img, [3, 2, 1]);             % (z,x,y) -> (y,x,z), the order meshgrid expects
[X, Y, Z] = meshgrid(xo, yo, zo);
isosurface(X, Y, Z, abs(Img1), ImgMax*0.5)
daspect([1 1 1]);
xlabel('X (mm)');
ylabel('Y (mm)');
zlabel('Z (mm)');
hold on
scatter(coord(:,1)*0.001, coord(:,2)*0.001) % pMUT element centers
title(strrep(f, '_', '\_'))