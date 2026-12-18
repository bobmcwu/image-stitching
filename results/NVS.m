clear;
close all;

PL = [
    -2373.739147 -1514.796229 1055.461241 -72804.901683;
    610.964532 662.547611 2807.793136 -1361296.026140;
    -0.693790 0.689242 0.208810 523.429556
    ];

PR = [
    40.599393 -2465.091274 1721.894387 -601455.414883;
    586.411244 1519.895550 2458.045700 -1130783.200574;
    -0.880821 -0.017980 0.473108 356.302674
    ];

I1 = imread("Left.png");
I2 = imread("Right.png");

G1 = im2gray(I1);
G2 = im2gray(I2);

figure;
imshowpair(I1, I2, "montage");

points1 = detectSIFTFeatures(G1);
points2 = detectSIFTFeatures(G2);

[f1, vpts1] = extractFeatures(G1, points1);
[f2, vpts2] = extractFeatures(G2, points2);

indexPairs = matchFeatures(f1, f2, ...
    "Unique", true, ...
    "MaxRatio", 0.7, ...
    "MatchThreshold", 40);

matched1 = vpts1(indexPairs(:,1));
matched2 = vpts2(indexPairs(:,2));

figure;
showMatchedFeatures(I1, I2, ...
    matched1, matched2, "montage");

% Left Camera Center
CL = null(PL);

% Right Epipole
eR = PR * CL;

% Skew-symmetric matrix
e = eR;

Ex = [
    0,    -e(3),  e(2);
    e(3),  0,    -e(1);
    -e(2),  e(1),  0
    ];

% Fundamental Matrix
F = Ex * PR * pinv(PL);

% Normalize
F = F / norm(F, 'fro');

% Enforce rank 2
[U,S,V] = svd(F);
S(3,3) = 0;
F = U * S * V';

% Sampson Distance
pts1 = matched1.Location;
pts2 = matched2.Location;

dist = sampsonDistance(F, pts1, pts2);

% Geometric filtering
threshold = 4;

inliers = dist < threshold;

inlier1 = matched1(inliers);
inlier2 = matched2(inliers);

figure;
showMatchedFeatures(I1, I2, ...
    inlier1, inlier2, "montage");

[tform1, tform2] = estimateStereoRectification( ...
    F, inlier1, inlier2, size(G1));

[J1, J2] = rectifyStereoImages( ...
    G1, G2, tform1, tform2);

figure;
imshowpair(J1, J2, "montage");

D = disparitySGM( ...
    J1, J2, ...
    "DisparityRange", [0 128]);

figure;
imshow(D, [0 128]);
colormap jet;
colorbar;
title("Disparity Map");

worldPoints = triangulate( ...
    matched1, matched2, PL, PR);

X = worldPoints;

P022 = [
    -1301.490655 -2266.858005 1486.849166 -396872.273316;
    713.400529  1098.516027 2642.020347 -1255970.275996;
    -0.877465     0.353366    0.324326     454.406028
    ];

Xh = [X, ones(size(X,1),1)]';

q = P022 * Xh;

u = q(1,:) ./ q(3,:);
v = q(2,:) ./ q(3,:);

C = null(P022);

C = C(:,1:3) ./ C(4,1);

depth = vecnorm(X - C', 2, 2);

H = 1080;
W = 1920;

DepthMap = nan(H, W);

valid = u >= 1 & u <= W & ...
    v >= 1 & v <= H & ...
    q(3,:) > 0;

u = round(u(valid));
v = round(v(valid));
depth = depth(valid);

for k = 1:length(u)
    x = u(k);
    y = v(k);

    if isnan(DepthMap(y,x)) || depth(k) < DepthMap(y,x)
        DepthMap(y,x) = depth(k);
    end
end

figure;
imagesc(DepthMap);
axis image;
colorbar;
title("Target 022 Depth Map");