clear;
close all;

%% 1. 相機投影矩陣 (3x4)
PL = [
    798.693916 -2438.153488 1568.674338 -542599.034996;
    -44.838945 1433.912029 2576.399630 -1176685.647358;
    -0.840873 -0.344537 0.417405 382.793511
];

PR = [
    -1637.716757 -2219.766493 1197.398899 -204461.293348;
    134.337309 1137.184109 2717.483226 -1276228.906966;
    -0.920762 0.371953 0.117677 583.522681
];

P022 = [
    -455.639422 -2578.896245 1478.151026 -435397.162119;
    77.582603 1304.011367 2643.763338 -1225426.099974;
    -0.965119 0.001370 0.261809 490.255024
];

%% 2. 讀取影像與 SIFT 特徵匹配
I1 = imread("Left.png");
I2 = imread("Right.png");
G1 = im2gray(I1);
G2 = im2gray(I2);

points1 = detectSIFTFeatures(G1);
points2 = detectSIFTFeatures(G2);
[f1, vpts1] = extractFeatures(G1, points1);
[f2, vpts2] = extractFeatures(G2, points2);

indexPairs = matchFeatures(f1, f2, ...
    "Unique", true, ...
    "MaxRatio", 0.7, ...
    "MatchThreshold", 60);

matched1 = vpts1(indexPairs(:,1));
matched2 = vpts2(indexPairs(:,2));

%% 3. 由 PL, PR 計算 Fundamental Matrix F
CL = null(PL);
eR = PR * CL;
Ex = [
    0,      -eR(3),  eR(2);
    eR(3),   0,     -eR(1);
   -eR(2),   eR(1),  0
];
F = Ex * PR * pinv(PL);
F = F / norm(F, 'fro');

[U, S, V] = svd(F);
S(3,3) = 0;
F = U * S * V';

%% 4. Sampson Distance 篩選 Inliers
dist = sampsonDistance(F, matched1.Location, matched2.Location);
inliers = dist < 4;
inlier1 = matched1(inliers);
inlier2 = matched2(inliers);

figure;
showMatchedFeatures(I1, I2, inlier1, inlier2, "montage");
title("Inlier Matches");

%% 5. 校正並自動決定視差範圍 + 縮小影像穩定計算 SGM
[tform1, tform2] = estimateStereoRectification(F, inlier1, inlier2, size(G1));

p1r = transformPointsForward(tform1, inlier1.Location);
p2r = transformPointsForward(tform2, inlier2.Location);
dx = p1r(:,1) - p2r(:,1);

% 用百分位數排除少數 outlier，印出真實視差分布
q_dx = prctile(dx, [1 5 50 95 99]);
fprintf("dx 百分位 [1%%, 5%%, 50%%, 95%%, 99%%]: [%.1f, %.1f, %.1f, %.1f, %.1f]\n", q_dx);

% 計算共用的世界座標範圍
[xlim1, ylim1] = outputLimits(tform1, [1 size(G1,2)], [1 size(G1,1)]);
[xlim2, ylim2] = outputLimits(tform2, [1 size(G2,2)], [1 size(G2,1)]);
xMin = floor(min(xlim1(1), xlim2(1)));
xMax = ceil(max(xlim1(2), xlim2(2)));
yMin = floor(min(ylim1(1), ylim2(1)));
yMax = ceil(max(ylim1(2), ylim2(2)));

outRef = imref2d([yMax - yMin + 1, xMax - xMin + 1], [xMin xMax], [yMin yMax]);

% 同時產生有效區域 mask，避免把 imwarp 補的黑邊拿去算視差
J1 = imwarp(G1, tform1, "OutputView", outRef);
J2 = imwarp(G2, tform2, "OutputView", outRef);
mask1 = imwarp(true(size(G1)), tform1, "OutputView", outRef);

% 縮小影像再做 disparitySGM（視差範圍與雜訊都會減半）
scale = 0.5;
J1_s = imresize(J1, scale);
J2_s = imresize(J2, scale);

% 依據 2% ~ 98% 自動換算 16 的倍數作為 dispRange
d_min = floor((prctile(dx, 2) * scale - 16) / 16) * 16;
d_max = ceil((prctile(dx, 98) * scale + 16) / 16) * 16;
dispRange_s = [d_min, d_max];
fprintf("Scaled dispRange (scale=%.2f): [%d, %d]\n", scale, dispRange_s(1), dispRange_s(2));

% 1. 放寬 UniquenessThreshold 讓磚塊與深色區域保留更多有效點
D_s = disparitySGM(J1_s, J2_s, ...
    "DisparityRange", dispRange_s, ...
    "UniquenessThreshold", 3);   % 由 10 降至 3（甚至可試 0~5）

% 2. 只排除貼近搜尋邊界的無效值
invalid_s = ~isfinite(D_s) | ...
    D_s <= dispRange_s(1) + 2 | ...
    D_s >= dispRange_s(2) - 2;
D_s(invalid_s) = NaN;

% 3. 遮罩內縮改小一點（15 -> 5），避免切掉有用的邊緣
mask1_clean = imerode(mask1, strel('disk', 5));
mask1_s = imresize(mask1_clean, size(D_s), 'nearest');
D_s(~mask1_s) = NaN;

% 4. 移除原本的 50px bwareaopen，改成只清掉極小雜點（小於 8 px）
validMask = bwareaopen(isfinite(D_s), 8);
D_s(~validMask) = NaN;

% 5. 縮小中值濾波視窗（[5 5] -> [3 3]），避免把邊緣與細節抹平
D_tmp = fillmissing(D_s, 'nearest', 2);
D_tmp = fillmissing(D_tmp, 'nearest', 1);
D_med = medfilt2(D_tmp, [3 3]);
D_s(validMask) = D_med(validMask);

% 6. 放大回原解析度並只補小於 16 px 的小缺口
D = imresize(D_s, size(J1), "nearest") / scale;
D = fillmissing(D, 'linear', 2, 'MaxGap', 16);
D(~mask1_clean) = NaN;

dispRange = dispRange_s / scale;

figure;
imshow(D, dispRange);
colormap jet; colorbar;
title("Cleaned & Scaled Disparity Map");

%% 6. 透過 outRef 轉回世界座標，再反投影回原圖
[H_r, W_r] = size(D);
[xr, yr] = meshgrid(1:W_r, 1:H_r);

validD = isfinite(D);
x1r = double(xr(validD));
y1r = double(yr(validD));
d   = double(D(validD));

x2r = x1r - d;
y2r = y1r;

[x1w, y1w] = intrinsicToWorld(outRef, x1r, y1r);
[x2w, y2w] = intrinsicToWorld(outRef, x2r, y2r);

pts1_orig = transformPointsInverse(tform1, [x1w, y1w]);
pts2_orig = transformPointsInverse(tform2, [x2w, y2w]);

[H, W, ~] = size(I1);

% 過濾落在原始影像範圍內的點，避免 sub2ind 索引超界
inBounds = pts1_orig(:,1) >= 1 & pts1_orig(:,1) <= W & ...
    pts1_orig(:,2) >= 1 & pts1_orig(:,2) <= H & ...
    pts2_orig(:,1) >= 1 & pts2_orig(:,1) <= W & ...
    pts2_orig(:,2) >= 1 & pts2_orig(:,2) <= H;

pts1_orig = pts1_orig(inBounds, :);
pts2_orig = pts2_orig(inBounds, :);

% 從 Left 與 Right 同時取色並平均
idx1 = sub2ind([H, W], round(pts1_orig(:,2)), round(pts1_orig(:,1)));
idx2 = sub2ind([H, W], round(pts2_orig(:,2)), round(pts2_orig(:,1)));

I1_d = im2double(I1);
I2_d = im2double(I2);
getColor = @(img, idx) [img(idx), img(idx + H*W), img(idx + 2*H*W)];
colors = 0.5 * (getColor(I1_d, idx1) + getColor(I2_d, idx2));

% 進行三角測量得到 3D 點雲 X（注意 PL', PR' 要轉置為 4x3）
X = triangulate(pts1_orig, pts2_orig, PL', PR');

%% 7. 投影至 P022（使用正確 H, W + 簡單 2x2 Splatting 減少孔洞）
Xh = [X, ones(size(X,1), 1)]';
q = P022 * Xh;
u = q(1,:) ./ q(3,:);
v = q(2,:) ./ q(3,:);

C_cam = null(P022);
C_cam = C_cam(1:3) ./ C_cam(4);
depth = vecnorm(X - C_cam', 2, 2);

valid = u >= 1 & u <= W-1 & ...
    v >= 1 & v <= H-1 & ...
    q(3,:) > 0 & ...
    isfinite(depth');

u = round(u(valid));
v = round(v(valid));
depth = depth(valid);
colors = colors(valid, :);

DepthMap = nan(H, W);
SynthImg = zeros(H, W, 3);
HitMask  = false(H, W);

% 簡單 2x2 splatting：避免像素間出現密密麻麻的黑點
for k = 1:length(u)
    x0 = u(k); y0 = v(k);
    dk = depth(k); ck = colors(k, :);
    for dy = 0:1
        for dx = 0:1
            x = x0 + dx; y = y0 + dy;
            if isnan(DepthMap(y, x)) || dk < DepthMap(y, x)
                DepthMap(y, x) = dk;
                SynthImg(y, x, :) = ck;
                HitMask(y, x) = true;
            end
        end
    end
end

%% 8. 改進補洞（消除四周橫向拉線條紋）
SynthImg_filled = SynthImg;

% 1. 只補「被有效點包圍」或「距離有效點很近」的小空洞，不把邊緣往外無限拉線
% 先建立一個擴張後的有效區域遮罩（只允許在物體周圍 12 px 內補洞）
FillRegion = imclose(HitMask, strel('disk', 12));

for c = 1:3
    ch = SynthImg(:,:,c);
    ch(~HitMask) = NaN;
    % 使用區域內插補洞（MATLAB 內建 regionfill 效果比 fillmissing 自然非常多）
    holeMask = FillRegion & ~HitMask;
    ch_tmp = ch;
    ch_tmp(~HitMask) = 0;
    ch_filled = regionfill(ch_tmp, holeMask);
    SynthImg_filled(:,:,c) = ch_filled;
end

%% 9. 顯示結果
figure;
imagesc(DepthMap);
axis image;
colormap jet;
colorbar;
title("Target 022 Dense Depth Map");

figure;
imshow(SynthImg);
title("Target 022 Novel View (Before Hole Filling)");

figure;
imshow(SynthImg_filled);
title("Target 035 Novel View (After Hole Filling)");