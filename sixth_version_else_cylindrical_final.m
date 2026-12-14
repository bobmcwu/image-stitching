clc;
clear;
close all;

% Reproducibility: fix MATLAB's random-number stream.
% This makes the random samples used by Translation RANSAC repeatable.
rng(0,'twister');

%% 1. Dataset Selection and Image Loading

datasetName = 'ESTU';             % ICE / ESTU / NSH
showDiagnostics = false;          % Do not save separate keypoint diagnostic figures
saveResults = true;
resultFile = ['SIFT_Cylindrical_Global_' datasetName '.mat'];

rootFolder = uigetdir(pwd,'Select Dataset Root Folder');
if isequal(rootFolder,0)
    error('No folder selected.');
end

datasetFolder = fullfile(rootFolder,datasetName);
if ~isfolder(datasetFolder)
    error('Dataset folder does not exist: %s',datasetFolder);
end

allFiles = dir(datasetFolder);
files = allFiles([]);
for n = 1:numel(allFiles)
    if allFiles(n).isdir, continue; end
    [~,baseName,ext] = fileparts(allFiles(n).name);
    isSupportedImage = any(strcmpi(ext,{'.jpg','.jpeg','.png'}));
    % Never re-read this program's generated match/panorama images as inputs.
    % They are PNG files saved in the dataset folder during previous runs.
    isGeneratedOutput = startsWith(baseName,'SIFT_','IgnoreCase',true);
    if isSupportedImage && ~isGeneratedOutput
        files(end+1,1) = allFiles(n); %#ok<SAGROW>
    end
end
if isempty(files)
    error('No original JPG, JPEG, or PNG images found. Generated SIFT_*.png files are excluded.');
end
if numel(files)<2
    error('At least two original input images are required for stitching.');
end
% Natural filename order: image_2 is placed before image_10.
% This is important because Stage 10 matches consecutive images in this order.
[~,idx] = naturalSortNames({files.name});
files = files(idx);
numImages = numel(files);

fprintf('Dataset: %s | Original input images: %d\n',datasetName,numImages);
fprintf('Generated SIFT_*.png files are excluded from the input list.\n');
fprintf('Diagnostics figures: %d\n',showDiagnostics);

%% 2. Original Image Input and Cylindrical Projection

% Read each image inside the main processing loop. Do not keep all source
% images and all grayscale images in memory simultaneously.

%% 3. SIFT Parameters

cylindricalFocalRatio = 0.90; % Same focal-length rule for all datasets

numIntervals = 3;
numScales = numIntervals+3;       % 6 Gaussian levels
numDogScales = numScales-1;       % 5 DoG levels
numOctaves = 3;

sigma0 = 1.6;
inputSigma = 0.5;
doublingFactor = 2;
k = 2^(1/numIntervals);

contrastThreshold = 0.03;         % Applied to DoG values in [0,1] image scale
edgeThreshold = 10;
maxLocalizationIterations = 5;

numOrientationBins = 36;
orientationSigmaFactor = 1.5;
orientationPeakRatio = 0.8;
numHistogramSmooth = 6;           % Implementation choice, not a Lowe-mandated count

%% 4-8. Process Images Sequentially

% Result columns:
% [x_original, y_original, sigma_original, DoG_response, orientation_deg, octave, dog_scale] 
% The scale is converted from octave coordinates to original-image pixels.
allKeypoints = cell(numImages,1);
keypointCounts = zeros(numImages,numOctaves,3);

for imageIndex = 1:numImages
    fprintf('\n====================================================\n');
    fprintf('Processing %d/%d: %s\n',imageIndex,numImages,files(imageIndex).name);

    %% Stage 1 continued: Load and grayscale only the current image
    imagePath = fullfile(datasetFolder,files(imageIndex).name);
    I = imread(imagePath);

    % Supplied ESTU images have EXIF Orientation=6; correct pixel orientation.
    if strcmpi(datasetName,'ESTU')
        I = rot90(I,3);
    end

    if ndims(I)==3
        gray = im2single(rgb2gray(I));
    else
        gray = im2single(I);
    end
    clear I;

    [originalH,originalW] = size(gray);
    cylindricalFocal = cylindricalFocalRatio*originalW;
    gray = cylindricalProjectGray(gray,cylindricalFocal);

    %% Stage 4: Double the current image and build scale space by octave
    doubled = imresize(gray,[2*originalH,2*originalW],'bilinear');
    clear gray;
    currentBase = doubled;
    clear doubled;

    imageKeypoints = zeros(0,7,'single');

    for octave = 1:numOctaves
        fprintf('  Octave %d/%d: ',octave,numOctaves);

        [baseH,baseW] = size(currentBase);
        if baseH < 24 || baseW < 24
            fprintf('image too small; stopping octaves.\n');
            break;
        end

        gaussianImages = cell(numScales,1);

        if octave==1
            baseSigma = doublingFactor*inputSigma;
        else
            baseSigma = sigma0;
        end

        previousSigma = baseSigma;
        levelInput = currentBase;

        for scaleIndex = 1:numScales
            targetSigma = sigma0*k^(scaleIndex-1);
            incrementalSigma = sqrt(max(targetSigma^2-previousSigma^2,0));

            if incrementalSigma > 1e-8
                radius = ceil(3*incrementalSigma);
                % imfilter in this MATLAB environment requires the filter
                % kernel (second input) to be double. Keep image data single
                % to limit memory use, but construct G as double.
                [X,Y] = meshgrid(-radius:radius,-radius:radius);
                G = exp(-(X.^2+Y.^2)/(2*double(incrementalSigma^2)));
                G = G/sum(G(:));
                levelInput = imfilter(levelInput,G,'replicate','same');
            end

            gaussianImages{scaleIndex} = levelInput;
            previousSigma = targetSigma;
        end

        %% Stage 5: Difference of Gaussian for this octave only
        dogImages = cell(numDogScales,1);
        for scaleIndex = 1:numDogScales
            dogImages{scaleIndex} = ...
                gaussianImages{scaleIndex+1}-gaussianImages{scaleIndex};
        end

        %% Stage 6: 26-neighbour scale-space extrema
        candidates = zeros(0,4,'single');
        [H,W] = size(dogImages{1});

        for scaleIndex = 2:numDogScales-1
            Dprev = dogImages{scaleIndex-1};
            D = dogImages{scaleIndex};
            Dnext = dogImages{scaleIndex+1};

            center = D(2:H-1,2:W-1);
            isMaximum = true(H-2,W-2);
            isMinimum = true(H-2,W-2);

            for ds = -1:1
                if ds==-1
                    neighborImage = Dprev;
                elseif ds==0
                    neighborImage = D;
                else
                    neighborImage = Dnext;
                end

                for dy = -1:1
                    for dx = -1:1
                        if ds==0 && dy==0 && dx==0, continue; end
                        neighbor = neighborImage( ...
                            2+dy:H-1+dy,2+dx:W-1+dx);
                        isMaximum = isMaximum & (center>neighbor);
                        isMinimum = isMinimum & (center<neighbor);
                    end
                end
            end

            [yy,xx] = find(isMaximum|isMinimum);
            if ~isempty(xx)
                ind = sub2ind(size(center),yy,xx);
                candidates = [candidates; single(xx+1),single(yy+1), ...
                    repmat(single(scaleIndex),numel(xx),1),center(ind)]; %#ok<AGROW>
            end
        end
        keypointCounts(imageIndex,octave,1) = size(candidates,1);

        %% Stage 7: Taylor localization, contrast and edge rejection
        localized = zeros(0,4,'single');

        for p = 1:size(candidates,1)
            if mod(p,5000)==0
                fprintf('    Taylor localization: %d/%d candidates\n',p,size(candidates,1));
            end
            x = double(candidates(p,1));
            y = double(candidates(p,2));
            s = double(candidates(p,3));
            converged = false;
            rejected = false;

            for iter = 1:maxLocalizationIterations
                if s<2 || s>numDogScales-1 || ...
                   x<=1 || x>=W-1 || y<=1 || y>=H-1
                    rejected = true; break;
                end

                xi = round(x); yi = round(y);
                Dprev = dogImages{s-1};
                D = dogImages{s};
                Dnext = dogImages{s+1};
                value = double(D(yi,xi));

                Dx = double(D(yi,xi+1)-D(yi,xi-1))/2;
                Dy = double(D(yi+1,xi)-D(yi-1,xi))/2;
                Ds = double(Dnext(yi,xi)-Dprev(yi,xi))/2;
                g = [Dx;Dy;Ds];

                Dxx = double(D(yi,xi+1)-2*D(yi,xi)+D(yi,xi-1));
                Dyy = double(D(yi+1,xi)-2*D(yi,xi)+D(yi-1,xi));
                Dss = double(Dnext(yi,xi)-2*D(yi,xi)+Dprev(yi,xi));
                Dxy = double(D(yi+1,xi+1)-D(yi+1,xi-1) ...
                    -D(yi-1,xi+1)+D(yi-1,xi-1))/4;
                Dxs = double(Dnext(yi,xi+1)-Dnext(yi,xi-1) ...
                    -Dprev(yi,xi+1)+Dprev(yi,xi-1))/4;
                Dys = double(Dnext(yi+1,xi)-Dnext(yi-1,xi) ...
                    -Dprev(yi+1,xi)+Dprev(yi-1,xi))/4;

                Hm = [Dxx,Dxy,Dxs;Dxy,Dyy,Dys;Dxs,Dys,Dss];
                if any(~isfinite(Hm(:))) || rcond(Hm)<1e-10
                    rejected = true; break;
                end
                offset = -(Hm\g);
                if any(~isfinite(offset))
                    rejected = true; break;
                end
                if all(abs(offset)<0.5)
                    converged = true; break;
                end

                mx = round(offset(1)); my = round(offset(2)); ms = round(offset(3));
                if mx==0 && my==0 && ms==0
                    rejected = true; break;
                end
                x = x+mx; y = y+my; s = s+ms;
            end

            if rejected || ~converged, continue; end

            xi = round(x); yi = round(y);
            if s<2 || s>numDogScales-1 || ...
               xi<=1 || xi>=W || yi<=1 || yi>=H
                continue;
            end

            Dprev = dogImages{s-1};
            D = dogImages{s};
            Dnext = dogImages{s+1};
            value = double(D(yi,xi));

            Dx = double(D(yi,xi+1)-D(yi,xi-1))/2;
            Dy = double(D(yi+1,xi)-D(yi-1,xi))/2;
            Ds = double(Dnext(yi,xi)-Dprev(yi,xi))/2;
            g = [Dx;Dy;Ds];

            Dxx = double(D(yi,xi+1)-2*D(yi,xi)+D(yi,xi-1));
            Dyy = double(D(yi+1,xi)-2*D(yi,xi)+D(yi-1,xi));
            Dss = double(Dnext(yi,xi)-2*D(yi,xi)+Dprev(yi,xi));
            Dxy = double(D(yi+1,xi+1)-D(yi+1,xi-1) ...
                -D(yi-1,xi+1)+D(yi-1,xi-1))/4;
            Dxs = double(Dnext(yi,xi+1)-Dnext(yi,xi-1) ...
                -Dprev(yi,xi+1)+Dprev(yi,xi-1))/4;
            Dys = double(Dnext(yi+1,xi)-Dnext(yi-1,xi) ...
                -Dprev(yi+1,xi)+Dprev(yi-1,xi))/4;
            Hm = [Dxx,Dxy,Dxs;Dxy,Dyy,Dys;Dxs,Dys,Dss];

            if any(~isfinite(Hm(:))) || rcond(Hm)<1e-10, continue; end
            offset = -(Hm\g);
            if any(~isfinite(offset)) || any(abs(offset)>=0.5), continue; end

            response = value+0.5*(g'*offset);
            if abs(response)<contrastThreshold, continue; end

            spatialDet = Dxx*Dyy-Dxy^2;
            spatialTrace = Dxx+Dyy;
            if spatialDet<=0, continue; end
            edgeRatio = (spatialTrace^2)/spatialDet;
            edgeLimit = ((edgeThreshold+1)^2)/edgeThreshold;
            if edgeRatio>=edgeLimit, continue; end

            localized(end+1,:) = single([xi+offset(1),yi+offset(2), ...
                s+offset(3),response]); %#ok<SAGROW>
        end
        keypointCounts(imageIndex,octave,2) = size(localized,1);

        %% Stage 8: Orientation assignment
        oriented = zeros(0,5,'single');

        for p = 1:size(localized,1)
            if mod(p,500)==0
                fprintf('    Orientation assignment: %d/%d keypoints\n',p,size(localized,1));
            end
            x = double(localized(p,1));
            y = double(localized(p,2));
            scale = double(localized(p,3));
            response = double(localized(p,4));

            % DoG layer j is the difference between Gaussian levels j and j+1.
            % Its nominal scale is the geometric midpoint: sigma0*k^(j-0.5).
            % Taylor's fractional scale offset is retained. For orientation,
            % interpolate the adjacent Gaussian images at position j+0.5+offset.
            sigmaKeypoint = sigma0*k^(scale-0.5);
            gaussianPosition = scale+0.5;
            gaussianPosition = max(1,min(numScales,gaussianPosition));
            gaussianLow = floor(gaussianPosition);
            gaussianHigh = min(numScales,gaussianLow+1);
            gaussianFraction = gaussianPosition-gaussianLow;
            % IMPORTANT PERFORMANCE FIX:
            % Do not blend two full-resolution Gaussian images for every
            % keypoint. Interpolate only the local gradient samples below.
            Glo = gaussianImages{gaussianLow};
            Ghi = gaussianImages{gaussianHigh};
            [gH,gW] = size(Glo);

            sigmaOri = orientationSigmaFactor*sigmaKeypoint;
            radius = ceil(3*sigmaOri);
            xc = round(x); yc = round(y);

            if xc-radius<2 || xc+radius>gW-1 || ...
               yc-radius<2 || yc+radius>gH-1
                continue;
            end

            histOri = zeros(numOrientationBins,1);
            for dy = -radius:radius
                for dx = -radius:radius
                    px = xc+dx; py = yc+dy;
                    gxLow = double(Glo(py,px+1)-Glo(py,px-1))/2;
                    gyLow = double(Glo(py+1,px)-Glo(py-1,px))/2;
                    if gaussianHigh==gaussianLow
                        gx = gxLow;
                        gy = gyLow;
                    else
                        gxHigh = double(Ghi(py,px+1)-Ghi(py,px-1))/2;
                        gyHigh = double(Ghi(py+1,px)-Ghi(py-1,px))/2;
                        gx = (1-gaussianFraction)*gxLow + gaussianFraction*gxHigh;
                        gy = (1-gaussianFraction)*gyLow + gaussianFraction*gyHigh;
                    end
                    mag = hypot(gx,gy);
                    angle = mod(atan2d(gy,gx),360);
                    % Gaussian weighting is centered at the interpolated
                    % keypoint location, not its rounded pixel coordinate.
                    weight = exp(-((px-x)^2+(py-y)^2)/(2*sigmaOri^2));
                    binPosition = angle/360*numOrientationBins;
                    lowerBin = floor(binPosition);
                    fraction = binPosition-lowerBin;
                    bin1 = mod(lowerBin,numOrientationBins)+1;
                    bin2 = mod(lowerBin+1,numOrientationBins)+1;
                    histOri(bin1) = histOri(bin1)+mag*weight*(1-fraction);
                    histOri(bin2) = histOri(bin2)+mag*weight*fraction;
                end
            end

            for smoothIter = 1:numHistogramSmooth
                histOri = (circshift(histOri,2)+4*circshift(histOri,1)+ ...
                    6*histOri+4*circshift(histOri,-1)+ ...
                    circshift(histOri,-2))/16;
            end

            maxPeak = max(histOri);
            if maxPeak<=0, continue; end
            peakThreshold = orientationPeakRatio*maxPeak;

            for bin = 1:numOrientationBins
                prevBin = mod(bin-2,numOrientationBins)+1;
                nextBin = mod(bin,numOrientationBins)+1;
                leftValue = histOri(prevBin);
                centerValue = histOri(bin);
                rightValue = histOri(nextBin);

                if centerValue>leftValue && centerValue>rightValue && ...
                   centerValue>=peakThreshold
                    denom = leftValue-2*centerValue+rightValue;
                    if abs(denom)>1e-10
                        binOffset = 0.5*(leftValue-rightValue)/denom;
                    else
                        binOffset = 0;
                    end
                    binOffset = max(-0.5,min(0.5,binOffset));
                    angle = mod((bin-1+binOffset)*360/numOrientationBins,360);
                    oriented(end+1,:) = single([x,y,scale,response,angle]); %#ok<SAGROW>
                end
            end
        end

        keypointCounts(imageIndex,octave,3) = size(oriented,1);

        % Map 1-based octave pixel-center coordinates back to the original
        % image coordinate system. The input was first enlarged 2x with
        % imresize (pixel-center mapping), then each later octave was formed
        % by taking samples 1,3,5,... from the previous octave.
        % For octave o, factor=2^(o-2), and the corresponding original
        % coordinate is factor*(x_octave-1)+0.75 (same for y).
        if ~isempty(oriented)
            scaleFactorToOriginal = 2^(octave-2);
            originalXY = single(scaleFactorToOriginal) .* ...
                (oriented(:,1:2)-1) + single(0.75);
            sigmaOriginal = single(sigma0*k.^(double(oriented(:,3))-0.5) .* scaleFactorToOriginal);
            octaveColumn = repmat(single(octave),size(oriented,1),1);
            imageKeypoints = [imageKeypoints; ...
                originalXY,sigmaOriginal,oriented(:,4:5),octaveColumn, ...
                oriented(:,3)]; %#ok<AGROW>
        end

        fprintf('candidates=%d, localized=%d, oriented=%d\n', ...
            keypointCounts(imageIndex,octave,1), ...
            keypointCounts(imageIndex,octave,2), ...
            keypointCounts(imageIndex,octave,3));

        %% Stage 4 octave transition and release octave memory
        if octave < numOctaves
            transitionIndex = numIntervals+1;
            nextBase = gaussianImages{transitionIndex};
            currentBase = nextBase(1:2:end,1:2:end);
        end

        clear gaussianImages dogImages candidates localized oriented;
    end

    allKeypoints{imageIndex} = imageKeypoints;
    fprintf('Finished %s: %d oriented keypoints total.\n', ...
        files(imageIndex).name,size(imageKeypoints,1));

    % Optional diagnostics: one figure per image, not dozens of scale windows.
    if showDiagnostics
        preview = imread(imagePath);
        if strcmpi(datasetName,'ESTU'), preview = rot90(preview,3); end
        figure('Name',['SIFT keypoints - ' files(imageIndex).name], ...
            'NumberTitle','off');
        imshow(preview);
        hold on;
        if ~isempty(imageKeypoints)
            plot(imageKeypoints(:,1),imageKeypoints(:,2),'r.','MarkerSize',4);
        end
        title(sprintf('%s: %d oriented keypoints', ...
            files(imageIndex).name,size(imageKeypoints,1)), ...
            'Interpreter','none');
        hold off;
        drawnow;
        clear preview;
    end

    clear currentBase imageKeypoints;
end


%% 9. SIFT Feature Descriptor (128-D)

% Each descriptor is associated with one row of allKeypoints.
% allKeypoints columns:
% [x_original,y_original,sigma_original,DoG_response,orientation,octave,dog_scale]
% Descriptor: 4x4 spatial cells x 8 orientation bins = 128 values.

descriptorGridSize = 4;
descriptorOrientationBins = 8;
descriptorDimension = descriptorGridSize^2*descriptorOrientationBins;
descriptorSigmaFactor = 0.5; % Gaussian window sigma in histogram-bin units
allDescriptors = cell(numImages,1);

fprintf('\n================ STAGE 9: SIFT DESCRIPTORS ================\n');

for imageIndex = 1:numImages
    fprintf('\nStage 9 - %d/%d: %s\n',imageIndex,numImages,files(imageIndex).name);

    keypoints = allKeypoints{imageIndex};
    descriptors = zeros(size(keypoints,1),descriptorDimension,'single');
    descriptorValid = false(size(keypoints,1),1);

    if isempty(keypoints)
        allDescriptors{imageIndex} = descriptors;
        continue;
    end

    % Rebuild one image's Gaussian scale space. This avoids retaining all
    % images' pyramids in memory and uses the same doubling/octave rules.
    imagePath = fullfile(datasetFolder,files(imageIndex).name);
    source = imread(imagePath);
    if strcmpi(datasetName,'ESTU')
        source = rot90(source,3);
    end
    if ndims(source)==3
        gray = im2single(rgb2gray(source));
    else
        gray = im2single(source);
    end
    clear source;
    [originalH,originalW] = size(gray);

    % IMPORTANT: keypoints were detected on the cylindrical image in stages
    % 1-8. Rebuild the descriptor scale space from that SAME cylindrical
    % image, not from the original planar image. Otherwise descriptor
    % coordinates and sampled image content do not correspond.
    descriptorFocal = cylindricalFocalRatio*originalW;
    gray = cylindricalProjectGray(gray,descriptorFocal);

    currentBase = imresize(gray,[2*originalH,2*originalW],'bilinear');
    clear gray;

    for octave = 1:numOctaves
        octaveRows = find(keypoints(:,6)==octave);

        gaussianImages = cell(numScales,1);
        if octave==1
            previousSigma = doublingFactor*inputSigma;
        else
            previousSigma = sigma0;
        end
        levelInput = currentBase;
        for si = 1:numScales
            targetSigma=sigma0*k^(si-1);
            inc=sqrt(max(targetSigma^2-previousSigma^2,0));
            if inc>1e-8
                rad=ceil(3*inc); [XX,YY]=meshgrid(-rad:rad,-rad:rad);
                kernel=exp(-(XX.^2+YY.^2)/(2*inc^2)); kernel=kernel/sum(kernel(:));
                levelInput=imfilter(levelInput,kernel,'replicate','same');
            end
            gaussianImages{si}=levelInput;
            previousSigma=targetSigma;
        end

        for rr = 1:numel(octaveRows)
            row = octaveRows(rr);
            % Invert the original-image coordinate mapping used in stages 1-8.
            octaveFactor = 2^(octave-2);
            x = (double(keypoints(row,1))-0.75)/octaveFactor+1;
            y = (double(keypoints(row,2))-0.75)/octaveFactor+1;
            dogScale = double(keypoints(row,7));
            theta = double(keypoints(row,5));

            % DoG scale j lies between Gaussian levels j and j+1.
            gaussianPosition = max(1,min(numScales,dogScale+0.5));
            gaussianLow = floor(gaussianPosition);
            gaussianHigh = min(numScales,gaussianLow+1);
            gaussianFraction = gaussianPosition-gaussianLow;
            Glo=gaussianImages{gaussianLow};
            Ghi=gaussianImages{gaussianHigh};
            [gH,gW]=size(Glo);

            sigmaOctave = sigma0*k^(dogScale-0.5);
            histWidth = 3*sigmaOctave;
            halfWidth = histWidth*descriptorGridSize*sqrt(2)/2;
            radius = ceil(halfWidth);
            xc=round(x); yc=round(y);
            if xc-radius<2 || xc+radius>gW-1 || yc-radius<2 || yc+radius>gH-1
                continue;
            end

            histograms=zeros(descriptorGridSize,descriptorGridSize, ...
                             descriptorOrientationBins);
            cosTheta=cosd(theta); sinTheta=sind(theta);
            gaussianWindowSigma=descriptorSigmaFactor*descriptorGridSize;

            for dy=-radius:radius
                for dx=-radius:radius
                    px=xc+dx; py=yc+dy;
                    % Rotate sample displacement into keypoint coordinates.
                    rotatedX=( cosTheta*dx + sinTheta*dy)/histWidth;
                    rotatedY=(-sinTheta*dx + cosTheta*dy)/histWidth;
                    colBin=rotatedX+descriptorGridSize/2-0.5;
                    rowBin=rotatedY+descriptorGridSize/2-0.5;
                    if colBin<=-1 || colBin>=descriptorGridSize || ...
                       rowBin<=-1 || rowBin>=descriptorGridSize
                        continue;
                    end

                    gx1=double(Glo(py,px+1)-Glo(py,px-1))/2;
                    gy1=double(Glo(py+1,px)-Glo(py-1,px))/2;
                    if gaussianHigh==gaussianLow
                        gx=gx1; gy=gy1;
                    else
                        gx2=double(Ghi(py,px+1)-Ghi(py,px-1))/2;
                        gy2=double(Ghi(py+1,px)-Ghi(py-1,px))/2;
                        gx=(1-gaussianFraction)*gx1+gaussianFraction*gx2;
                        gy=(1-gaussianFraction)*gy1+gaussianFraction*gy2;
                    end
                    magnitude=hypot(gx,gy);
                    relativeAngle=mod(atan2d(gy,gx)-theta,360);
                    orientationBin=relativeAngle/360*descriptorOrientationBins;
                    spatialWeight=exp(-(rotatedX^2+rotatedY^2)/ ...
                                       (2*gaussianWindowSigma^2));
                    vote=magnitude*spatialWeight;

                    % Trilinear interpolation in row, column, and orientation.
                    r0=floor(rowBin); c0=floor(colBin); o0=floor(orientationBin);
                    rf=rowBin-r0; cf=colBin-c0; of=orientationBin-o0;
                    for dr=0:1
                        rb=r0+dr+1;
                        if rb<1 || rb>descriptorGridSize, continue; end
                        if dr==0, rw=1-rf; else, rw=rf; end
                        for dc=0:1
                            cb=c0+dc+1;
                            if cb<1 || cb>descriptorGridSize, continue; end
                            if dc==0, cw=1-cf; else, cw=cf; end
                            for oo=0:1
                                ob=mod(o0+oo,descriptorOrientationBins)+1;
                                if oo==0, ow=1-of; else, ow=of; end
                                histograms(rb,cb,ob)=histograms(rb,cb,ob)+vote*rw*cw*ow;
                            end
                        end
                    end
                end
            end

            descriptor=histograms(:)';
            descriptorNorm=norm(descriptor);
            if descriptorNorm<=eps || ~isfinite(descriptorNorm)
                continue;
            end
            descriptor=descriptor/descriptorNorm;
            descriptor=min(descriptor,0.2);
            descriptorNorm=norm(descriptor);
            if descriptorNorm<=eps || ~isfinite(descriptorNorm)
                continue;
            end
            descriptor=descriptor/descriptorNorm;
            descriptors(row,:)=single(descriptor);
            descriptorValid(row)=true;
        end

        % Prepare the next octave from Gaussian level numIntervals+1.
        if octave<numOctaves
            transitionImage=gaussianImages{numIntervals+1};
            currentBase=transitionImage(1:2:end,1:2:end);
        end
        clear gaussianImages;
        fprintf('  Octave %d: descriptors computed for %d/%d keypoints\n', ...
            octave,nnz(descriptorValid(octaveRows)),numel(octaveRows));
    end

    % Keep only valid descriptor rows and the exact corresponding keypoints.
    allDescriptors{imageIndex}=descriptors(descriptorValid,:);
    allKeypoints{imageIndex}=keypoints(descriptorValid,:);
    fprintf('  Valid descriptors: %d | dimension: %d\n', ...
        size(allDescriptors{imageIndex},1),descriptorDimension);
    clear currentBase descriptors descriptorValid keypoints;
end


%% 10. Feature Matching (Euclidean Distance + Lowe Ratio Test)

% Match consecutive images in filename order. This is appropriate for
% an ordered panorama sequence. For ICE (2 images), one pair is processed.
ratioThreshold = 0.8;  % Lowe (2004), as stated in the project report
matchChunkSize = 256;  % Limit temporary distance-matrix memory use
maxMatchesToDisplay = 300;
saveMatchFigures = true;  % Save the SIFT ratio-test correspondence visualization

numPairs = max(0,numImages-1);
matchResults = cell(numPairs,1);
pairPreviewFolder = fullfile(datasetFolder,'Pairwise_Results');
if ~exist(pairPreviewFolder,'dir'), mkdir(pairPreviewFolder); end

fprintf('\n================ STAGE 10: FEATURE MATCHING ================\n');
fprintf('Matching consecutive image pairs | Lowe ratio threshold = %.2f\n', ...
        ratioThreshold);

for pairIndex = 1:numPairs
    imageA = pairIndex;
    imageB = pairIndex+1;
    descA = double(allDescriptors{imageA});
    descB = double(allDescriptors{imageB});
    kpA = allKeypoints{imageA};
    kpB = allKeypoints{imageB};

    fprintf('\nPair %d/%d: %s <-> %s\n',pairIndex,numPairs, ...
        files(imageA).name,files(imageB).name);

    pairMatches = zeros(0,4); % [indexA,indexB,bestDistance,ratio]

    if size(descA,1)>=2 && size(descB,1)>=2
        % Compute nearest and second-nearest neighbors in chunks.
        % Squared Euclidean distance: ||a-b||^2 = ||a||^2+||b||^2-2a*b'.
        normB = sum(descB.^2,2)';
        for firstRow = 1:matchChunkSize:size(descA,1)
            lastRow = min(firstRow+matchChunkSize-1,size(descA,1));
            blockA = descA(firstRow:lastRow,:);
            normA = sum(blockA.^2,2);
            distanceSquared = normA + normB - 2*(blockA*descB');
            distanceSquared = max(distanceSquared,0);

            [sortedDistance,indexOrder] = sort(distanceSquared,2,'ascend');
            bestSquared = sortedDistance(:,1);
            secondSquared = sortedDistance(:,2);
            bestIndex = indexOrder(:,1);
            ratio = sqrt(bestSquared)./max(sqrt(secondSquared),eps);
            accepted = ratio < ratioThreshold;

            rowsA = (firstRow:lastRow)';
            if any(accepted)
                acceptedRows = rowsA(accepted);
                acceptedCols = bestIndex(accepted);
                acceptedBest = sqrt(bestSquared(accepted));
                acceptedRatio = ratio(accepted);
                pairMatches = [pairMatches; ...
                    acceptedRows,acceptedCols,acceptedBest,acceptedRatio]; %#ok<AGROW>
            end
            clear distanceSquared sortedDistance indexOrder;
        end
    end

    % Keep the standard Lowe ratio-test correspondences. The additional
    % mutual-nearest-neighbor filter is intentionally omitted so the
    % implementation follows the report's traditional matching pipeline.

    % Sort strongest ratio-test matches first (smaller ratio is better).
    if ~isempty(pairMatches)
        pairMatches = sortrows(pairMatches,4,'ascend');
        pointsA = kpA(pairMatches(:,1),1:2);
        pointsB = kpB(pairMatches(:,2),1:2);
    else
        pointsA = zeros(0,2);
        pointsB = zeros(0,2);
    end

    result = struct();
    result.imageA = files(imageA).name;
    result.imageB = files(imageB).name;
    result.indices = pairMatches(:,1:2);
    result.distances = pairMatches(:,3);
    result.ratios = pairMatches(:,4);
    result.pointsA = pointsA;
    result.pointsB = pointsB;
    matchResults{pairIndex} = result;

    fprintf('  Descriptors: %d vs %d\n',size(descA,1),size(descB,1));
    fprintf('  Mutual ratio-test matches: %d\n',size(pairMatches,1));

    % Save a side-by-side correspondence visualization.
    if saveMatchFigures
        pathA = fullfile(datasetFolder,files(imageA).name);
        pathB = fullfile(datasetFolder,files(imageB).name);
        image1 = imread(pathA);
        image2 = imread(pathB);
        if strcmpi(datasetName,'ESTU')
            image1 = rot90(image1,3);
            image2 = rot90(image2,3);
        end
        image1 = toRGBDouble(image1);
        image2 = toRGBDouble(image2);
        image1 = im2uint8(cylindricalProjectRGB(image1, ...
            cylindricalFocalRatio*size(image1,2)));
        image2 = im2uint8(cylindricalProjectRGB(image2, ...
            cylindricalFocalRatio*size(image2,2)));
        h1=size(image1,1); w1=size(image1,2);
        h2=size(image2,1); w2=size(image2,2);
        canvas=zeros(max(h1,h2),w1+w2,3,'uint8');
        canvas(1:h1,1:w1,:)=image1;
        canvas(1:h2,w1+1:w1+w2,:)=image2;

        fig=figure('Visible','off','Color','w', ...
            'Name',sprintf('Matches %d',pairIndex));
        imshow(canvas); hold on;
        displayCount=min(maxMatchesToDisplay,size(pointsA,1));
        if displayCount>0
            selected=round(linspace(1,size(pointsA,1),displayCount));
            pa=pointsA(selected,:); pb=pointsB(selected,:);
            plot(pa(:,1),pa(:,2),'y+','MarkerSize',5);
            plot(pb(:,1)+w1,pb(:,2),'g+','MarkerSize',5);
            for m=1:displayCount
                line([pa(m,1),pb(m,1)+w1], ...
                     [pa(m,2),pb(m,2)],'Color',[1 0.3 0.2], ...
                     'LineWidth',0.5);
            end
        end
        title(sprintf('%s <-> %s | Ratio-test matches: %d', ...
            files(imageA).name,files(imageB).name,size(pairMatches,1)), ...
            'Interpreter','none');
        hold off;
        figureFile=sprintf('SIFT_Matches_%02d_%02d.png',imageA,imageB);
        saveas(fig,fullfile(pairPreviewFolder,figureFile));
        close(fig);
        clear image1 image2 canvas;
        fprintf('  Match visualization saved: %s\n',figureFile);
    end
end

%% 11-15. RANSAC 2D Translation, Cylindrical Global Panorama

% Following the project report Section 2.2.4:
% after cylindrical projection, estimate only tx and ty.
% pairTransforms{i} maps image i+1 coordinates to image i coordinates.
ransacIterations = 2000;
ransacThreshold = 4.5; % Euclidean displacement residual, projected pixels
ransacConfidence = 0.99;
minInliers = 12;
cylindricalFocalRatio = 0.90; % f in pixels = ratio * image width
blendUseDistanceWeights = true;
panoramaResults = cell(numPairs,1);
savePanoramas = true;

fprintf('\n================ STAGES 11-15: CYLINDRICAL 2D-TRANSLATION PANORAMA ================\n');
fprintf('Alignment model: 2D translation (tx, ty); Homography/DLT is not used.\n');

pairTransforms = cell(numPairs,1);
pairInlierMasks = cell(numPairs,1);

for pairIndex = 1:numPairs
    result = matchResults{pairIndex};
    pointsA = double(result.pointsA);
    pointsB = double(result.pointsB);
    nMatches = size(pointsA,1);

    fprintf('\nPair %d/%d: %s <-> %s | matches=%d\n', ...
        pairIndex,numPairs,result.imageA,result.imageB,nMatches);

    pairOutput = struct('imageA',result.imageA,'imageB',result.imageB, ...
        'numMatches',nMatches,'numInliers',0,'transform',[], ...
        'translation',[NaN,NaN], ...
        'inlierMask',false(nMatches,1),'status','Not processed');

    if nMatches < minInliers
        pairOutput.status = 'Insufficient matches';
        panoramaResults{pairIndex} = pairOutput;
        continue;
    end

    % Each correspondence votes for d_i = pointA_i - pointB_i.
    % A one-correspondence RANSAC sample defines a translation candidate.
    displacements = pointsA-pointsB;
    bestInlierMask = false(nMatches,1);
    bestInlierCount = 0;
    bestMedianError = Inf;
    iteration = 0;
    adaptiveLimit = ransacIterations;

    while iteration < adaptiveLimit
        iteration = iteration+1;
        sampleIndex = randi(nMatches);
        candidateTranslation = displacements(sampleIndex,:);
        errors = sqrt(sum((displacements-candidateTranslation).^2,2));
        inlierMask = isfinite(errors) & errors < ransacThreshold;
        inlierCount = nnz(inlierMask);

        if inlierCount > 0
            medianError = median(errors(inlierMask));
        else
            medianError = Inf;
        end

        if inlierCount > bestInlierCount || ...
           (inlierCount == bestInlierCount && medianError < bestMedianError)
            bestInlierCount = inlierCount;
            bestInlierMask = inlierMask;
            bestMedianError = medianError;

            inlierRatio = inlierCount/nMatches;
            missProbability = 1-inlierRatio; % RANSAC sample size = 1
            if missProbability > 0 && missProbability < 1
                needed = log(1-ransacConfidence)/log(missProbability);
                if isfinite(needed)
                    adaptiveLimit = min(adaptiveLimit, ...
                        max(iteration,ceil(needed)));
                end
            elseif missProbability == 0
                adaptiveLimit = iteration;
            end
        end
    end

    fprintf('  Translation RANSAC: %d iterations, %d/%d inliers\n', ...
        iteration,bestInlierCount,nMatches);

    pairOutput.numInliers = bestInlierCount;
    pairOutput.inlierMask = bestInlierMask;
    pairInlierMasks{pairIndex} = bestInlierMask;

    if bestInlierCount < minInliers
        pairOutput.status = 'Insufficient translation RANSAC inliers';
        panoramaResults{pairIndex} = pairOutput;
        continue;
    end

    % Re-estimate translation from the consensus set, then re-evaluate it.
    translation = mean(displacements(bestInlierMask,:),1);
    residuals = sqrt(sum((displacements-translation).^2,2));
    refinedMask = isfinite(residuals) & residuals < ransacThreshold;

    if nnz(refinedMask) >= minInliers
        translation = mean(displacements(refinedMask,:),1);
        residuals = sqrt(sum((displacements-translation).^2,2));
        refinedMask = isfinite(residuals) & residuals < ransacThreshold;
    end

    if nnz(refinedMask) < minInliers || any(~isfinite(translation))
        pairOutput.status = 'Translation refinement failed';
        panoramaResults{pairIndex} = pairOutput;
        continue;
    end

    % Homogeneous 2D translation mapping image B into image A.
    T_B_to_A = [1,0,translation(1); ...
                0,1,translation(2); ...
                0,0,1];

    pairTransforms{pairIndex} = T_B_to_A;
    pairOutput.transform = T_B_to_A;
    pairOutput.translation = translation;
    pairOutput.numInliers = nnz(refinedMask);
    pairOutput.inlierMask = refinedMask;
    pairOutput.status = '2D translation estimated';
    panoramaResults{pairIndex} = pairOutput;
    pairInlierMasks{pairIndex} = refinedMask;

    rmse = sqrt(mean(residuals(refinedMask).^2));
    fprintf('  Estimated tx = %.3f px, ty = %.3f px\n', ...
        translation(1),translation(2));
    fprintf('  Refined inliers = %d | translation RMSE = %.3f px\n', ...
        nnz(refinedMask),rmse);
end

% Accumulate adjacent translations into the first image coordinate frame.
% A failed adjacent pair stops panorama construction; no transform is guessed.
globalTransforms = cell(numImages,1);
globalTransforms{1} = eye(3);
validSequence = true;
for imageIndex = 2:numImages
    if isempty(pairTransforms{imageIndex-1})
        warning('Cannot form a complete panorama: pair %d failed.',imageIndex-1);
        validSequence = false;
        break;
    end
    globalTransforms{imageIndex} = ...
        globalTransforms{imageIndex-1}*pairTransforms{imageIndex-1};
end


%% 11.5 Save original adjacent-image pairs and pairwise stitched previews
% Each consecutive pair gets two outputs:
% (1) original images side by side;
% (2) cylindrical-projected, translated and distance-feathered pair panorama.
% The complete multi-image panorama remains a separate output.

pairPreviewFolder = fullfile(datasetFolder,'Pairwise_Results');
if ~exist(pairPreviewFolder,'dir'), mkdir(pairPreviewFolder); end
pairOriginalFiles = cell(numPairs,1);
pairStitchedFiles = cell(numPairs,1);

if validSequence
    fprintf('\nSaving original-pair and pairwise-stitch previews...\n');
    for pairIndex = 1:numPairs
        rawA = imread(fullfile(datasetFolder,files(pairIndex).name));
        rawB = imread(fullfile(datasetFolder,files(pairIndex+1).name));
        if strcmpi(datasetName,'ESTU')
            rawA=rot90(rawA,3); rawB=rot90(rawB,3);
        end
        rgbA=toRGBDouble(rawA); rgbB=toRGBDouble(rawB);
        clear rawA rawB;

        % Original two images, side by side.
        hA0=size(rgbA,1); wA0=size(rgbA,2);
        hB0=size(rgbB,1); wB0=size(rgbB,2);
        originalCanvas=zeros(max(hA0,hB0),wA0+wB0,3,'single');
        originalCanvas(1:hA0,1:wA0,:)=single(rgbA);
        originalCanvas(1:hB0,wA0+1:wA0+wB0,:)=single(rgbB);
        originalFile=sprintf('Pair_%02d_%02d_Originals.png',pairIndex,pairIndex+1);
        imwrite(im2uint8(min(max(originalCanvas,0),1)), ...
            fullfile(pairPreviewFolder,originalFile));
        pairOriginalFiles{pairIndex}=fullfile(pairPreviewFolder,originalFile);
        clear originalCanvas;

        % Pairwise cylindrical projection and translation alignment.
        [hA,wA,~]=size(rgbA); [hB,wB,~]=size(rgbB);
        fA=cylindricalFocalRatio*wA; fB=cylindricalFocalRatio*wB;
        cylA=cylindricalProjectRGB(single(rgbA),fA);
        cylB=cylindricalProjectRGB(single(rgbB),fB);
        maskA0=makeCylindricalValidMask(hA,wA,fA);
        maskB0=makeCylindricalValidMask(hB,wB,fB);
        t=pairTransforms{pairIndex}(1:2,3)';

        minX=min(0,floor(t(1))); minY=min(0,floor(t(2)));
        maxX=max(wA-1,ceil(t(1)+wB-1));
        maxY=max(hA-1,ceil(t(2)+hB-1));
        outW=maxX-minX+1; outH=maxY-minY+1;
        canvasA=zeros(outH,outW,3,'single');
        canvasB=zeros(outH,outW,3,'single');
        validA=false(outH,outW); validB=false(outH,outW);

        rowA=(1-minY):(hA-minY); colA=(1-minX):(wA-minX);
        canvasA(rowA,colA,:)=cylA; validA(rowA,colA)=maskA0;

        rowB=(floor(t(2))-minY+1):(floor(t(2))-minY+hB);
        colB=(floor(t(1))-minX+1):(floor(t(1))-minX+wB);
        [xx,yy]=meshgrid(double(colB)+minX-1,double(rowB)'+minY-1);
        sx=xx-t(1); sy=yy-t(2);
        inside=sx>=1 & sx<=wB & sy>=1 & sy<=hB;
        rr=max(1,min(hB,round(sy))); cc=max(1,min(wB,round(sx)));
        idx=sub2ind([hB,wB],rr,cc);
        validWarp=inside & maskB0(idx);
        warped=manualBilinearRGB(cylB,sx,sy,validWarp);
        canvasB(rowB,colB,:)=warped; validB(rowB,colB)=validWarp;

        % Distance-based feathering of the two aligned images.
        distA=bwdist(~validA); distB=bwdist(~validB);
        wa=single(distA); wb=single(distB);
        denom=wa+wb+eps('single'); wa=wa./denom; wb=wb./denom;
        onlyA=validA & ~validB; onlyB=validB & ~validA;
        overlap=validA & validB;
        pairPreview=zeros(outH,outW,3,'single');
        for ch=1:3
            a=canvasA(:,:,ch); b=canvasB(:,:,ch);
            z=zeros(outH,outW,'single');
            z(onlyA)=a(onlyA); z(onlyB)=b(onlyB);
            z(overlap)=a(overlap).*wa(overlap)+b(overlap).*wb(overlap);
            pairPreview(:,:,ch)=z;
        end
        unionMask=validA|validB;
        [vr,vc]=find(unionMask);
        if ~isempty(vr)
            pairPreview=pairPreview(min(vr):max(vr),min(vc):max(vc),:);
        end
        stitchedFile=sprintf('Pair_%02d_%02d_Stitched.png',pairIndex,pairIndex+1);
        imwrite(im2uint8(min(max(pairPreview,0),1)), ...
            fullfile(pairPreviewFolder,stitchedFile));
        pairStitchedFiles{pairIndex}=fullfile(pairPreviewFolder,stitchedFile);
        fprintf('  Saved pair %d-%d previews.\n',pairIndex,pairIndex+1);

        clear rgbA rgbB cylA cylB maskA0 maskB0 canvasA canvasB validA validB ...
            xx yy sx sy inside rr cc idx validWarp warped distA distB wa wb ...
            denom onlyA onlyB overlap pairPreview unionMask;
    end
else
    warning('Pairwise previews were skipped because at least one adjacent alignment failed.');
end


panoramaMask=false(0,0); panoMinX=NaN; panoMinY=NaN;
if validSequence
    % Traditional sequential panorama compositing.  The incoming images
    % are already cylindrical-projected and positioned by the global 2D
    % translations.  Overlap is blended with distance-based feathering;
    % no histogram-CDF correction, graph cut, or Laplacian pyramid is used.
    fprintf('\nStarting basic feathering panorama fusion...\n');
    panorama = [];
    panoramaMask = false(0,0);
    panoMinX = 0; panoMinY = 0;

    for imageIndex=1:numImages
        fprintf('  Fusion image %d/%d: %s\n',imageIndex,numImages,files(imageIndex).name);
        imagePath=fullfile(datasetFolder,files(imageIndex).name);
        rawImage=imread(imagePath);
        if strcmpi(datasetName,'ESTU'), rawImage=rot90(rawImage,3); end
        rgb=toRGBDouble(rawImage); clear rawImage;
        [ih,iw,~]=size(rgb);
        focal=cylindricalFocalRatio*iw;
        rgb=cylindricalProjectRGB(single(rgb),focal);

        t=globalTransforms{imageIndex}(1:2,3)';
        imgMinX=floor(t(1)); imgMinY=floor(t(2));
        imgMaxX=ceil(t(1)+iw-1); imgMaxY=ceil(t(2)+ih-1);

        if imageIndex==1
            panoMinX=imgMinX; panoMinY=imgMinY;
            panoMaxX=imgMaxX; panoMaxY=imgMaxY;
            panorama=rgb;
            panoramaMask=makeCylindricalValidMask(ih,iw,focal);
            clear rgb;
            continue;
        end

        oldH=size(panorama,1); oldW=size(panorama,2);
        oldMaxX=panoMinX+oldW-1; oldMaxY=panoMinY+oldH-1;
        unionMinX=min(panoMinX,imgMinX); unionMinY=min(panoMinY,imgMinY);
        unionMaxX=max(oldMaxX,imgMaxX); unionMaxY=max(oldMaxY,imgMaxY);
        unionW=unionMaxX-unionMinX+1; unionH=unionMaxY-unionMinY+1;

        canvasA=zeros(unionH,unionW,3,'single');
        maskA=false(unionH,unionW);
        rowA=(panoMinY-unionMinY+1):(panoMinY-unionMinY+oldH);
        colA=(panoMinX-unionMinX+1):(panoMinX-unionMinX+oldW);
        canvasA(rowA,colA,:)=panorama;
        maskA(rowA,colA)=panoramaMask;
        clear panorama panoramaMask;

        canvasB=zeros(unionH,unionW,3,'single');
        maskB=false(unionH,unionW);
        rowB=(imgMinY-unionMinY+1):(imgMinY-unionMinY+ih);
        colB=(imgMinX-unionMinX+1):(imgMinX-unionMinX+iw);
        [xLocal,yLocal]=meshgrid(double(colB)+unionMinX-1, ...
                                double(rowB)'+unionMinY-1);
        sx=xLocal-t(1); sy=yLocal-t(2);
        validSource=makeCylindricalValidMask(ih,iw,focal);
        srcRows=max(1,min(ih,round(sy)));
        srcCols=max(1,min(iw,round(sx)));
        insideSource=sx>=1 & sx<=iw & sy>=1 & sy<=ih;
        srcLinear=sub2ind([ih,iw],srcRows,srcCols);
        validB=insideSource & validSource(srcLinear);
        warpedB=manualBilinearRGB(rgb,sx,sy,validB);
        canvasB(rowB,colB,:)=warpedB;
        maskB(rowB,colB)=validB;
        clear rgb validSource validB warpedB xLocal yLocal sx sy srcRows srcCols srcLinear;

        overlap=maskA & maskB;
        if ~any(maskA(:))
            panorama=canvasB; panoramaMask=maskB;
        elseif ~any(maskB(:))
            panorama=canvasA; panoramaMask=maskA;
        else
            % Feather only where both images contribute.  Distance to each
            % image's valid-region boundary determines its blending weight.
            distA=bwdist(~maskA);
            distB=bwdist(~maskB);
            weightA=single(distA);
            weightB=single(distB);
            denom=weightA+weightB+eps('single');
            weightA=weightA./denom;
            weightB=weightB./denom;

            panorama=zeros(unionH,unionW,3,'single');
            onlyA=maskA & ~maskB;
            onlyB=maskB & ~maskA;
            overlap=maskA & maskB;
            for channel=1:3
                a=canvasA(:,:,channel);
                b=canvasB(:,:,channel);
                out=zeros(unionH,unionW,'single');
                out(onlyA)=a(onlyA);
                out(onlyB)=b(onlyB);
                out(overlap)=a(overlap).*weightA(overlap) + ...
                             b(overlap).*weightB(overlap);
                panorama(:,:,channel)=out;
            end
            panoramaMask=maskA | maskB;
            clear distA distB weightA weightB denom onlyA onlyB overlap;
        end

        panoMinX=unionMinX; panoMinY=unionMinY;
        clear canvasA canvasB maskA maskB;
    end

    % Crop invalid margins while preserving the global coordinate origin.
    [vr,vc]=find(panoramaMask);
    if ~isempty(vr)
        r1=min(vr); r2=max(vr); c1=min(vc); c2=max(vc);
        panorama=panorama(r1:r2,c1:c2,:);
        panoramaMask=panoramaMask(r1:r2,c1:c2);
        panoMinX=panoMinX+c1-1; panoMinY=panoMinY+r1-1;
    end

    panoramaFile=['SIFT_Cylindrical_TraditionalPanorama_' datasetName '.png'];
    if savePanoramas
        imwrite(im2uint8(min(max(panorama,0),1)),fullfile(datasetFolder,panoramaFile));
    end
    fprintf('Traditional cylindrical panorama saved: %s\n',panoramaFile);
else
    panoramaFile='';
    warning('Global panorama was not saved because at least one adjacent pair failed.');
end

%% 16. Summary and Save Results
fprintf('\n================ FINAL KEYPOINT SUMMARY ================\n');
for imageIndex=1:numImages
    fprintf('%s\n',files(imageIndex).name);
    for octave=1:numOctaves
        fprintf('  Octave %d: candidates=%d, localized=%d, oriented=%d\n', ...
            octave,keypointCounts(imageIndex,octave,1), ...
            keypointCounts(imageIndex,octave,2),keypointCounts(imageIndex,octave,3));
    end
end
if saveResults
    resultFile=['SIFT_Cylindrical_Traditional_' datasetName '.mat'];
    resultFile=fullfile(datasetFolder,resultFile);
    save(resultFile,'allKeypoints','allDescriptors','matchResults','panoramaResults', ...
        'keypointCounts','files','datasetName','numIntervals','numOctaves','sigma0', ...
        'contrastThreshold','edgeThreshold','ratioThreshold','ransacIterations', ...
        'ransacThreshold','minInliers','cylindricalFocalRatio','pairTransforms', ...
        'pairInlierMasks','globalTransforms','panoramaMask','panoMinX','panoMinY', ...
        'panoramaFile','pairOriginalFiles','pairStitchedFiles','-v7.3');
    fprintf('Results saved to: %s\n',resultFile);
end
fprintf('\nFinished. Cylindrical projection + SIFT + Lowe ratio matching + 2D translation RANSAC + distance-based feathering.\n');
fprintf('Input images: %d | Consecutive pairs: %d\n',numImages,numPairs);


function output=cylindricalProjectGray(input,f)
    [h,w]=size(input);
    [xp,yp]=meshgrid((1:w)-(w+1)/2,(1:h)-(h+1)/2);
    x=f*tan(xp/f);
    y=yp.*sqrt(x.^2+f^2)/f;
    xs=x+(w+1)/2;
    ys=y+(h+1)/2;
    output=manualBilinearGray(single(input),xs,ys);
end

function output=cylindricalProjectRGB(input,f)
    [h,w,~]=size(input);
    [xp,yp]=meshgrid((1:w)-(w+1)/2,(1:h)-(h+1)/2);
    x=f*tan(xp/f);
    y=yp.*sqrt(x.^2+f^2)/f;
    xs=x+(w+1)/2;
    ys=y+(h+1)/2;
    output=zeros(h,w,3,'single');
    for ch=1:3
        output(:,:,ch)=manualBilinearGray(single(input(:,:,ch)),xs,ys);
    end
end

function output=manualBilinearGray(input,x,y)
    [h,w]=size(input);
    output=zeros(size(x),'single');
    valid=isfinite(x)&isfinite(y)&x>=1&x<=w&y>=1&y<=h;
    if ~any(valid(:)), return; end
    xv=x(valid); yv=y(valid);
    x0=floor(xv); y0=floor(yv);
    x1=min(x0+1,w); y1=min(y0+1,h);
    a=single(xv-x0); b=single(yv-y0);
    idx00=sub2ind([h,w],y0,x0);
    idx10=sub2ind([h,w],y0,x1);
    idx01=sub2ind([h,w],y1,x0);
    idx11=sub2ind([h,w],y1,x1);
    v=(1-a).*(1-b).*input(idx00)+a.*(1-b).*input(idx10)+ ...
      (1-a).*b.*input(idx01)+a.*b.*input(idx11);
    output(valid)=v;
end

%% Local helper functions: cylindrical projection, normalized DLT, manual mapping


function output=manualBilinearRGB(input,x,y,validMask)
    [height,width,channels]=size(input); output=zeros(size(x,1),size(x,2),channels,'single');
    validMask=validMask&isfinite(x)&isfinite(y); x(~isfinite(x))=1; y(~isfinite(y))=1;
    xSafe=min(max(x,1),width); ySafe=min(max(y,1),height);
    x0=floor(xSafe); y0=floor(ySafe); x1=min(x0+1,width); y1=min(y0+1,height);
    a=xSafe-x0; b=ySafe-y0;
    i00=sub2ind([height,width],y0,x0); i10=sub2ind([height,width],y0,x1);
    i01=sub2ind([height,width],y1,x0); i11=sub2ind([height,width],y1,x1);
    for ch=1:channels
        plane=double(input(:,:,ch));
        z=(1-a).*(1-b).*plane(i00)+a.*(1-b).*plane(i10)+(1-a).*b.*plane(i01)+a.*b.*plane(i11);
        z(~validMask)=0; output(:,:,ch)=single(z);
    end
end

function H=estimateHomographyDLT(sourcePoints,destinationPoints)
    H=[]; if size(sourcePoints,1)<4||size(destinationPoints,1)~=size(sourcePoints,1), return; end
    [src,Tsrc]=normalizePoints2D(sourcePoints); [dst,Tdst]=normalizePoints2D(destinationPoints);
    n=size(src,1); A=zeros(2*n,9);
    for i=1:n
        x=src(i,1); y=src(i,2); u=dst(i,1); v=dst(i,2);
        A(2*i-1,:)=[-x,-y,-1,0,0,0,u*x,u*y,u];
        A(2*i,:)=[0,0,0,-x,-y,-1,v*x,v*y,v];
    end
    if rank(A)<8, return; end
    [~,~,V]=svd(A); Hn=reshape(V(:,end),3,3)'; H=inv(Tdst)*Hn*Tsrc;
    if abs(H(3,3))>eps, H=H/H(3,3); end
end
function [normalized,T]=normalizePoints2D(points)
    centroid=mean(points,1); shifted=points-centroid; md=mean(sqrt(sum(shifted.^2,2)));
    if md<eps, scale=1; else, scale=sqrt(2)/md; end
    T=[scale,0,-scale*centroid(1);0,scale,-scale*centroid(2);0,0,1];
    h=T*[points';ones(1,size(points,1))]; normalized=h(1:2,:)';
end
function projected=applyHomography(H,points)
    h=H*[points';ones(1,size(points,1))]; d=h(3,:); d(abs(d)<eps)=NaN;
    projected=[h(1,:)./d;h(2,:)./d]';
end
function rgb=toRGBDouble(image)
    if ndims(image)==2, image=repmat(image,1,1,3); elseif size(image,3)>3, image=image(:,:,1:3); end
    rgb=im2double(image);
end







function mask=makeCylindricalValidMask(h,w,f)
    [xp,yp]=meshgrid((1:w)-(w+1)/2,(1:h)-(h+1)/2);
    x=f*tan(xp/f); y=yp.*sqrt(x.^2+f^2)/f;
    xs=x+(w+1)/2; ys=y+(h+1)/2;
    mask=isfinite(xs)&isfinite(ys)&xs>=1&xs<=w&ys>=1&ys<=h;
end

function [Aout,Bout]=histogramExtremeColorCorrection(A,B,overlap)
% Overlap-only HSV CDF anchor correction. The paper's full method detects,
% suppresses and matches PDF extrema; this implementation uses its stated
% uniformly sampled CDF fallback anchors (10/30/50/70/90 percent) as a
% memory-conscious approximation when building a multi-image panorama.
    Aout=A; Bout=B;
    if nnz(overlap)<100, return; end
    hsvA=rgb2hsv(min(max(A,0),1)); hsvB=rgb2hsv(min(max(B,0),1));
    q=[0.10 0.30 0.50 0.70 0.90];
    for ch=1:3
        a=hsvA(:,:,ch); b=hsvB(:,:,ch);
        va=double(a(overlap)); vb=double(b(overlap));
        qa=localQuantile(va,q); qb=localQuantile(vb,q);
        if any(~isfinite(qa))||any(~isfinite(qb)), continue; end
        % Map B's sampled CDF levels toward the midpoint of matched anchors.
        target=(qa+qb)/2;
        [qbUnique,ia]=unique(qb,'stable'); targetUnique=target(ia);
        if numel(qbUnique)<2, continue; end
        corrected=interp1(qbUnique,targetUnique,double(b(:)),'linear','extrap');
        corrected=min(max(corrected,0),1);
        b2=reshape(single(corrected),size(b));
        hsvB(:,:,ch)=b2;
    end
    correctedB=single(hsv2rgb(min(max(hsvB,0),1)));
    % Alpha correction: strongest near the overlap center line and fades
    % toward the overlap boundary, avoiding abrupt gain changes outside it.
    distInside=bwdist(~overlap);
    alpha=single(distInside./max(max(distInside(:)),1));
    alpha(~overlap)=0;
    Bout=B.*repmat(1-alpha,1,1,3)+correctedB.*repmat(alpha,1,1,3);
    Bout=min(max(Bout,0),1);
end

function qv=localQuantile(v,q)
    v=sort(v(isfinite(v)));
    if isempty(v), qv=nan(size(q)); return; end
    n=numel(v); qv=zeros(size(q));
    for k=1:numel(q)
        pos=1+(n-1)*q(k); lo=floor(pos); hi=ceil(pos);
        qv(k)=v(lo)+(pos-lo)*(v(hi)-v(lo));
    end
end

function [labelA,info]=graphCutOverlapSeam(A,B,maskA,maskB,ds)
% Binary graph cut over the downsampled overlap, solved by custom Dinic.
% Source side selects A; sink side selects B. Smoothness is weighted by
% color disagreement so seams prefer visually similar neighboring pixels.
    overlap=maskA&maskB; [H,W]=size(overlap);
    labelA=false(H,W);
    [rr,cc]=find(overlap);
    if numel(rr)<2, info=struct('nodes',numel(rr),'cost',0); return; end
    r0=min(rr); r1=max(rr); c0=min(cc); c1=max(cc);
    oa=overlap(r0:r1,c0:c1); aa=A(r0:r1,c0:c1,:); bb=B(r0:r1,c0:c1,:);
    ma=maskA(r0:r1,c0:c1); mb=maskB(r0:r1,c0:c1);
    rs=1:ds:size(oa,1); cs=1:ds:size(oa,2);
    if rs(end)~=size(oa,1), rs=[rs size(oa,1)]; end
    if cs(end)~=size(oa,2), cs=[cs size(oa,2)]; end
    ov=oa(rs,cs); mA=ma(rs,cs); mB=mb(rs,cs);
    [nr,nc]=size(ov); nodeMap=zeros(nr,nc); nodeMap(ov)=1:nnz(ov); n=nnz(ov);
    if n<2, info=struct('nodes',n,'cost',0); return; end
    onlyA=mA&~mB; onlyB=mB&~mA;
    if ~any(onlyA(:)), onlyA(:,1)=ov(:,1); end
    if ~any(onlyB(:)), onlyB(:,end)=ov(:,end); end
    dA=bwdist(onlyA); dB=bwdist(onlyB);
    % Unary distance transform anchors the two ends of the overlap.
    costA=max(0,dA-dB); costB=max(0,dB-dA);
    diffMap=mean(abs(aa(rs,cs,:)-bb(rs,cs,:)),3);
    scale=max([costA(ov);costB(ov);1]); costA=costA/scale; costB=costB/scale;
    maxE=16*n+32; N=n+2; head=zeros(N,1); to=zeros(maxE,1); nxt=zeros(maxE,1); cap=zeros(maxE,1); ec=0;
    source=n+1; sink=n+2;
    for y=1:nr
        for x=1:nc
            id=nodeMap(y,x); if id==0, continue; end
            addEdge(source,id,costB(y,x)); addEdge(id,sink,costA(y,x));
            if x<nc && nodeMap(y,x+1)>0
                id2=nodeMap(y,x+1); w=1+4*0.5*(diffMap(y,x)+diffMap(y,x+1)); addUndirected(id,id2,w);
            end
            if y<nr && nodeMap(y+1,x)>0
                id2=nodeMap(y+1,x); w=1+4*0.5*(diffMap(y,x)+diffMap(y+1,x)); addUndirected(id,id2,w);
            end
        end
    end
    [flow,reach]=localDinic(head,to,nxt,cap,ec,source,sink);
    coarse=false(nr,nc); coarse(ov)=reach(nodeMap(ov));
    full=resizeNearestLocal(coarse,size(oa,1),size(oa,2));
    labelA(r0:r1,c0:c1)=full&oa;
    info=struct('nodes',n,'cost',flow);
    function addEdge(u,v,c)
        ec=ec+1; to(ec)=v; cap(ec)=max(0,c); nxt(ec)=head(u); head(u)=ec;
        ec=ec+1; to(ec)=u; cap(ec)=0; nxt(ec)=head(v); head(v)=ec;
    end
    function addUndirected(u,v,c)
        addEdge(u,v,c);
        addEdge(v,u,c);
    end
end

function [flow,reachable]=localDinic(head,to,nxt,cap,m,source,sink)
% Dinic max-flow with explicit edge-index validation.
% Every addEdge() call stores a forward/reverse residual pair consecutively.
    N=numel(head); tol=1e-9; flow=0;
    head=head(:); to=to(:); nxt=nxt(:); cap=cap(:);
    if m<0 || m>numel(to) || m>numel(nxt) || m>numel(cap)
        error('localDinic:InvalidEdgeCount','Invalid edge count m=%d.',m);
    end
    if source<1 || source>N || sink<1 || sink>N || source==sink
        error('localDinic:InvalidTerminal','Invalid source/sink node.');
    end
    if any(head<0 | head>m | head~=fix(head)) || ...
       any(nxt(1:m)<0 | nxt(1:m)>m | nxt(1:m)~=fix(nxt(1:m))) || ...
       any(to(1:m)<1 | to(1:m)>N | to(1:m)~=fix(to(1:m)))
        error('localDinic:InvalidGraphIndex','Graph contains an invalid adjacency index.');
    end
    level=zeros(N,1); current=zeros(N,1);
    while true
        level(:)=-1;
        queue=zeros(N,1); qh=1; qt=1;
        queue(1)=source; level(source)=0;
        while qh<=qt
            u=queue(qh); qh=qh+1; e=head(u);
            while e~=0
                v=to(e);
                if cap(e)>tol && level(v)<0
                    level(v)=level(u)+1;
                    qt=qt+1; queue(qt)=v;
                end
                e=nxt(e);
            end
        end
        if level(sink)<0, break; end
        current=head;
        while true
            pushed=dfs(source,Inf);
            if pushed<=tol, break; end
            flow=flow+pushed;
        end
    end
    reachable=level>=0;

    function pushed=dfs(u,f)
        if u==sink, pushed=f; return; end
        pushed=0;
        % Advance current(u) only after an edge cannot push more flow.
        while current(u)~=0
            e=current(u);
            if e<1 || e>m || e~=fix(e)
                error('localDinic:InvalidCurrentEdge', ...
                    'Invalid current edge index %g at node %d (m=%d).',e,u,m);
            end
            v=to(e);
            if cap(e)>tol && level(v)==level(u)+1
                delta=dfs(v,min(f,cap(e)));
                if delta>tol
                    cap(e)=cap(e)-delta;
                    if mod(e,2)==1, rev=e+1; else, rev=e-1; end
                    if rev<1 || rev>m
                        error('localDinic:InvalidReverseEdge','Invalid reverse edge for edge %d.',e);
                    end
                    cap(rev)=cap(rev)+delta;
                    pushed=delta;
                    return;
                end
            end
            current(u)=nxt(e);
        end
    end
end

function out=laplacianPyramidBlendManual(A,B,maskA,maskB,levels)
% Manual multiband blending with Gaussian pyramids of binary ownership masks.
    A=single(A); B=single(B); wa=single(maskA); wb=single(maskB);
    denom=wa+wb; wa=wa./max(denom,eps('single')); wb=wb./max(denom,eps('single'));
    [H,W,~]=size(A); levels=max(1,min(levels,1+floor(log2(max(1,min(H,W))))));
    wpa=gaussPyr(wa,levels); wpb=gaussPyr(wb,levels); out=zeros(H,W,3,'single');
    for ch=1:3
        ga=gaussPyr(A(:,:,ch),levels); gb=gaussPyr(B(:,:,ch),levels);
        la=cell(1,levels); lb=cell(1,levels);
        for k=1:levels-1
            la{k}=ga{k}-expandPyr(ga{k+1},size(ga{k},1),size(ga{k},2));
            lb{k}=gb{k}-expandPyr(gb{k+1},size(gb{k},1),size(gb{k},2));
        end
        la{levels}=ga{levels}; lb{levels}=gb{levels}; blended=cell(1,levels);
        for k=1:levels
            d=wpa{k}+wpb{k}; xa=wpa{k}./max(d,eps('single')); xb=wpb{k}./max(d,eps('single'));
            blended{k}=xa.*la{k}+xb.*lb{k};
        end
        rec=blended{levels};
        for k=levels-1:-1:1, rec=expandPyr(rec,size(blended{k},1),size(blended{k},2))+blended{k}; end
        out(:,:,ch)=rec;
    end
    out=min(max(out,0),1);
end

function p=gaussPyr(I,n)
    p=cell(1,n); p{1}=single(I);
    for k=2:n
        z=gaussBlurLocal(p{k-1},1.0); p{k}=z(1:2:end,1:2:end);
    end
end
function E=expandPyr(I,h,w)
    E=imresize(single(I),[h w],'bilinear'); E=gaussBlurLocal(E,0.8);
end
function B=gaussBlurLocal(A,sigma)
    rad=max(1,ceil(3*sigma)); x=-rad:rad; g=exp(-(x.^2)/(2*sigma^2)); g=g/sum(g);
    B=imfilter(single(A),double(g'*g),'replicate','same');
end
function out=resizeNearestLocal(I,h,w)
    yi=min(size(I,1),max(1,round(linspace(1,size(I,1),h))));
    xi=min(size(I,2),max(1,round(linspace(1,size(I,2),w)))); out=I(yi,xi);
end

function [sortedNames,idx]=naturalSortNames(names)
% Sort filenames by numeric portions instead of ordinary lexicographic order.
% Example: frame1, frame2, frame10 (not frame1, frame10, frame2).
    keys=cell(numel(names),1);
    for ii=1:numel(names)
        parts=regexp(lower(names{ii}),'\d+|\D+','match');
        key='';
        for jj=1:numel(parts)
            token=parts{jj};
            if ~isempty(regexp(token,'^\d+$','once'))
                value=str2double(token);
                key=[key,sprintf('%020.0f',value)]; %#ok<AGROW>
            else
                key=[key,token]; %#ok<AGROW>
            end
        end
        keys{ii}=key;
    end
    [~,idx]=sort(keys);
    sortedNames=names(idx);
end