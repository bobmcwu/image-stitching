clc;
clear;
close all;

%% 1. Dataset Selection and Image Loading

datasetName = 'NSH';            % Target dataset: ICE (2 images)
showDiagnostics = false;          % Do not save separate keypoint diagnostic figures
saveResults = true;
useCylindricalProjection = false;
cylindricalFocalRatio = 1.20;  % f = ratio * image width; tune with validation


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
[~,idx] = sort({files.name});
files = files(idx);
numImages = numel(files);

fprintf('Dataset: %s | Original input images: %d\n',datasetName,numImages);
fprintf('Generated SIFT_*.png files are excluded from the input list.\n');
fprintf('Diagnostics figures: %d\n',showDiagnostics);

%% 2. Planar Coordinate Preparation

% Cylindrical projection is disabled. All stages use the original planar
% image coordinates. Images are loaded one at a time to limit memory use.

%% 3. SIFT Parameters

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
    I = loadWorkingImage(imagePath,datasetName,useCylindricalProjection,cylindricalFocalRatio);

    if ndims(I)==3
        gray = im2single(rgb2gray(I));
    else
        gray = im2single(I);
    end
    clear I;

    [originalH,originalW] = size(gray);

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
        preview = loadWorkingImage(imagePath,datasetName,useCylindricalProjection,cylindricalFocalRatio);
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
    source = loadWorkingImage(imagePath,datasetName,useCylindricalProjection,cylindricalFocalRatio);
    if ndims(source)==3
        gray = im2single(rgb2gray(source));
    else
        gray = im2single(source);
    end
    clear source;
    [originalH,originalW] = size(gray);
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
saveMatchFigures = true;

numPairs = max(0,numImages-1);
matchResults = cell(numPairs,1);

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
    fprintf('  Ratio-test matches: %d\n',size(pairMatches,1));

    % Save a side-by-side correspondence visualization.
    if saveMatchFigures
        pathA = fullfile(datasetFolder,files(imageA).name);
        pathB = fullfile(datasetFolder,files(imageB).name);
        image1 = loadWorkingImage(pathA,datasetName,useCylindricalProjection,cylindricalFocalRatio);
        image2 = loadWorkingImage(pathB,datasetName,useCylindricalProjection,cylindricalFocalRatio);
        if ndims(image1)==2, image1 = repmat(image1,1,1,3); end
        if ndims(image2)==2, image2 = repmat(image2,1,1,3); end
        image1 = im2uint8(image1);
        image2 = im2uint8(image2);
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
        saveas(fig,fullfile(datasetFolder,figureFile));
        close(fig);
        clear image1 image2 canvas;
        fprintf('  Match visualization saved: %s\n',figureFile);
    end
end

%% 11-15. Fixed-seed RANSAC, Homography, CPW Warping, and Blending (planar inputs)
% CPW implementation based on Zhang & Liu (2014): global homography
% pre-alignment followed by content-preserving mesh optimization.
% This is a separate comparison method; APAP is not used in this file.
% Adds independent holdout validation and mesh distortion diagnostics.
% Adds detailed fitness and perspective rejection diagnostics to randomized local homography search.
% Graph Cut is disabled in this ESTU memory-safe version; distance-weight feathering is used.
% Multi-band blending remains a future stage.
% CPW smoothness rows use the full cross-coordinate terms from Eq. (6)-(7);
% an acceptance safeguard prevents feature RMSE degradation and folded cells.
% Fixed-seed reproduction of the kept panorama candidate 15.
% These are the exact seeds recorded for the candidate selected as KEEP.
% Re-running with the same input images and MATLAB environment reproduces
% the same random RANSAC sampling and CPW train/holdout split.
ransacSeed = 1563156678;
cpwSplitSeed = 1629014602;
fprintf('\n========== FIXED PANORAMA RESULT (KEPT CANDIDATE 15) ==========\n');
fprintf('Fixed seeds: RANSAC=%d, CPW split=%d\n', ...
    ransacSeed,cpwSplitSeed);

resultFile = sprintf('SIFT_Stages1to17_CPW_Planar_Global_%s_R%d_C%d.mat', ...
    datasetName,ransacSeed,cpwSplitSeed);

rng(ransacSeed,'twister'); % Set BEFORE the RANSAC loop, not only before CPW split
ransacIterations = 2000;
ransacThreshold = 3.0;
ransacConfidence = 0.99;
minInliers = 12;
cpwGridRows = 30;
cpwGridCols = 30;
cpwAlpha = 0.01;       % Global alignment regularization (paper default)
cpwBeta = 0.001;       % Similarity/smoothness regularization (paper default)
cpwFeatureRadius = 2.5; % Mesh-cell radii for activating global term
cpwHoldoutFraction = 0.20;  % Independent correspondences excluded from optimization
% cpwSplitSeed was freshly generated for this candidate above.
% Performance-safe CPW settings: skip expensive randomized local-H search.
% CPW itself remains enabled and performs the local non-projective correction.
cpwMaxTrainingFeatures = 1500; % deterministic cap per adjacent pair
cpwMaxHoldoutFeatures = 500;
% Graph Cut is disabled in this 16-GB-RAM version. CPW handles geometry;
% distance-weight feathering blends the overlap without a max-flow graph.

panoramaResults = cell(numPairs,1);
savePanoramas = true;

fprintf('\n================ STAGES 11-15: CPW PANORAMA GENERATION ================\n');
for pairIndex = 1:numPairs
    result = matchResults{pairIndex};
    fprintf('\nCPW panorama pair %d/%d: %s <-> %s\n',pairIndex,numPairs, ...
        result.imageA,result.imageB);
    pointsA = result.pointsA;
    pointsB = result.pointsB;
    nMatches = size(pointsA,1);
    pairOutput = struct('imageA',result.imageA,'imageB',result.imageB, ...
        'numMatches',nMatches,'numInliers',0,'homography',[], ...
        'inlierMask',false(nMatches,1),'panoramaFile','', ...
        'status','Not processed','cpwMesh',[]);

    %% Stage 11: RANSAC robust inlier selection
    if nMatches < 4
        warning('Pair %d has fewer than four matches; skipping.',pairIndex);
        pairOutput.status='Insufficient matches'; panoramaResults{pairIndex}=pairOutput; continue;
    end
    bestInlierMask=false(nMatches,1); bestInlierCount=0;
    iteration=0; adaptiveLimit=ransacIterations;
    while iteration<adaptiveLimit
        iteration=iteration+1;
        sample=randperm(nMatches,4);
        Hcandidate=estimateHomographyDLT(pointsB(sample,:),pointsA(sample,:));
        if isempty(Hcandidate) || any(~isfinite(Hcandidate(:))), continue; end
        projectedA=applyHomography(Hcandidate,pointsB);
        errors=sqrt(sum((projectedA-pointsA).^2,2));
        inlierMask=isfinite(errors) & errors<ransacThreshold;
        inlierCount=nnz(inlierMask);
        if inlierCount>bestInlierCount
            bestInlierCount=inlierCount; bestInlierMask=inlierMask;
            inlierRatio=inlierCount/nMatches;
            if inlierRatio>0
                missProbability=1-inlierRatio^4;
                if missProbability>0 && missProbability<1
                    needed=log(1-ransacConfidence)/log(missProbability);
                    if isfinite(needed), adaptiveLimit=min(adaptiveLimit,max(iteration,ceil(needed))); end
                elseif missProbability==0
                    adaptiveLimit=iteration;
                end
            end
        end
    end
    fprintf('  RANSAC: %d iterations, %d/%d inliers\n',iteration,bestInlierCount,nMatches);
    if bestInlierCount<minInliers
        warning('Pair %d has only %d RANSAC inliers; skipped.',pairIndex,bestInlierCount);
        pairOutput.numInliers=bestInlierCount; pairOutput.inlierMask=bestInlierMask;
        pairOutput.status='Insufficient RANSAC inliers'; panoramaResults{pairIndex}=pairOutput; continue;
    end

    %% Stage 12: Global homography from all RANSAC inliers
    H_B_to_A=estimateHomographyDLT(pointsB(bestInlierMask,:),pointsA(bestInlierMask,:));
    if isempty(H_B_to_A) || any(~isfinite(H_B_to_A(:))) || abs(H_B_to_A(3,3))<eps
        warning('Pair %d homography estimation failed.',pairIndex);
        pairOutput.status='Homography estimation failed'; panoramaResults{pairIndex}=pairOutput; continue;
    end
    H_B_to_A=H_B_to_A/H_B_to_A(3,3);
    pairOutput.homography=H_B_to_A;
    pairOutput.numInliers=nnz(bestInlierMask); pairOutput.inlierMask=bestInlierMask;
    fprintf('  Global homography estimated from %d inliers.\n',nnz(bestInlierMask));
    %% Stage 13: Load pair and create homography-prewarped CPW mesh
    imagePathA=fullfile(datasetFolder,files(pairIndex).name);
    imagePathB=fullfile(datasetFolder,files(pairIndex+1).name);
    imageA=loadWorkingImage(imagePathA,datasetName,useCylindricalProjection,cylindricalFocalRatio);
    imageB=loadWorkingImage(imagePathB,datasetName,useCylindricalProjection,cylindricalFocalRatio);
    imageA=toRGBDouble(imageA); imageB=toRGBDouble(imageB);
    [heightA,widthA,~]=size(imageA); [heightB,widthB,~]=size(imageB);

    % Use the robust global homography as CPW initialization. The former
    % randomizedLocalHomographySearch repeatedly refit a homography while
    % growing neighborhoods for up to 100 trials; this was the likely stall
    % immediately after the log's 'Global homography estimated' message.
    % Do not remove CPW: the mesh optimization below is the local warp stage.
    localMask=true(nnz(bestInlierMask),1);
    localSearchInfo=struct('accepted',false,'trials',0, ...
        'reason','Skipped for runtime; global RANSAC homography used as CPW initialization');
    pairOutput.localHomography=H_B_to_A;
    pairOutput.localSearch=localSearchInfo;
    fprintf('  Local-H search skipped; using global RANSAC homography for CPW.\n');

    allInlierA=pointsA(bestInlierMask,:); allInlierB=pointsB(bestInlierMask,:);
    inlierA=allInlierA; inlierB=allInlierB;
    fprintf('  CPW candidate feature constraints: %d\n',size(inlierB,1));
    [meshSourceX,meshSourceY]=meshgrid(linspace(1,widthB,cpwGridCols+1), ...
                                      linspace(1,heightB,cpwGridRows+1));
    meshSource=[meshSourceX(:),meshSourceY(:)];
    meshPrewarp=applyHomography(H_B_to_A,meshSource);
    if any(~isfinite(meshPrewarp(:)))
        warning('Pair %d produced invalid CPW prewarp mesh.',pairIndex);
        pairOutput.status='Invalid CPW prewarp'; panoramaResults{pairIndex}=pairOutput;
        clear imageA imageB; continue;
    end
    fprintf('  CPW mesh: %d x %d cells; optimizing %d vertices.\n', ...
        cpwGridRows,cpwGridCols,size(meshSource,1));
    % Independent 80/20 feature split. Holdout correspondences are never
    % included in the CPW least-squares system.
    rng(cpwSplitSeed + pairIndex,'twister');
    nInliers=size(inlierB,1);
    splitOrder=randperm(nInliers);
    nHoldout=min([max(1,round(cpwHoldoutFraction*nInliers)), ...
                  cpwMaxHoldoutFeatures, nInliers-4]);
    holdoutIdx=sort(splitOrder(1:nHoldout));
    remainingIdx=splitOrder(nHoldout+1:end);
    % Cap training constraints to bound sparse-system assembly time/memory.
    % Sampling is deterministic for reproducibility; all holdout points stay
    % independent and are never inserted into the optimization system.
    nTrain=min(numel(remainingIdx),cpwMaxTrainingFeatures);
    trainIdx=sort(remainingIdx(1:nTrain));
    trainB=inlierB(trainIdx,:); trainA=inlierA(trainIdx,:);
    holdoutB=inlierB(holdoutIdx,:); holdoutA=inlierA(holdoutIdx,:);
    fprintf('  CPW constraints: %d training (cap %d), %d holdout.\n', ...
        size(trainB,1),cpwMaxTrainingFeatures,size(holdoutB,1));

    cpwTimer=tic;
    fprintf('  CPW optimization started...\n');
    [meshOptimized,cpwInfo]=optimizeCPWMesh(meshSource,meshPrewarp, ...
        trainB,trainA,cpwGridRows,cpwGridCols,cpwAlpha,cpwBeta,cpwFeatureRadius);
    fprintf('  CPW optimization finished in %.1f seconds.\n',toc(cpwTimer));
    cpwInfo.numTrainingFeatures=numel(trainIdx);
    cpwInfo.numHoldoutFeatures=numel(holdoutIdx);
    cpwInfo.holdoutRMSEBefore=cpwFeatureRMSE(meshSource,meshPrewarp, ...
        holdoutB,holdoutA,cpwGridRows,cpwGridCols);
    cpwInfo.holdoutRMSEAfter=cpwFeatureRMSE(meshSource,meshOptimized, ...
        holdoutB,holdoutA,cpwGridRows,cpwGridCols);
    cpwInfo.meshQualityBefore=measureCPWMeshQuality(meshPrewarp,meshPrewarp,cpwGridRows,cpwGridCols);

    % Safeguard: CPW must not be accepted if it worsens feature alignment
    % or creates invalid/folded mesh cells. Try progressively smaller
    % updates from the homography prewarp; otherwise fall back to the
    % homography mesh rather than emitting a broken panorama.
    acceptedScale = 1;
    meshAccepted = false;
    for scaleTry = [1, 0.5, 0.25, 0.125, 0.0625, 0]
        candidateMesh = meshPrewarp + scaleTry*(meshOptimized-meshPrewarp);
        candidateRMSE = cpwFeatureRMSE(meshSource,candidateMesh,inlierB,inlierA, ...
            cpwGridRows,cpwGridCols);
        candidateValid = isValidCPWMesh(candidateMesh,cpwGridRows,cpwGridCols);
        if candidateValid && candidateRMSE <= cpwInfo.featureRMSEBefore + 1e-6
            meshOptimized = candidateMesh;
            cpwInfo.featureRMSEAfter = candidateRMSE;
            acceptedScale = scaleTry;
            meshAccepted = true;
            break;
        end
    end
    if ~meshAccepted
        warning('CPW optimization rejected for pair %d; using global homography mesh.',pairIndex);
        meshOptimized = meshPrewarp;
        cpwInfo.featureRMSEAfter = cpwInfo.featureRMSEBefore;
        acceptedScale = 0;
    end
    cpwInfo.acceptedUpdateScale = acceptedScale;
    cpwInfo.meshAccepted = meshAccepted;
    cpwInfo.holdoutRMSEAfter = cpwFeatureRMSE(meshSource,meshOptimized, ...
        holdoutB,holdoutA,cpwGridRows,cpwGridCols);
    cpwInfo.meshQualityAfter = measureCPWMeshQuality(meshPrewarp,meshOptimized, ...
        cpwGridRows,cpwGridCols);
    pairOutput.cpwMesh=struct('source',meshSource,'prewarp',meshPrewarp, ...
        'optimized',meshOptimized,'rows',cpwGridRows,'cols',cpwGridCols);
    pairOutput.cpwDiagnostics=cpwInfo;
    fprintf('  CPW energy: %.4g | feature RMSE before/after: %.3f / %.3f px\n', ...
        cpwInfo.totalEnergy,cpwInfo.featureRMSEBefore,cpwInfo.featureRMSEAfter);
    fprintf('  CPW global regularization alpha=%.4g, smoothness beta=%.4g.\n',cpwAlpha,cpwBeta);
    fprintf('  Train / holdout features: %d / %d\n', ...
        cpwInfo.numTrainingFeatures,cpwInfo.numHoldoutFeatures);
    fprintf('  Holdout RMSE before/after: %.3f / %.3f px\n', ...
        cpwInfo.holdoutRMSEBefore,cpwInfo.holdoutRMSEAfter);
    fprintf('  Cell area ratio min/median/max: %.3f / %.3f / %.3f\n', ...
        cpwInfo.meshQualityAfter.areaRatioMin, ...
        cpwInfo.meshQualityAfter.areaRatioMedian, ...
        cpwInfo.meshQualityAfter.areaRatioMax);
    fprintf('  Flipped cells: %d | edge ratio min/max: %.3f / %.3f\n', ...
        cpwInfo.meshQualityAfter.flippedCells, ...
        cpwInfo.meshQualityAfter.edgeScaleRatioMin, ...
        cpwInfo.meshQualityAfter.edgeScaleRatioMax);

    %% Stage 13B: Canvas bounds from optimized mesh and image A
    cornersA=[1,1;widthA,1;widthA,heightA;1,heightA];
    allBounds=[cornersA;meshOptimized];
    minX=floor(min(allBounds(:,1))); maxX=ceil(max(allBounds(:,1)));
    minY=floor(min(allBounds(:,2))); maxY=ceil(max(allBounds(:,2)));
    canvasW=maxX-minX+1; canvasH=maxY-minY+1;
    if canvasW<=0 || canvasH<=0 || canvasW*canvasH>1.5e8
        warning('Pair %d invalid/oversized CPW canvas (%d x %d).',pairIndex,canvasW,canvasH);
        pairOutput.status='Invalid CPW canvas'; panoramaResults{pairIndex}=pairOutput;
        clear imageA imageB; continue;
    end
    [xGrid,yGrid]=meshgrid(1:canvasW,1:canvasH);
    invT=[1,0,minX-1;0,1,minY-1;0,0,1];
    invA=invT; % canvas -> image A coordinates
    coordsA=invA*[xGrid(:)';yGrid(:)';ones(1,numel(xGrid))];
    xA=reshape(coordsA(1,:),canvasH,canvasW);
    yA=reshape(coordsA(2,:),canvasH,canvasW);
    maskA=isfinite(xA)&isfinite(yA)&xA>=1&xA<=widthA&yA>=1&yA<=heightA;
    warpedA=manualBilinearRGB(imageA,xA,yA,maskA);

    % Invert the optimized bilinear mesh by Newton iterations (manual inverse map).
    canvasX=xGrid+minX-1; canvasY=yGrid+minY-1;
    [xB,yB,maskB]=inverseMapCPW(canvasX,canvasY,meshSourceX,meshSourceY, ...
        meshOptimized,cpwGridRows,cpwGridCols,widthB,heightB,H_B_to_A);
    warpedB=manualBilinearRGB(imageB,xB,yB,maskB);
    unionMask=maskA|maskB; overlapMask=maskA&maskB;
    coveragePercent=100*nnz(unionMask)/numel(unionMask);
    overlapPercent=100*nnz(overlapMask)/numel(overlapMask);
    pairOutput.mappingDiagnostics=struct('coveragePercent',coveragePercent, ...
        'overlapPercent',overlapPercent,'validCanvasPixels',nnz(unionMask), ...
        'canvasPixels',numel(unionMask));
    fprintf('  Canvas coverage: %.2f%% | overlap: %.2f%% | uncovered: %.2f%%\n', ...
        coveragePercent,overlapPercent,100-coveragePercent);

    % Crop only completely empty outer margins; preserve internal holes.
    r1=1; c1=1;
    [validRows,validCols]=find(unionMask);
    if ~isempty(validRows)
        r1=min(validRows); r2=max(validRows); c1=min(validCols); c2=max(validCols);
        warpedA=warpedA(r1:r2,c1:c2,:); warpedB=warpedB(r1:r2,c1:c2,:);
        maskA=maskA(r1:r2,c1:c2); maskB=maskB(r1:r2,c1:c2);
        canvasH=size(maskA,1); canvasW=size(maskA,2);
        % Keep all masks in the same cropped canvas coordinate system.
        overlapMask=maskA & maskB;
        unionMask=maskA | maskB;
    end

    %% Stage 14: CPW overlap blending (distance-weight feathering; no Graph Cut)
    % Geometry is corrected by the optimized CPW mesh above. Feathering only
    % softens the seam; it is not expected to correct residual parallax.
    fprintf('  Distance-weight feathering on CPW overlap...\n');
    panorama=zeros(canvasH,canvasW,3,'single');
    onlyA=maskA & ~maskB; onlyB=maskB & ~maskA;
    overlapMask=maskA & maskB;
    panorama(repmat(onlyA,1,1,3))=warpedA(repmat(onlyA,1,1,3));
    panorama(repmat(onlyB,1,1,3))=warpedB(repmat(onlyB,1,1,3));
    if any(overlapMask(:))
        distanceA=bwdist(~maskA);
        distanceB=bwdist(~maskB);
        wa=single(distanceA).*single(maskA);
        wb=single(distanceB).*single(maskB);
        ws=wa+wb;
        validBlend=overlapMask & ws>0;
        for ch=1:3
            planeA=warpedA(:,:,ch);
            planeB=warpedB(:,:,ch);
            plane=panorama(:,:,ch);
            plane(validBlend)=(planeA(validBlend).*wa(validBlend) + ...
                planeB(validBlend).*wb(validBlend))./ws(validBlend);
            panorama(:,:,ch)=plane;
        end
    end
    fprintf('  CPW overlap feathering complete. Overlap pixels: %d\n',nnz(overlapMask));

    %% Stage 15: Save CPW panorama
    panoramaFile=sprintf('SIFT_CPW_Panorama_%02d_%02d_R%d_C%d.png', ...
        pairIndex,pairIndex+1,ransacSeed,cpwSplitSeed);
    if savePanoramas
        imwrite(im2uint8(min(max(panorama,0),1)),fullfile(datasetFolder,panoramaFile));
    end
    pairOutput.panoramaFile=panoramaFile; pairOutput.status='CPW panorama generated';
    panoramaResults{pairIndex}=pairOutput;
    fprintf('  CPW blending complete. Panorama saved: %s\n',panoramaFile);
    clear imageA imageB warpedA warpedB panorama maskA maskB distanceA distanceB ...
        weightA weightB weightSum xGrid yGrid canvasX canvasY xA yA xB yB;
end


%% 16. Global Planar Panorama using translation chaining + local CPW + seams
% Robust adjacent-pair translations establish global image positions.
% Each image receives only its own pairwise CPW residual once; local mesh
% corrections are not recursively composed through the entire sequence.
% The final panorama is built incrementally with content-aware seams.
% This avoids averaging all 12 views at every overlapping pixel, which can
% create ghosted cars/buildings when residual parallax or motion remains.
fprintf('\n================ STAGE 16: GLOBAL TRANSLATION + LOCAL CPW + SEAM BLENDING ================\n');

globalPanoramaFile = sprintf('SIFT_CPW_Planar_GlobalPanorama_%s_R%d_C%d.png', ...
    datasetName,ransacSeed,cpwSplitSeed);
globalTransforms = nan(3,3,numImages);
globalMeshResults = cell(numImages,1);
pairShifts = nan(numPairs,2);       % retained as pairwise diagnostics only
pairShiftCounts = zeros(numPairs,1);
pairOK = true(numPairs,1);
seamDiagnostics = cell(numImages,1);
seamFeatherRadius = 8;              % narrow transition; avoids broad ghost blending

% Every adjacent pair must have a valid optimized CPW mesh.
for pairIndex = 1:numPairs
    pr = panoramaResults{pairIndex};
    mr = matchResults{pairIndex};

    hasMesh = ~isempty(pr) && isfield(pr,'cpwMesh') && ...
        isstruct(pr.cpwMesh) && isfield(pr.cpwMesh,'source') && ...
        isfield(pr.cpwMesh,'optimized') && ...
        ~isempty(pr.cpwMesh.source) && ...
        size(pr.cpwMesh.source,1)==size(pr.cpwMesh.optimized,1);

    pairOK(pairIndex) = hasMesh && isfield(pr,'inlierMask') && ...
        numel(pr.inlierMask)==size(mr.pointsA,1) && nnz(pr.inlierMask)>=12;

    if ~pairOK(pairIndex)
        warning(['Pair %d has no usable CPW mesh. Global CPW panorama ' ...
                 'cannot be composed through this pair.'],pairIndex);
        continue;
    end

    inlier = logical(pr.inlierMask(:));
    displacement = double(mr.pointsA(inlier,:))-double(mr.pointsB(inlier,:));
    displacement = displacement(all(isfinite(displacement),2),:);
    if ~isempty(displacement)
        centerShift = median(displacement,1);
        residual = hypot(displacement(:,1)-centerShift(1), ...
                         displacement(:,2)-centerShift(2));
        medResidual = median(residual);
        madResidual = median(abs(residual-medResidual));
        robustLimit = medResidual + max(2.5,3*1.4826*madResidual);
        keep = residual<=robustLimit;
        if nnz(keep)>=12
            pairShifts(pairIndex,:) = median(displacement(keep,:),1);
            pairShiftCounts(pairIndex) = nnz(keep);
        end
    end

    fprintf(['Pair %02d-%02d: CPW mesh available | vertices=%d | ' ...
             'diagnostic shift=(%.2f, %.2f)\n'], ...
        pairIndex,pairIndex+1,size(pr.cpwMesh.source,1), ...
        pairShifts(pairIndex,1),pairShifts(pairIndex,2));
end

boundaryBalanceInfo = struct('enabled',false,'applied',false, ...
    'meanRightScale',1,'maxRightScale',1,'referenceTop',NaN,'referenceBottom',NaN);

if all(pairOK)
    meshRows = panoramaResults{1}.cpwMesh.rows;
    meshCols = panoramaResults{1}.cpwMesh.cols;

    firstImage = loadWorkingImage(fullfile(datasetFolder,files(1).name), ...
        datasetName,useCylindricalProjection,cylindricalFocalRatio);
    [firstH,firstW,~] = size(firstImage);
    [firstGX,firstGY] = meshgrid(linspace(1,firstW,meshCols+1), ...
                                 linspace(1,firstH,meshRows+1));
    globalMeshResults{1} = [firstGX(:),firstGY(:)];
    globalTransforms(:,:,1) = eye(3);
    clear firstImage;

    fprintf('\nBuilding global positions with translation chaining + one local CPW correction...\n');
    % For this planar-coordinate version, robust pairwise translations
    % provide the same global initialization used by the original program.
    % Instead of repeatedly warping image i through i-1 CPW meshes (which
    % accumulates local vertical/projective errors), accumulate only robust
    % pairwise translations. Apply the current pair's CPW residual once.
    globalOffset = [0,0];
    for imageIndex = 2:numImages
        pairIndex = imageIndex-1;
        currentPairMesh = panoramaResults{pairIndex}.cpwMesh;
        Vsrc = double(currentPairMesh.source);
        Vopt = double(currentPairMesh.optimized);
        pairShift = pairShifts(pairIndex,:);

        if any(~isfinite(pairShift))
            % Defensive fallback: estimate a robust shift from the inlier
            % correspondences if the trimmed diagnostic set was too small.
            pr = panoramaResults{pairIndex};
            mr = matchResults{pairIndex};
            inlier = logical(pr.inlierMask(:));
            d = double(mr.pointsA(inlier,:))-double(mr.pointsB(inlier,:));
            d = d(all(isfinite(d),2),:);
            if size(d,1)<4
                error('Pair %d has insufficient finite inlier shifts.',pairIndex);
            end
            pairShift = median(d,1);
            pairShifts(pairIndex,:) = pairShift;
            pairShiftCounts(pairIndex) = size(d,1);
        end

        globalOffset = globalOffset + pairShift;

        % CPW residual relative to the pair's robust translation. This
        % retains the local geometric correction learned for this image
        % pair, but does not recursively apply all earlier mesh residuals.
        localResidual = Vopt - (Vsrc + pairShift);
        currentVertices = Vsrc + globalOffset + localResidual;

        if any(~isfinite(currentVertices(:)))
            error('Non-finite globally positioned CPW mesh for image %d.',imageIndex);
        end
        globalMeshResults{imageIndex} = currentVertices;
        localResidualMagnitude = hypot(localResidual(:,1),localResidual(:,2));
        fprintf(['  Image %02d global offset=(%.2f, %.2f) | ' ...
                 'single-pair CPW residual mean/max=%.2f / %.2f px\n'], ...
            imageIndex,globalOffset(1),globalOffset(2), ...
            mean(localResidualMagnitude),max(localResidualMagnitude));
    end

    allGlobalVertices = vertcat(globalMeshResults{:});
    minGX = floor(min(allGlobalVertices(:,1)));
    maxGX = ceil(max(allGlobalVertices(:,1)));
    minGY = floor(min(allGlobalVertices(:,2)));
    maxGY = ceil(max(allGlobalVertices(:,2)));
    globalW = maxGX-minGX+1;
    globalH = maxGY-minGY+1;
    if globalW<=0 || globalH<=0 || ...
            double(globalW)*double(globalH)>1.5e8
        error('Global CPW canvas is invalid or too large (%d x %d).',globalW,globalH);
    end

    fprintf('\n===== GLOBAL CPW MESH BOUNDS =====\n');
    for imageIndex = 1:numImages
        V = globalMeshResults{imageIndex};
        fprintf('Image %02d: X=[%.1f, %.1f], Y=[%.1f, %.1f]\n', ...
            imageIndex,min(V(:,1)),max(V(:,1)), ...
            min(V(:,2)),max(V(:,2)));
    end
    fprintf('Global CPW canvas: %d x %d\n',globalW,globalH);

    % Incremental mosaic: do not average all 12 views. Each new image is
    % merged with the current mosaic using a seam selected from image content.
    globalPanorama = zeros(globalH,globalW,3,'single');
    covered = false(globalH,globalW);
    stripRows = 48;

    for imageIndex = 1:numImages
        fprintf('  Global CPW inverse-warp %d/%d: %s\n', ...
            imageIndex,numImages,files(imageIndex).name);
        im = toRGBDouble(loadWorkingImage( ...
            fullfile(datasetFolder,files(imageIndex).name), ...
            datasetName,useCylindricalProjection,cylindricalFocalRatio));
        [ih,iw,~] = size(im);
        Vsource = globalMeshResults{imageIndex};
        if imageIndex==1
            [meshSourceX,meshSourceY] = meshgrid( ...
                linspace(1,iw,meshCols+1),linspace(1,ih,meshRows+1));
            meshSource = [meshSourceX(:),meshSourceY(:)];
        else
            meshSource = double(panoramaResults{imageIndex-1}.cpwMesh.source);
            meshSourceX = reshape(meshSource(:,1),meshRows+1,meshCols+1);
            meshSourceY = reshape(meshSource(:,2),meshRows+1,meshCols+1);
        end

        sourceCorners = [1,1;iw,1;iw,ih;1,ih];
        if imageIndex==1
            mappedCorners = sourceCorners;
        else
            pairForInit = panoramaResults{imageIndex-1};
            mappedCorners = applyMeshForwardStable( ...
                sourceCorners,meshSource,Vsource,pairForInit.homography, ...
                meshRows,meshCols);
        end
        Hinitial = estimateHomographyDLT(sourceCorners,mappedCorners);
        if isempty(Hinitial) || any(~isfinite(Hinitial(:))) || ...
                abs(Hinitial(3,3))<eps
            error('Invalid inverse-map initialization for image %d.',imageIndex);
        end
        Hinitial = Hinitial/Hinitial(3,3);
        globalTransforms(:,:,imageIndex) = Hinitial; % inverse solver initialization only

        if useCylindricalProjection
            sourceMask = cylindricalValidMask(ih,iw,cylindricalFocalRatio);
        else
            sourceMask = true(ih,iw);
        end

        warpedFull = zeros(globalH,globalW,3,'single');
        validFull = false(globalH,globalW);
        for rowStart = 1:stripRows:globalH
            rowEnd = min(rowStart+stripRows-1,globalH);
            [xC,yC] = meshgrid(1:globalW,rowStart:rowEnd);
            xGlobal = xC+minGX-1;
            yGlobal = yC+minGY-1;
            [xSrc,ySrc,valid] = inverseMapCPW( ...
                xGlobal,yGlobal,meshSourceX,meshSourceY,Vsource, ...
                meshRows,meshCols,iw,ih,Hinitial);
            projectedValid = interp2(single(sourceMask),xSrc,ySrc,'nearest',0)>0.5;
            valid = valid & projectedValid & isfinite(xSrc) & isfinite(ySrc);
            warped = manualBilinearRGB(im,xSrc,ySrc,valid);
            rr = rowStart:rowEnd;
            warpedFull(rr,:,:) = warped;
            validFull(rr,:) = valid;
        end

        if imageIndex==1
            globalPanorama = warpedFull;
            covered = validFull;
            seamDiagnostics{imageIndex} = struct('overlapPixels',0, ...
                'seamPixels',0,'meanSeamCost',NaN,'orientation','reference');
        else
            [globalPanorama,covered,seamInfo] = seamBlendPairDP( ...
                globalPanorama,warpedFull,covered,validFull,seamFeatherRadius);
            seamDiagnostics{imageIndex} = seamInfo;
            fprintf(['    Seam blend: overlap=%d px | seam=%d px | ' ...
                     'mean seam cost=%.4f | direction=%s | blend=%s (%d levels)\n'], ...
                seamInfo.overlapPixels,seamInfo.seamPixels, ...
                seamInfo.meanSeamCost,seamInfo.direction,seamInfo.blendMethod,seamInfo.pyramidLevels);
        end
        clear im sourceMask warpedFull validFull warped;
    end

    [coveredRows,coveredCols] = find(covered);
    if ~isempty(coveredRows)
        rMin=min(coveredRows); rMax=max(coveredRows);
        cMin=min(coveredCols); cMax=max(coveredCols);
        globalPanorama=globalPanorama(rMin:rMax,cMin:cMax,:);
        covered=covered(rMin:rMax,cMin:cMax);
    end

    if savePanoramas
        imwrite(im2uint8(min(max(globalPanorama,0),1)), ...
            fullfile(datasetFolder,globalPanoramaFile));
    end
    fprintf('\nGlobal CPW panorama saved: %s\n',globalPanoramaFile);
    fprintf('Images combined: %d | Canvas: %d x %d | Coverage: %.2f%%\n', ...
        numImages,size(globalPanorama,2),size(globalPanorama,1), ...
        100*nnz(covered)/numel(covered));
else
    warning(['Global CPW panorama was not generated because at least one ' ...
             'adjacent pair has no valid optimized CPW mesh.']);
    globalPanoramaFile = '';
end

%% 17. Summary and Save Results
fprintf('\n================ FINAL KEYPOINT SUMMARY ================\n');
for imageIndex=1:numImages
    fprintf('%s\n',files(imageIndex).name);
    for octave=1:numOctaves
        fprintf('  Octave %d: candidates=%d, localized=%d, oriented=%d\n', ...
            octave,keypointCounts(imageIndex,octave,1),keypointCounts(imageIndex,octave,2), ...
            keypointCounts(imageIndex,octave,3));
    end
end
if saveResults
    save(resultFile,'allKeypoints','allDescriptors','matchResults','panoramaResults', ...
        'keypointCounts','files','datasetName','numIntervals','numOctaves','sigma0', ...
        'contrastThreshold','edgeThreshold','ratioThreshold','ransacSeed','ransacIterations', ...
        'ransacThreshold','minInliers','cpwGridRows','cpwGridCols','cpwAlpha', ...
        'cpwBeta','cpwFeatureRadius','cpwHoldoutFraction','cpwSplitSeed', ...
        'cpwMaxTrainingFeatures','cpwMaxHoldoutFeatures', ...
        'globalPanoramaFile','globalTransforms','globalMeshResults','pairShifts','pairShiftCounts','seamDiagnostics', ...
        'useCylindricalProjection','cylindricalFocalRatio','-v7.3');
    fprintf('Results saved to: %s\n',resultFile);
end
fprintf('\nStages 1-17 finished. Planar coordinates enabled; cylindrical projection: %d.\n', ...
    useCylindricalProjection);
fprintf('Input image count: %d | Consecutive pairs attempted: %d\n',numImages,numPairs);
fprintf('Pairwise diagnostic panoramas: %d | Global panorama: %s\n',numPairs,globalPanoramaFile);

% No figure window is opened. The panorama and result files are saved
% directly in the selected dataset folder for manual inspection.
if ~isempty(globalPanoramaFile) && isfile(fullfile(datasetFolder,globalPanoramaFile))
    fprintf('\nFixed-seed panorama generated and saved: %s\n',globalPanoramaFile);
    fprintf('RANSAC seed=%d | CPW split seed=%d\n',ransacSeed,cpwSplitSeed);
    fprintf('Open the saved image from the dataset folder to inspect it.\n');
else
    warning('未產生有效的全景圖，請檢查前面的 RANSAC / CPW 訊息。');
end

%% Local helper functions: normalized DLT, CPW sparse optimization, manual mapping


function [out,outMask,info]=seamBlendPairDP(A,B,maskA,maskB,featherRadius)
% Content-aware seam + seam-guided Laplacian-pyramid blending.
% DP selects a low-disagreement path in the overlap. The path creates a
% source-selection mask; a Gaussian pyramid of that mask blends Laplacian
% image bands at multiple scales. Non-overlap pixels are copied unchanged.
% featherRadius is retained for call compatibility and controls the minimum
% full-resolution transition width used before pyramid construction.
    A=single(A); B=single(B);
    maskA=logical(maskA); maskB=logical(maskB);
    out=A;
    outMask=maskA|maskB;
    onlyB=maskB&~maskA;
    for ch=1:3
        plane=out(:,:,ch); src=B(:,:,ch);
        plane(onlyB)=src(onlyB); out(:,:,ch)=plane;
    end
    overlap=maskA&maskB;
    info=struct('overlapPixels',nnz(overlap),'seamPixels',0, ...
        'meanSeamCost',NaN,'direction','none','pathX',[],'pathY',[], ...
        'blendMethod','none','pyramidLevels',0);
    if nnz(overlap)<20
        return;
    end

    [rows,cols]=find(overlap);
    r0=min(rows); r1=max(rows); c0=min(cols); c1=max(cols);
    ov=overlap(r0:r1,c0:c1);
    Ac=A(r0:r1,c0:c1,:); Bc=B(r0:r1,c0:c1,:);
    grayA=0.2989*Ac(:,:,1)+0.5870*Ac(:,:,2)+0.1140*Ac(:,:,3);
    grayB=0.2989*Bc(:,:,1)+0.5870*Bc(:,:,2)+0.1140*Bc(:,:,3);
    colorCost=mean(abs(Ac-Bc),3);
    kx=single([-1 0 1;-2 0 2;-1 0 1]/8);
    ky=kx';
    ax=conv2(grayA,kx,'same'); ay=conv2(grayA,ky,'same');
    bx=conv2(grayB,kx,'same'); by=conv2(grayB,ky,'same');
    gradCost=abs(hypot(ax,ay)-hypot(bx,by));
    cost=single(colorCost+0.5*gradCost);
    finiteCost=cost(ov & isfinite(cost));
    if isempty(finiteCost), return; end
    costScale=max(median(finiteCost),1e-3);
    cost=cost/costScale;
    cost(~ov)=1e5;

    % Infer the horizontal order of the incoming image relative to mosaic.
    onlyAfull=maskA&~maskB; onlyBfull=maskB&~maskA;
    [~,ca]=find(onlyAfull); [~,cb]=find(onlyBfull);
    if isempty(ca)||isempty(cb)
        [~,ca]=find(maskA); [~,cb]=find(maskB);
    end
    bIsRight=mean(cb)>=mean(ca);
    if bIsRight, info.direction='B-right'; else, info.direction='B-left'; end

    activeRows=find(any(ov,2));
    if numel(activeRows)<2
        % Tiny/fragmented overlap: use distance confidence as a safe fallback.
        distA=bwdist(~maskA(r0:r1,c0:c1));
        distB=bwdist(~maskB(r0:r1,c0:c1));
        chooseB=ov & distB>distA;
        localOut=Ac;
        for ch=1:3
            plane=localOut(:,:,ch); src=Bc(:,:,ch);
            plane(chooseB)=src(chooseB); localOut(:,:,ch)=plane;
        end
        out(r0:r1,c0:c1,:)=localOut;
        info.blendMethod='distance fallback';
        return;
    end

    % Dynamic-programming vertical seam, constrained to the overlap cost map.
    [nr,nc]=size(ov);
    nActive=numel(activeRows);
    dp=inf(nActive,nc,'single');
    back=zeros(nActive,nc,'int8');
    firstRow=activeRows(1);
    dp(1,:)=cost(firstRow,:);
    for t=2:nActive
        rr=activeRows(t);
        prev=dp(t-1,:);
        fromLeft=[inf,prev(1:end-1)];
        fromSame=prev;
        fromRight=[prev(2:end),inf];
        [best,which]=min([fromLeft;fromSame;fromRight],[],1);
        dp(t,:)=cost(rr,:)+best;
        back(t,:)=int8(which-2);
    end
    [~,colPath]=min(dp(end,:));
    path=zeros(nActive,1);
    path(end)=colPath;
    for t=nActive:-1:2
        path(t-1)=path(t)+double(back(t,path(t)));
        path(t-1)=min(max(path(t-1),1),nc);
    end
    for t=1:nActive
        rr=activeRows(t);
        validCols=find(ov(rr,:));
        [~,q]=min(abs(validCols-path(t)));
        path(t)=validCols(q);
    end

    % Construct a hard seam-selection mask (0=A, 1=B) inside the overlap.
    % The mask is softened by Gaussian pyramids, not by a narrow linear ramp.
    seamAlpha=zeros(nr,nc,'single');
    for t=1:nActive
        rr=activeRows(t);
        if bIsRight
            seamAlpha(rr,path(t)+1:end)=1;
        else
            seamAlpha(rr,1:max(path(t)-1,0))=1;
        end
    end
    % Fill rows with no overlap by nearest valid seam row to avoid mask gaps.
    allRows=(1:nr)';
    seamForRow=interp1(activeRows,double(path),allRows,'nearest','extrap');
    for rr=1:nr
        validCols=find(ov(rr,:));
        if isempty(validCols), continue; end
        if bIsRight
            seamAlpha(rr,validCols(validCols>seamForRow(rr)))=1;
        else
            seamAlpha(rr,validCols(validCols<seamForRow(rr)))=1;
        end
    end
    seamAlpha(~ov)=0;

    % Use a local overlap crop and a modest number of pyramid levels to
    % reduce visible vertical seams without averaging the whole panorama.
    blendMask=seamAlpha;
    levels=4;
    minDim=min(size(ov));
    while levels>1 && minDim/(2^(levels-1))<24
        levels=levels-1;
    end
    blended=laplacianPyramidBlendRGB(Ac,Bc,blendMask,levels);

    % Only replace pixels where both sources are valid. Keep exclusive
    % regions as exact source pixels to avoid black/invalid-edge leakage.
    localOut=Ac;
    for ch=1:3
        plane=localOut(:,:,ch); blendPlane=blended(:,:,ch);
        plane(ov)=blendPlane(ov);
        src=Bc(:,:,ch); onlyBLocal=maskB(r0:r1,c0:c1)&~maskA(r0:r1,c0:c1);
        plane(onlyBLocal)=src(onlyBLocal);
        localOut(:,:,ch)=plane;
    end
    out(r0:r1,c0:c1,:)=localOut;

    pathCosts=zeros(nActive,1,'single');
    for t=1:nActive
        pathCosts(t)=cost(activeRows(t),path(t));
    end
    info.seamPixels=nActive;
    info.meanSeamCost=mean(pathCosts(isfinite(pathCosts)));
    info.pathX=double(path(:))+c0-1;
    info.pathY=double(activeRows(:))+r0-1;
    info.blendMethod='seam-guided Laplacian pyramid';
    info.pyramidLevels=levels;
end


function blended=laplacianPyramidBlendRGB(A,B,alphaB,numLevels)
% Multiband blending using Gaussian pyramids of the seam mask and Laplacian
% pyramids of the two RGB images. Inputs are single precision in [0,1].
    A=single(A); B=single(B); alphaB=single(alphaB);
    alphaB=min(max(alphaB,0),1);
    numLevels=max(1,round(numLevels));
    ga=cell(numLevels,1); gb=cell(numLevels,1); gm=cell(numLevels,1);
    la=cell(numLevels,1); lb=cell(numLevels,1);
    ga{1}=A; gb{1}=B; gm{1}=alphaB;
    for level=2:numLevels
        ga{level}=pyrDownGaussianRGB(ga{level-1});
        gb{level}=pyrDownGaussianRGB(gb{level-1});
        gm{level}=pyrDownGaussianMask(gm{level-1});
    end
    for level=1:numLevels-1
        upA=imresize(ga{level+1},[size(ga{level},1),size(ga{level},2)],'bilinear');
        upB=imresize(gb{level+1},[size(gb{level},1),size(gb{level},2)],'bilinear');
        la{level}=ga{level}-upA;
        lb{level}=gb{level}-upB;
    end
    la{numLevels}=ga{numLevels};
    lb{numLevels}=gb{numLevels};
    blended=zeros(size(A),'single');
    for level=numLevels:-1:1
        mask=gm{level};
        if level==numLevels
            current=(1-mask).*la{level}+mask.*lb{level};
        else
            current=imresize(blended,[size(la{level},1),size(la{level},2)],'bilinear') + ...
                (1-mask).*la{level}+mask.*lb{level};
        end
        blended=current;
    end
    blended=min(max(blended,0),1);
end


function out=pyrDownGaussianRGB(in)
% Separable 5-tap Gaussian prefilter followed by 2x subsampling.
    g=single([1 4 6 4 1]/16);
    out=zeros(ceil(size(in,1)/2),ceil(size(in,2)/2),size(in,3),'single');
    for ch=1:size(in,3)
        temp=conv2(in(:,:,ch),g,'same');
        temp=conv2(temp,g','same');
        out(:,:,ch)=temp(1:2:end,1:2:end);
    end
end


function out=pyrDownGaussianMask(in)
% Gaussian reduction for the scalar seam mask.
    g=single([1 4 6 4 1]/16);
    temp=conv2(single(in),g,'same');
    temp=conv2(temp,g','same');
    out=temp(1:2:end,1:2:end);
    out=min(max(out,0),1);
end

function [edgeDiff,confidence,labelFull,info]=graphCutSeamBlend(A,B,maskA,maskB,featA,featB, ...
    meshSource,meshOptimized,nRows,nCols,minX,minY,cropR,cropC,ds,smoothness,edgeWeight,featureSigma)
% Coarse-grid binary graph cut. Unary terms select the locally more reliable
% source; pairwise terms penalize seams crossing strong cross-image edge
% disagreement. Feature confidence is derived from matched SIFT locations.
    grayA=rgbToGrayManual(A); grayB=rgbToGrayManual(B);
    edgeA=manualCannySoft(grayA);
    edgeB=manualCannySoft(grayB);
    % Low-pass the edge maps before differencing to tolerate small alignment errors.
    edgeA=gaussianBlurManual(edgeA,2.0);
    edgeB=gaussianBlurManual(edgeB,2.0);
    edgeDiff=abs(edgeA-edgeB);
    colorDiff=mean(abs(single(A)-single(B)),3);
    overlap=maskA&maskB;
    edgeDiff(~overlap)=0; colorDiff(~overlap)=0;

    [H,W]=size(maskA);
    rr=1:ds:H; cc=1:ds:W;
    if rr(end)~=H, rr=[rr H]; end
    if cc(end)~=W, cc=[cc W]; end
    mA=maskA(rr,cc); mB=maskB(rr,cc); ov=mA&mB;
    e=double(edgeDiff(rr,cc)); cd=double(colorDiff(rr,cc));
    [nr,nc]=size(ov);
    nodeMap=zeros(nr,nc);
    nodeMap(ov)=1:nnz(ov);
    n=nnz(ov);
    labelCoarse=false(nr,nc);
    if n<2
        labelFull=labelCoarse;
        confidence=zeros(H,W,'single');
        info=struct('numNodes',n,'numOverlapNodes',n,'cutCost',NaN, ...
            'meanEdgeDifference',0,'meanFeatureConfidence',0,'solver','none');
        return;
    end

    % Rasterize matched feature locations on the downsampled panorama grid.
    featureSeeds=false(nr,nc);
    if ~isempty(featA)
        xa=featA(:,1)-minX+1-cropC+1;
        ya=featA(:,2)-minY+1-cropR+1;
        [featureSeeds]=markFeatureSeeds(featureSeeds,xa,ya,rr,cc);
    end
    if ~isempty(featB)
        mappedB=applyMeshForward(featB,meshSource,meshOptimized,nRows,nCols);
        xb=mappedB(:,1)-minX+1-cropC+1;
        yb=mappedB(:,2)-minY+1-cropR+1;
        featureSeeds=markFeatureSeeds(featureSeeds,xb,yb,rr,cc);
    end
    % Confidence decays with distance to a matched feature.
    distFeature=bwdist(featureSeeds);
    confCoarse=exp(-(distFeature*ds).^2/(2*featureSigma^2));
    confCoarse(~ov)=0;
    confidence=zeros(H,W,'single');
    confidence(:,:)=resizeBilinearManual(single(confCoarse),H,W);

    % Unary costs: prefer the source with lower local edge/color disagreement;
    % confidence reduces the penalty for small residual differences near SIFT.
    % Unary source preference is based on proximity to each image's exclusive
    % support. This anchors opposite sides of the overlap to opposite labels.
    onlyAcoarse=maskA(rr,cc)&~maskB(rr,cc);
    onlyBcoarse=maskB(rr,cc)&~maskA(rr,cc);
    if ~any(onlyAcoarse(:)) || ~any(onlyBcoarse(:))
        % Degenerate cropped geometry: use opposing image-coordinate anchors.
        [xx,yy]=meshgrid(1:nc,1:nr);
        onlyAcoarse=false(nr,nc); onlyBcoarse=false(nr,nc);
        onlyAcoarse(:,1)=ov(:,1); onlyBcoarse(:,end)=ov(:,end);
    end
    dA=bwdist(onlyAcoarse); dB=bwdist(onlyBcoarse);
    dataA=max(0,dA-dB);  % cost for assigning label A
    dataB=max(0,dB-dA);  % cost for assigning label B
    dataA=dataA.*(1-0.25*confCoarse);
    dataB=dataB.*(1-0.25*confCoarse);
    scale=max([dataA(ov);dataB(ov);1]);
    dataA=dataA/scale; dataB=dataB/scale;

    % Construct a 4-connected s-t graph over overlap pixels.
    maxDirected=16*n+32;
    head=zeros(n+2,1); to=zeros(maxDirected,1); nxt=zeros(maxDirected,1);
    cap=zeros(maxDirected,1); edgeCount=0;
    source=n+1; sink=n+2;
    for i=1:nr
        for j=1:nc
            id=nodeMap(i,j); if id==0, continue; end
            % source->node cut cost is dataB; node->sink is dataA.
            addResidualEdge(source,id,dataB(i,j));
            addResidualEdge(id,sink,dataA(i,j));
            if j<nc && nodeMap(i,j+1)>0
                id2=nodeMap(i,j+1);
                w=smoothness+edgeWeight*0.5*(e(i,j)+e(i,j+1))*(1-0.5*0.5*(confCoarse(i,j)+confCoarse(i,j+1)));
                addUndirectedEdge(id,id2,w);
            end
            if i<nr && nodeMap(i+1,j)>0
                id2=nodeMap(i+1,j);
                w=smoothness+edgeWeight*0.5*(e(i,j)+e(i+1,j))*(1-0.5*0.5*(confCoarse(i,j)+confCoarse(i+1,j)));
                addUndirectedEdge(id,id2,w);
            end
        end
    end
    [maxflow,reachable]=dinicMaxflow(head,to,nxt,cap,edgeCount,source,sink);
    labelCoarse(ov)=reachable(nodeMap(ov)); % source side selects image A
    labelFull=resizeNearestManual(labelCoarse,H,W);
    labelFull=labelFull & overlap;
    info=struct('numNodes',n,'numOverlapNodes',n,'cutCost',maxflow, ...
        'meanEdgeDifference',mean(e(ov)), ...
        'meanFeatureConfidence',mean(confCoarse(ov)), ...
        'solver','custom Dinic max-flow on coarse 4-neighbor grid', ...
        'downsample',ds,'featureSeedCount',nnz(featureSeeds));

    function addResidualEdge(u,v,c)
        edgeCount=edgeCount+1; to(edgeCount)=v; cap(edgeCount)=max(0,c);
        nxt(edgeCount)=head(u); head(u)=edgeCount;
        edgeCount=edgeCount+1; to(edgeCount)=u; cap(edgeCount)=0;
        nxt(edgeCount)=head(v); head(v)=edgeCount;
    end
    function addUndirectedEdge(u,v,c)
        addResidualEdge(u,v,c);
        addResidualEdge(v,u,c);
    end
end

function seeds=markFeatureSeeds(seeds,x,y,rr,cc)
    for k=1:numel(x)
        [~,j]=min(abs(cc-x(k))); [~,i]=min(abs(rr-y(k)));
        if isfinite(x(k))&&isfinite(y(k))&&x(k)>=1&&y(k)>=1&&x(k)<=cc(end)&&y(k)<=rr(end)
            seeds(i,j)=true;
        end
    end
end


function E=manualCannySoft(I)
% Manual Canny-style edge extraction: smoothing, Sobel, NMS, thresholds,
% and hysteresis. NMS is vectorized to avoid per-pixel MATLAB loops.
    I=gaussianBlurManual(single(I),1.0);
    [gx,gy]=sobelGradientManual(I);
    mag=hypot(gx,gy);
    ang=mod(atan2(gy,gx)*180/pi,180);
    left=circshift(mag,[0 1]); right=circshift(mag,[0 -1]);
    up=circshift(mag,[-1 0]); down=circshift(mag,[1 0]);
    ur=circshift(mag,[-1 -1]); dl=circshift(mag,[1 1]);
    ul=circshift(mag,[-1 1]); dr=circshift(mag,[1 -1]);
    h=(ang<22.5)|(ang>=157.5);
    d1=(ang>=22.5)&(ang<67.5);
    v=(ang>=67.5)&(ang<112.5);
    d2=(ang>=112.5)&(ang<157.5);
    nms=zeros(size(mag),'single');
    keep=h & mag>=left & mag>=right;
    nms(keep)=mag(keep);
    keep=d1 & mag>=ur & mag>=dl;
    nms(keep)=mag(keep);
    keep=v & mag>=up & mag>=down;
    nms(keep)=mag(keep);
    keep=d2 & mag>=ul & mag>=dr;
    nms(keep)=mag(keep);
    nms([1 end],:)=0; nms(:,[1 end])=0;
    peak=max(nms(:));
    if peak<=eps, E=zeros(size(I),'single'); return; end
    strong=nms>=0.20*peak;
    weak=nms>=0.08*peak & ~strong;
    E=strong;
    changed=true; iterations=0;
    while changed && iterations<20
        iterations=iterations+1;
        grown=conv2(single(E),ones(3,'single'),'same')>0;
        add=weak&grown;
        changed=any(add(:));
        E=E|add;
        weak=weak&~add;
    end
    E=single(E);
end

function B=gaussianBlurManual(A,sigma)
    radius=max(1,ceil(3*sigma));
    x=-radius:radius;
    g=exp(-(x.^2)/(2*sigma^2)); g=g/sum(g);
    B=conv2(conv2(single(A),g,'same'),g','same');
end

function B=resizeNearestManual(A,outH,outW)
    [inH,inW]=size(A);
    yi=round(linspace(1,inH,outH));
    xi=round(linspace(1,inW,outW));
    B=A(yi,xi);
end

function B=resizeBilinearManual(A,outH,outW)
    [inH,inW]=size(A);
    B=zeros(outH,outW,'single');
    for y=1:outH
        sy=1+(y-1)*(inH-1)/max(outH-1,1);
        y0=floor(sy); y1=min(y0+1,inH); fy=sy-y0;
        for x=1:outW
            sx=1+(x-1)*(inW-1)/max(outW-1,1);
            x0=floor(sx); x1=min(x0+1,inW); fx=sx-x0;
            B(y,x)=single((1-fy)*(1-fx)*A(y0,x0)+ ...
                (1-fy)*fx*A(y0,x1)+fy*(1-fx)*A(y1,x0)+fy*fx*A(y1,x1));
        end
    end
end

function G=rgbToGrayManual(I)
    G=single(0.2989*I(:,:,1)+0.5870*I(:,:,2)+0.1140*I(:,:,3));
end

function [gx,gy]=sobelGradientManual(I)
    Kx=[-1 0 1;-2 0 2;-1 0 1]/8;
    Ky=Kx';
    gx=conv2(I,Kx,'same'); gy=conv2(I,Ky,'same');
end

function boundary=boundaryMaskFromLabels(labels,overlap)
    boundary=false(size(labels));
    d=labels(:,1:end-1)~=labels(:,2:end);
    valid=overlap(:,1:end-1)&overlap(:,2:end);
    boundary(:,1:end-1)=boundary(:,1:end-1)|(d&valid);
    boundary(:,2:end)=boundary(:,2:end)|(d&valid);
    d=labels(1:end-1,:)~=labels(2:end,:);
    valid=overlap(1:end-1,:)&overlap(2:end,:);
    boundary(1:end-1,:)=boundary(1:end-1,:)|(d&valid);
    boundary(2:end,:)=boundary(2:end,:)|(d&valid);
end

function [flow,reachable]=dinicMaxflow(head,to,nxt,cap,m,source,sink)
% Dinic max-flow. Distinct BFS/DFS variable names avoid MATLAB nested-workspace
% collisions during recursive blocking-flow search.
    N=numel(head);
    level=zeros(N,1);
    currentArc=zeros(N,1);
    flow=0;
    epsCap=1e-10;
    while true
        level(:)=-1;
        queue=zeros(N,1);
        qHead=1; qTail=1;
        queue(1)=source;
        level(source)=0;
        while qHead<=qTail
            bfsNode=queue(qHead); qHead=qHead+1;
            bfsEdge=head(bfsNode);
            while bfsEdge~=0
                bfsNeighbor=to(bfsEdge);
                if cap(bfsEdge)>epsCap && level(bfsNeighbor)<0
                    level(bfsNeighbor)=level(bfsNode)+1;
                    qTail=qTail+1;
                    queue(qTail)=bfsNeighbor;
                end
                bfsEdge=nxt(bfsEdge);
            end
        end
        if level(sink)<0
            break;
        end
        currentArc=head;
        while true
            pushedFlow=sendBlockingFlow(source,Inf);
            if pushedFlow<=epsCap
                break;
            end
            flow=flow+pushedFlow;
        end
    end
    reachable=level>=0;

    function pushedFlow=sendBlockingFlow(dfsNode,availableFlow)
        if dfsNode==sink
            pushedFlow=availableFlow;
            return;
        end
        dfsEdge=currentArc(dfsNode);
        while dfsEdge~=0
            dfsNeighbor=to(dfsEdge);
            if cap(dfsEdge)>epsCap && level(dfsNeighbor)==level(dfsNode)+1
                pushedFlow=sendBlockingFlow(dfsNeighbor,min(availableFlow,cap(dfsEdge)));
                if pushedFlow>epsCap
                    cap(dfsEdge)=cap(dfsEdge)-pushedFlow;
                    if mod(dfsEdge,2)==1
                        reverseEdge=dfsEdge+1;
                    else
                        reverseEdge=dfsEdge-1;
                    end
                    cap(reverseEdge)=cap(reverseEdge)+pushedFlow;
                    return;
                end
            end
            currentArc(dfsNode)=nxt(dfsEdge);
            dfsEdge=currentArc(dfsNode);
        end
        pushedFlow=0;
    end
end

function rmse=cpwFeatureRMSE(Vsrc,Vdst,srcFeatures,dstFeatures,nRows,nCols)
    mapped=applyMeshForward(srcFeatures,Vsrc,Vdst,nRows,nCols);
    errors=sqrt(sum((mapped-dstFeatures).^2,2));
    rmse=sqrt(mean(errors.^2));
end

function valid=isValidCPWMesh(V,nRows,nCols)
% Reject non-finite, inverted, or severely collapsed mesh cells.
    valid=all(isfinite(V(:)));
    if ~valid, return; end
    X=reshape(V(:,1),nRows+1,nCols+1);
    Y=reshape(V(:,2),nRows+1,nCols+1);
    dx1=X(1:end-1,2:end)-X(1:end-1,1:end-1);
    dy1=Y(1:end-1,2:end)-Y(1:end-1,1:end-1);
    dx2=X(2:end,1:end-1)-X(1:end-1,1:end-1);
    dy2=Y(2:end,1:end-1)-Y(1:end-1,1:end-1);
    cross=dx1.*dy2-dy1.*dx2;
    base=median(abs(cross(:)));
    valid=all(cross(:)>max(1e-6,base*1e-4));
end


function q=measureCPWMeshQuality(Vref,V,nRows,nCols)
% Cell area and edge-length ratios relative to the homography prewarp mesh.
    X0=reshape(Vref(:,1),nRows+1,nCols+1);
    Y0=reshape(Vref(:,2),nRows+1,nCols+1);
    X=reshape(V(:,1),nRows+1,nCols+1);
    Y=reshape(V(:,2),nRows+1,nCols+1);
    a0=cellSignedArea(X0,Y0); a=cellSignedArea(X,Y);
    valid=isfinite(a0)&isfinite(a)&abs(a0)>eps;
    ar=abs(a(valid)./a0(valid));
    q=struct();
    if isempty(ar)
        q.areaRatioMin=NaN; q.areaRatioMedian=NaN; q.areaRatioMax=NaN;
    else
        q.areaRatioMin=min(ar); q.areaRatioMedian=median(ar); q.areaRatioMax=max(ar);
    end
    q.flippedCells=nnz((a(:).*a0(:))<=0);
    e0h=hypot(X0(1:end-1,2:end)-X0(1:end-1,1:end-1), ...
              Y0(1:end-1,2:end)-Y0(1:end-1,1:end-1));
    eh=hypot(X(1:end-1,2:end)-X(1:end-1,1:end-1), ...
             Y(1:end-1,2:end)-Y(1:end-1,1:end-1));
    e0v=hypot(X0(2:end,1:end-1)-X0(1:end-1,1:end-1), ...
              Y0(2:end,1:end-1)-Y0(1:end-1,1:end-1));
    ev=hypot(X(2:end,1:end-1)-X(1:end-1,1:end-1), ...
             Y(2:end,1:end-1)-Y(1:end-1,1:end-1));
    er=[eh(:)./max(e0h(:),eps); ev(:)./max(e0v(:),eps)];
    er=er(isfinite(er));
    q.edgeScaleRatioMin=min(er); q.edgeScaleRatioMax=max(er);
end

function a=cellSignedArea(X,Y)
    x00=X(1:end-1,1:end-1); y00=Y(1:end-1,1:end-1);
    x10=X(1:end-1,2:end);   y10=Y(1:end-1,2:end);
    x01=X(2:end,1:end-1);   y01=Y(2:end,1:end-1);
    x11=X(2:end,2:end);     y11=Y(2:end,2:end);
    a1=(x10-x00).*(y11-y00)-(y10-y00).*(x11-x00);
    a2=(x11-x00).*(y01-y00)-(y11-y00).*(x01-x00);
    a=0.5*(a1+a2);
end

function [Hbest,bestMask,info]=randomizedLocalHomographySearch(src,dst,imgW,imgH,maxTrials,fitnessThreshold,perspectiveThreshold)
% Randomized seed-and-neighbor local homography search, following Sec. 3.3.
% Seed selection uses the penalty rule; neighbors are added by source-image
% distance until the selected group fails the loose homography fitness test.
% Candidate H is screened using the four input-image corners (Sec. 3.2.1).
    n=size(src,1);
    Hbest=[]; bestMask=false(n,1);
    info=struct('accepted',false,'trials',0,'selectedCount',0, ...
        'bestFitCount',0,'bestFitRMSE',Inf,'bestFitMaxError',Inf, ...
        'perspectiveScore',Inf,'bestPerspectiveScore',Inf, ...
        'perspectiveRejects',0,'fitRejects',0,'reason','No candidate evaluated');
    if n<4
        info.reason='Fewer than four RANSAC inliers';
        return;
    end

    penalty=zeros(n,1);
    usedSeed=false(n,1);
    bestAcceptedCount=0;
    bestRawCount=0;
    bestRawRMSE=Inf;
    bestRawMax=Inf;
    bestRawPerspective=Inf;
    anyFitCandidate=false;

    for trial=1:maxTrials
        avgPenalty=mean(penalty);
        eligible=find(~usedSeed & penalty<=avgPenalty+eps);
        if isempty(eligible), break; end

        seed=eligible(randi(numel(eligible)));
        usedSeed(seed)=true;
        penalty(seed)=penalty(seed)+1;

        d2=sum((src-src(seed,:)).^2,2);
        [~,order]=sort(d2,'ascend');
        selected=seed;

        for k=1:n
            j=order(k);
            if j==seed, continue; end
            proposed=[selected;j];

            if numel(proposed)<4
                selected=proposed;
                penalty(j)=penalty(j)+1;
                continue;
            end

            Htry=estimateHomographyDLT(src(proposed,:),dst(proposed,:));
            if isempty(Htry) || any(~isfinite(Htry(:))) || abs(Htry(3,3))<eps
                info.fitRejects=info.fitRejects+1;
                break;
            end
            pred=applyHomography(Htry,src(proposed,:));
            err=sqrt(sum((pred-dst(proposed,:)).^2,2));

            if all(isfinite(err)) && max(err)<=fitnessThreshold
                selected=proposed;
                penalty(j)=penalty(j)+1;
            else
                info.fitRejects=info.fitRejects+1;
                break;
            end
        end

        if numel(selected)>=4
            anyFitCandidate=true;
            Hcand=estimateHomographyDLT(src(selected,:),dst(selected,:));
            if ~isempty(Hcand) && all(isfinite(Hcand(:))) && abs(Hcand(3,3))>=eps
                pred=applyHomography(Hcand,src(selected,:));
                err=sqrt(sum((pred-dst(selected,:)).^2,2));
                candRMSE=sqrt(mean(err.^2));
                candMax=max(err);
                [perspectiveScore,perspectiveOK]=homographyPerspectiveScore( ...
                    Hcand,imgW,imgH,perspectiveThreshold);

                if numel(selected)>bestRawCount || ...
                        (numel(selected)==bestRawCount && candRMSE<bestRawRMSE)
                    bestRawCount=numel(selected);
                    bestRawRMSE=candRMSE;
                    bestRawMax=candMax;
                    bestRawPerspective=perspectiveScore;
                end

                if perspectiveOK && ...
                        (numel(selected)>bestAcceptedCount || ...
                        (numel(selected)==bestAcceptedCount && candRMSE<info.bestFitRMSE))
                    bestAcceptedCount=numel(selected);
                    Hbest=Hcand/Hcand(3,3);
                    bestMask=false(n,1);
                    bestMask(selected)=true;
                    info.bestFitRMSE=candRMSE;
                    info.bestFitMaxError=candMax;
                    info.perspectiveScore=perspectiveScore;
                elseif ~perspectiveOK
                    info.perspectiveRejects=info.perspectiveRejects+1;
                end
            end
        end
        info.trials=trial;
        if bestAcceptedCount>=round(0.9*n), break; end
    end

    info.selectedCount=bestAcceptedCount;
    info.bestFitCount=bestRawCount;
    if bestRawCount>0
        info.bestFitRMSE=bestRawRMSE;
        info.bestFitMaxError=bestRawMax;
        info.bestPerspectiveScore=bestRawPerspective;
    end
    info.accepted=bestAcceptedCount>=12;

    if info.accepted
        info.reason='Accepted candidate passed fitness and full-image perspective screening';
    elseif ~anyFitCandidate
        info.reason='No candidate group with at least four points could be fitted';
    elseif bestRawCount<12
        info.reason='Largest fitted group had fewer than 12 correspondences';
    elseif info.perspectiveRejects>0
        info.reason='Fitted candidates rejected by full-image perspective distortion threshold';
    else
        info.reason='No candidate passed numerical or geometric validity checks';
    end
end

function [score,ok]=homographyPerspectiveScore(H,w,h,threshold)
% Paper Sec. 3.2.1: normalized corner deviation from best-fit similarity.
    C=[1 1;w 1;w h;1 h]; W=applyHomography(H,C);
    if any(~isfinite(W(:))), score=Inf; ok=false; return; end
    A=zeros(8,4); b=zeros(8,1);
    for i=1:4
        x=C(i,1); y=C(i,2); A(2*i-1,:)=[x -y 1 0]; A(2*i,:)=[y x 0 1];
        b(2*i-1)=W(i,1); b(2*i)=W(i,2);
    end
    t=A\b; S=zeros(4,2);
    for i=1:4
        x=C(i,1); y=C(i,2); S(i,1)=t(1)*x-t(2)*y+t(3); S(i,2)=t(2)*x+t(1)*y+t(4);
    end
    score=sum(sqrt(sum((W-S).^2,2)))/hypot(w,h); ok=isfinite(score)&&score<=threshold;
end

function [Vout,info]=optimizeCPWMesh(Vsrc,Vpre,srcFeatures,dstFeatures,nRows,nCols,alpha,beta,featureRadius)
% Zhang & Liu (2014) CPW energy: Ep + alpha*Eg + beta*Es.
% A uniform mesh is optimized by sparse least squares. Ep constrains matched
% features; Eg keeps vertices near the homography prewarp near feature areas;
% Es penalizes deviations from local similarity transforms on mesh triangles.
    nV=size(Vsrc,1); nF=size(srcFeatures,1); nUnknown=2*nV;
    rows=[]; cols=[]; vals=[]; rhs=[]; rowCount=0;
    [srcGX,srcGY]=meshgrid(linspace(1,max(Vsrc(:,1)),nCols+1), ...
                           linspace(1,max(Vsrc(:,2)),nRows+1));
    % Use exact source grid coordinates passed through the regular mesh layout.
    srcGX=reshape(Vsrc(:,1),nRows+1,nCols+1);
    srcGY=reshape(Vsrc(:,2),nRows+1,nCols+1);
    % Local feature alignment: bilinear combination of four output vertices.
    featureVertexCount=zeros(nV,1);
    for p=1:nF
        [ids,w]=meshBilinearWeights(srcFeatures(p,:),srcGX,srcGY,nRows,nCols);
        featureVertexCount(ids)=featureVertexCount(ids)+1;
        for d=1:2
            rowCount=rowCount+1; rows=[rows,repmat(rowCount,1,4)]; %#ok<AGROW>
            cols=[cols,ids+(d-1)*nV]; vals=[vals,w]; %#ok<AGROW>
            rhs(rowCount,1)=dstFeatures(p,d); %#ok<AGROW>
        end
    end
    % Global alignment term: vertices near feature points stay near H prewarp.
    nearFeature=false(nV,1);
    for p=1:nF
        delta=Vsrc-srcFeatures(p,:);
        nearFeature=nearFeature | sum(delta.^2,2)<(featureRadius*max(mean(diff(srcGX(1,:))),mean(diff(srcGY(:,1)))))^2;
    end
    globalIds=find(nearFeature);
    globalWeight=sqrt(alpha);
    for q=1:numel(globalIds)
        id=globalIds(q);
        for d=1:2
            rowCount=rowCount+1; rows=[rows,rowCount]; cols=[cols,id+(d-1)*nV]; %#ok<AGROW>
            vals=[vals,globalWeight]; rhs(rowCount,1)=globalWeight*Vpre(id,d); %#ok<AGROW>
        end
    end
    % Similarity-preserving smoothness on two triangles per cell. For each
    % triangle, each vertex is constrained by the other two in prewarp-local
    % coordinates, matching the quadratic form of Eq. (7) in the paper.
    smoothWeight=sqrt(beta);
    for r=1:nRows
        for c=1:nCols
            v00=sub2ind([nRows+1,nCols+1],r,c);
            v10=sub2ind([nRows+1,nCols+1],r,c+1);
            v01=sub2ind([nRows+1,nCols+1],r+1,c);
            v11=sub2ind([nRows+1,nCols+1],r+1,c+1);
            tris=[v00 v10 v11; v00 v11 v01];
            for t=1:2
                tri=tris(t,:);
                for k=1:3
                    a=tri(k); b=tri(mod(k,3)+1); cidx=tri(mod(k+1,3)+1);
                    e=Vpre(cidx,:)-Vpre(b,:); len2=sum(e.^2);
                    if len2<1e-8, continue; end
                    u=dot(Vpre(a,:)-Vpre(b,:),e)/len2;
                    % v is the projection onto R*e, R=[0 1;-1 0].
                    v=( (Vpre(a,1)-Vpre(b,1))*e(2) - ...
                        (Vpre(a,2)-Vpre(b,2))*e(1) )/len2;
                    % Eq. (6)-(7): a = b + u(c-b) + v R(c-b),
                    % with R=[0 1;-1 0]. Therefore:
                    % x: ax -(1-u)bx -u*cx +v*by -v*cy = 0
                    % y: ay -(1-u)by -u*cy -v*bx +v*cx = 0.
                    % Keep the cross-coordinate terms in the correct columns.
                    rowCount=rowCount+1;
                    rows=[rows,repmat(rowCount,1,5)];
                    cols=[cols,a,b,cidx,b+nV,cidx+nV];
                    vals=[vals,smoothWeight*[1, -(1-u), -u, v, -v]];
                    rhs(rowCount,1)=0;
                    rowCount=rowCount+1;
                    rows=[rows,repmat(rowCount,1,5)];
                    cols=[cols,a+nV,b+nV,cidx+nV,b,cidx];
                    vals=[vals,smoothWeight*[1, -(1-u), -u, -v, v]];
                    rhs(rowCount,1)=0;
                end
            end
        end
    end
    A=sparse(rows,cols,vals,rowCount,nUnknown);
    % Weak anchor on every vertex prevents unconstrained null modes.
    anchor=1e-5;
    A=[A; anchor*speye(nUnknown)];
    b=[rhs; anchor*[Vpre(:,1);Vpre(:,2)]];
    solution=A\b;
    Vout=[solution(1:nV),solution(nV+1:end)];
    before=applyMeshForward(srcFeatures,Vsrc,Vpre,nRows,nCols);
    after=applyMeshForward(srcFeatures,Vsrc,Vout,nRows,nCols);
    e0=sqrt(sum((before-dstFeatures).^2,2)); e1=sqrt(sum((after-dstFeatures).^2,2));
    info=struct('totalEnergy',norm(A*solution-b)^2,'featureRMSEBefore',sqrt(mean(e0.^2)), ...
        'featureRMSEAfter',sqrt(mean(e1.^2)),'numFeatures',nF,'numVertices',nV, ...
        'numActiveGlobalVertices',numel(globalIds));
end

function [ids,w]=meshBilinearWeights(p,gx,gy,nRows,nCols)
    dx=gx(1,2)-gx(1,1); dy=gy(2,1)-gy(1,1);
    c=min(max(floor((p(1)-gx(1,1))/dx)+1,1),nCols);
    r=min(max(floor((p(2)-gy(1,1))/dy)+1,1),nRows);
    u=min(max((p(1)-gx(1,c))/dx,0),1); v=min(max((p(2)-gy(r,1))/dy,0),1);
    ids=[sub2ind([nRows+1,nCols+1],r,c),sub2ind([nRows+1,nCols+1],r,c+1), ...
         sub2ind([nRows+1,nCols+1],r+1,c),sub2ind([nRows+1,nCols+1],r+1,c+1)];
    w=[(1-u)*(1-v),u*(1-v),(1-u)*v,u*v];
end

function mapped=applyMeshForwardStable(points,Vsrc,Vdst,Hfallback,nRows,nCols)
% Stable forward mapping for global CPW mesh composition.
% Points inside the source mesh use piecewise-bilinear CPW interpolation.
% Points outside the source image use the pairwise RANSAC homography.
% This avoids repeatedly extrapolating bilinear mesh weights beyond the
% boundary, which can amplify small coordinate errors across many images.

    gx=reshape(Vsrc(:,1),nRows+1,nCols+1);
    gy=reshape(Vsrc(:,2),nRows+1,nCols+1);
    dx=gx(1,2)-gx(1,1);
    dy=gy(2,1)-gy(1,1);
    if ~isfinite(dx) || ~isfinite(dy) || dx<=0 || dy<=0 || ...
            any(~isfinite(Vsrc(:))) || any(~isfinite(Vdst(:)))
        error('Invalid source/destination CPW mesh for stable composition.');
    end

    xMin=gx(1,1); xMax=gx(1,end);
    yMin=gy(1,1); yMax=gy(end,1);
    tol=1e-6*max([1,abs(xMax-xMin),abs(yMax-yMin)]);
    inside=points(:,1)>=xMin-tol & points(:,1)<=xMax+tol & ...
           points(:,2)>=yMin-tol & points(:,2)<=yMax+tol & ...
           all(isfinite(points),2);

    mapped=nan(size(points));

    % CPW interpolation for points inside the source image domain.
    insideIdx=find(inside);
    for kk=1:numel(insideIdx)
        i=insideIdx(kk);
        px=min(max(points(i,1),xMin),xMax);
        py=min(max(points(i,2),yMin),yMax);
        c=min(max(floor((px-xMin)/dx)+1,1),nCols);
        r=min(max(floor((py-yMin)/dy)+1,1),nRows);
        u=min(max((px-gx(1,c))/dx,0),1);
        v=min(max((py-gy(r,1))/dy,0),1);
        ids=[sub2ind([nRows+1,nCols+1],r,c), ...
             sub2ind([nRows+1,nCols+1],r,c+1), ...
             sub2ind([nRows+1,nCols+1],r+1,c), ...
             sub2ind([nRows+1,nCols+1],r+1,c+1)];
        w=[(1-u)*(1-v),u*(1-v),(1-u)*v,u*v];
        mapped(i,:)=w*Vdst(ids,:);
    end

    % Stable displacement extension for points outside the source mesh.
    % Do NOT extrapolate the projective homography outside its image domain:
    % repeated homography extrapolation across a long sequence can approach
    % a projective horizon and produce enormous coordinates.
    %
    % Instead, clamp each outside point to the nearest point on the source
    % rectangle, evaluate the CPW displacement at that boundary point, and
    % extend that displacement with an identity mapping:
    % mapped = point + (CPW(boundaryPoint) - boundaryPoint).
    % This preserves the point's offset beyond the image boundary without
    % unbounded bilinear or projective extrapolation.
    outsideIdx=find(~inside);
    if ~isempty(outsideIdx)
        for kk=1:numel(outsideIdx)
            i=outsideIdx(kk);
            px=min(max(points(i,1),xMin),xMax);
            py=min(max(points(i,2),yMin),yMax);

            c=min(max(floor((px-xMin)/dx)+1,1),nCols);
            r=min(max(floor((py-yMin)/dy)+1,1),nRows);
            u=min(max((px-gx(1,c))/dx,0),1);
            v=min(max((py-gy(r,1))/dy,0),1);

            ids=[sub2ind([nRows+1,nCols+1],r,c), ...
                 sub2ind([nRows+1,nCols+1],r,c+1), ...
                 sub2ind([nRows+1,nCols+1],r+1,c), ...
                 sub2ind([nRows+1,nCols+1],r+1,c+1)];
            w=[(1-u)*(1-v),u*(1-v),(1-u)*v,u*v];

            boundarySource=[px,py];
            boundaryMapped=w*Vdst(ids,:);
            boundaryDisplacement=boundaryMapped-boundarySource;
            mapped(i,:)=points(i,:)+boundaryDisplacement;
        end
    end

    % Reject non-finite values and genuinely runaway coordinates. The
    % boundary displacement extension above avoids projective blow-ups.
    coordinateLimit=1e7;
    if any(~isfinite(mapped(:))) || any(abs(mapped(:))>coordinateLimit)
        error('Stable CPW composition exceeded the coordinate safety limit.');
    end
end

function mapped=applyMeshForward(points,Vsrc,Vdst,nRows,nCols)
    gx=reshape(Vsrc(:,1),nRows+1,nCols+1); gy=reshape(Vsrc(:,2),nRows+1,nCols+1);
    mapped=zeros(size(points));
    for i=1:size(points,1)
        [ids,w]=meshBilinearWeights(points(i,:),gx,gy,nRows,nCols);
        mapped(i,:)=w*Vdst(ids,:);
    end
end

function [xs,ys,valid]=inverseMapCPW(X,Y,gx,gy,Vdst,nRows,nCols,imageW,imageH,Hglobal)
% Newton inversion of the piecewise-bilinear CPW mesh. Pixelwise iteration is
% vectorized; no MATLAB geometric-transform toolbox function is used.
    [Hinv,ok]=stableHomographyInverse(Hglobal,1e-12);
    if ~ok, xs=nan(size(X)); ys=nan(size(Y)); valid=false(size(X)); return; end
    q=Hinv*[X(:)';Y(:)';ones(1,numel(X))];
    xs=reshape(q(1,:)./q(3,:),size(X)); ys=reshape(q(2,:)./q(3,:),size(Y));
    dx=gx(1,2)-gx(1,1); dy=gy(2,1)-gy(1,1);
    for it=1:12
        c=min(max(floor((xs-1)/dx)+1,1),nCols); r=min(max(floor((ys-1)/dy)+1,1),nRows);
        u=min(max((xs-(1+(c-1)*dx))/dx,0),1); v=min(max((ys-(1+(r-1)*dy))/dy,0),1);
        i00=sub2ind([nRows+1,nCols+1],r,c); i10=sub2ind([nRows+1,nCols+1],r,c+1);
        i01=sub2ind([nRows+1,nCols+1],r+1,c); i11=sub2ind([nRows+1,nCols+1],r+1,c+1);
        p00=Vdst(i00,:); p10=Vdst(i10,:); p01=Vdst(i01,:); p11=Vdst(i11,:);
        u2=u(:); v2=v(:);
        px=(1-u2).*(1-v2).*p00(:,1)+u2.*(1-v2).*p10(:,1)+(1-u2).*v2.*p01(:,1)+u2.*v2.*p11(:,1);
        py=(1-u2).*(1-v2).*p00(:,2)+u2.*(1-v2).*p10(:,2)+(1-u2).*v2.*p01(:,2)+u2.*v2.*p11(:,2);
        dux=(1-v2).*(p10(:,1)-p00(:,1))+v2.*(p11(:,1)-p01(:,1));
        duy=(1-v2).*(p10(:,2)-p00(:,2))+v2.*(p11(:,2)-p01(:,2));
        dvx=(1-u2).*(p01(:,1)-p00(:,1))+u2.*(p11(:,1)-p10(:,1));
        dvy=(1-u2).*(p01(:,2)-p00(:,2))+u2.*(p11(:,2)-p10(:,2));
        ex=X(:)-px; ey=Y(:)-py; det=dux.*dvy-duy.*dvx; good=abs(det)>1e-8;
        stepU=zeros(size(ex)); stepV=zeros(size(ey));
        stepU(good)=(ex(good).*dvy(good)-ey(good).*dvx(good))./det(good);
        stepV(good)=(ey(good).*dux(good)-ex(good).*duy(good))./det(good);
        xs=xs+reshape(stepU*dx,size(X)); ys=ys+reshape(stepV*dy,size(Y));
    end
    % Validate by evaluating final forward mesh residual.
    c=min(max(floor((xs-1)/dx)+1,1),nCols); r=min(max(floor((ys-1)/dy)+1,1),nRows);
    u=min(max((xs-(1+(c-1)*dx))/dx,0),1); v=min(max((ys-(1+(r-1)*dy))/dy,0),1);
    i00=sub2ind([nRows+1,nCols+1],r,c); i10=sub2ind([nRows+1,nCols+1],r,c+1);
    i01=sub2ind([nRows+1,nCols+1],r+1,c); i11=sub2ind([nRows+1,nCols+1],r+1,c+1);
    p00=Vdst(i00,:); p10=Vdst(i10,:); p01=Vdst(i01,:); p11=Vdst(i11,:);
    u=u(:); v=v(:);
    fx=(1-u).*(1-v).*p00(:,1)+u.*(1-v).*p10(:,1)+(1-u).*v.*p01(:,1)+u.*v.*p11(:,1);
    fy=(1-u).*(1-v).*p00(:,2)+u.*(1-v).*p10(:,2)+(1-u).*v.*p01(:,2)+u.*v.*p11(:,2);
    residual=hypot(fx-X(:),fy-Y(:));
    valid=reshape(isfinite(residual)&residual<1.5&xs(:)>=1&xs(:)<=imageW&ys(:)>=1&ys(:)<=imageH,size(X));
end

function [Hinv,ok,rc]=stableHomographyInverse(H,minimumRcond)
    [U,S,V]=svd(H); s=diag(S); rc=s(end)/max(s(1),eps); ok=isfinite(rc)&&rc>=minimumRcond;
    if ok, Hinv=V*diag(1./s)*U'; else, Hinv=nan(3); end
end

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
function output=loadWorkingImage(imagePath,datasetName,useCylindricalProjection,focalRatio)
% Read one source image, correct the ESTU EXIF orientation, and optionally
% apply cylindrical projection. The projected canvas keeps the input size so
% SIFT, matching, pairwise CPW, and global warping all use one coordinate frame.
    input=imread(imagePath);
    if strcmpi(datasetName,'ESTU')
        input=rot90(input,3);
    end
    if useCylindricalProjection
        output=cylindricalProjectSameCanvas(input,focalRatio);
    else
        output=input;
    end
end

function output=cylindricalProjectSameCanvas(input,focalRatio)
% Inverse-mapped cylindrical projection:
% x_src = cx + f*tan((x_cyl-cx)/f)
% y_src = cy + (y_cyl-cy)/cos((x_cyl-cx)/f)
% A same-size canvas is used; invalid corner samples remain black.
    rgb=toRGBDouble(input);
    [h,w,~]=size(rgb);
    f=max(1,double(focalRatio)*w);
    cx=(w+1)/2; cy=(h+1)/2;
    [xCyl,yCyl]=meshgrid(1:w,1:h);
    theta=(xCyl-cx)/f;
    cosTheta=cos(theta);
    xSrc=cx+f*tan(theta);
    ySrc=cy+(yCyl-cy)./cosTheta;
    valid=isfinite(xSrc)&isfinite(ySrc)&abs(cosTheta)>1e-6& ...
        xSrc>=1&xSrc<=w&ySrc>=1&ySrc<=h;
    output=manualBilinearRGB(rgb,xSrc,ySrc,valid);
end

function mask=cylindricalValidMask(h,w,focalRatio)
% Valid source region of the same-size inverse cylindrical projection.
    f=max(1,double(focalRatio)*w);
    cx=(w+1)/2; cy=(h+1)/2;
    [xCyl,yCyl]=meshgrid(1:w,1:h);
    theta=(xCyl-cx)/f;
    cosTheta=cos(theta);
    xSrc=cx+f*tan(theta);
    ySrc=cy+(yCyl-cy)./cosTheta;
    mask=isfinite(xSrc)&isfinite(ySrc)&abs(cosTheta)>1e-6& ...
        xSrc>=1&xSrc<=w&ySrc>=1&ySrc<=h;
end

function rgb=toRGBDouble(image)
    if ndims(image)==2, image=repmat(image,1,1,3); elseif size(image,3)>3, image=image(:,:,1:3); end
    rgb=im2double(image);
end

