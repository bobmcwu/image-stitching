function d = sampsonDistance(F, pts1, pts2)

% Homogeneous coordinates
x1 = [pts1, ones(size(pts1,1),1)]';
x2 = [pts2, ones(size(pts2,1),1)]';

% Epipolar lines
Fx1 = F * x1;
Ftx2 = F' * x2;

% Epipolar constraint error
numerator = sum(x2 .* Fx1, 1).^2;

% Sampson distance
denominator = ...
    Fx1(1,:).^2 + Fx1(2,:).^2 + ...
    Ftx2(1,:).^2 + Ftx2(2,:).^2;

d = numerator ./ (denominator + eps);

d = d';
end