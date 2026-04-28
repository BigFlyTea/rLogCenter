% --------------------------------------------------------
% Copyright (c) Weiyang Liu, Yandong Wen
% Licensed under The MIT License [see LICENSE for details]
%
% Intro:
% This script is used to align the faces by similarity transformation.
% Here we only use five facial landmarks (two eyes, nose point and two mouth corners).
%
% Usage:
% cd $SPHEREFACE_ROOT/preprocess
% run code/face_align_demo.m
% --------------------------------------------------------

function face_align_demo()

clear;clc;close all;
cd('../');

load('result/ytf_dataList.mat')
%% alignment settings
imgSize     = [112,112];
%112x96
%coord5point = [30.2946, 51.6963;
%               65.5318, 51.5014;
%               48.0252, 71.7366;
%               33.5493, 92.3655;
%               62.7299, 92.2041];
%112x112 linear
coord5point = [35.3437, 51.6963;
               76.4538, 51.5014;
               56.0294, 71.7366;
               39.1409, 92.3655;
               73.1849, 92.2041];
%112x112 pad
%coord5point = [38.2946, 51.6963;
%               73.5318, 51.5014;
%               56.0252, 71.7366;
%               41.5493, 92.3655;
%               70.7299, 92.2041];
%128x128 linear
%coord5point = [40.3928,59.0815;
%              87.3757,58.8587;
%              64.7091,81.9847;
%              44.7324,105.5605;
%              83.6399,105.3761];
%128x128 pad
%coord5point = [46.2946, 59.6963;
%               81.5318, 59.5014;
%               64.0252, 79.7366;
%               49.5493, 100.3655;
%               78.7299, 100.2041];
%% face alignment
for i = 1:length(dataList)
    fprintf('aligning the %dth image...\n', i);
    if isempty(dataList(i).facial5point)
       continue;
    end
    dataList(i).facial5point = double(dataList(i).facial5point);
    dataList(i).file = strrep(dataList(i).file,'huayue','zgluo');
    %fprintf(dataList(i).file);
    % load and crop image
    img      = imread(dataList(i).file);
    transf   = cp2tform(dataList(i).facial5point, coord5point, 'similarity');
    cropImg  = imtransform(img, transf, 'XData', [1 imgSize(2)],...
                                        'YData', [1 imgSize(1)], 'Size', imgSize);
    % save image
    [sPathStr, name, ext] = fileparts(dataList(i).file);
    tPathStr = strrep(sPathStr, '/data/', '/result/');
    tPathStr = strrep(tPathStr, dataList(i).dataset, [dataList(i).dataset '-112x112']);
    if ~exist(tPathStr, 'dir')
       mkdir(tPathStr)
    end
    imwrite(cropImg, fullfile(tPathStr, [name, '.jpg']), 'jpg');
end

end
