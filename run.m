clear;clc;close all;
addpath('data')
addpath('funs');

dataset_name='NGs';
load([dataset_name,'.mat'])
num=size(X{1},1);
V=length(X);
c=length(unique(Y));

% Normalization
for i = 1 :length(X)
    X{i} = full((X{i} - mean(X{i}, 2)) ./ repmat(std(X{i}, [], 2), 1, size(X{i}, 2)));
    if  size(X{i},2)>=300
        [a1,score,a2] = pca(X{i});
        if size(score,2)>300
            X{i} = score(:, 1:300);
        else
            X{i}=score;
        end
    end
end

%% Parameter Setting of NGs with normalization               ACC = 0.98
dim=16;	 beta=1000;

%% Parameter Setting of 100leaves with normalization     ACC = 0.89
% dim=16;	 beta=1000;

%% Parameter Setting of BBC with normalization       ACC = 0.92
% dim=16;	 beta=1000;

%% Parameter Setting of Digit4k with normalization0        ACC = 0.92
% dim=16;	 beta=10;

%% Parameter Setting of mnist4 with normalization     ACC = 0.92
% dim=16;	 beta=1000;

%% Parameter Setting of HW2sources with normalization               ACC = 0.99
% dim=16;	 beta=1000;

%% Optimization of HPD-MVC
[S,obj] = main_MVCCA(X,Y,dim,beta);
S(S<1e-5)=0;
[clusternum1, Y_pre]=graphconncomp(sparse(S));
my_result = ClusteringMeasure_new(Y, Y_pre');

disp(['********************************************']);
disp(['Running MVCCA on ',dataset_name,' to obtain ACC: ', num2str(my_result.ACC)]);
disp(['********************************************']);

