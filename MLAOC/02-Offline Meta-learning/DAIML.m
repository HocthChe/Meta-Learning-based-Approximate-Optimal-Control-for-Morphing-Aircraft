
clear
clc
close all

%% load data

load('data_0.mat')
r = randperm(30000,6000);
input(:,:,1)  = xx(:,r);
output(:,:,1) = fk(:,r);
Label(:,:,1)  = [ones(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000)];


load('data_02.mat')
r = randperm(30000,6000);
input(:,:,2)  = xx(:,r);
output(:,:,2) = fk(:,r);
Label(:,:,2)  = [zeros(1,6000);ones(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000)];


load('data_04.mat')
r = randperm(30000,6000);
input(:,:,3)  = xx(:,r);
output(:,:,3) = fk(:,r);
Label(:,:,3)  = [zeros(1,6000);zeros(1,6000);ones(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000)];


load('data_06.mat')
r = randperm(30000,6000);
input(:,:,4)  = xx(:,r);
output(:,:,4) = fk(:,r);
Label(:,:,4)  = [zeros(1,6000);zeros(1,6000);zeros(1,6000);ones(1,6000);zeros(1,6000);zeros(1,6000)];


load('data_08.mat')
r = randperm(30000,6000);
input(:,:,5)  = xx(:,r);
output(:,:,5) = fk(:,r);
Label(:,:,5)  = [zeros(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000);ones(1,6000);zeros(1,6000)];


load('data_10.mat')
r = randperm(30000,6000);
input(:,:,6)  = xx(:,r);
output(:,:,6) = fk(:,r);
Label(:,:,6)  = [zeros(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000);zeros(1,6000);ones(1,6000)];

Labelall = [Label(:,:,1) Label(:,:,2) Label(:,:,3) Label(:,:,4) Label(:,:,5) Label(:,:,6)];
%% Data normalization
Input  = [input(:,:,1) input(:,:,2) input(:,:,3) input(:,:,4) input(:,:,5) input(:,:,6)];
Output = [output(:,:,1) output(:,:,2) output(:,:,3) output(:,:,4) output(:,:,5) output(:,:,6)];

for i=1:6 % Normalize each group using all data as the normalization reference
data=double(input(:,:,i));
X(:,:,i) = 2*(data-repmat(min(Input,[],2),1,size(data,2)))./(repmat(max(Input,[],2)-min(Input,[],2),1,size(data,2)))-1;

data=double(output(:,:,i));
y(:,:,i) = 2*(data-repmat(min(Output,[],2),1,size(data,2)))./(repmat(max(Output,[],2)-min(Output,[],2),1,size(data,2)))-1;
end
% Test normalization
yy    = (y(:,:,1)+1).*(repmat(max(Output,[],2)-min(Output,[],2),1,size(y(:,:,1),2)))./2+repmat(min(Output,[],2),1,size(y(:,:,1),2));
x_min = min(Input,[],2);
x_max = max(Input,[],2);
y_min = min(Output,[],2);
y_max = max(Output,[],2);
%% Parameter presets (model phi network)
SE1          = [16,64];
SE2          = [8,32];
hnn_phi      = [32,32,5];                                                % Number of hidden nodes (hideNodeNum)
tf_SE        = {'poslin','logsig'};
tf_phi       = {'poslin','poslin', 'purelin','purelin'};
maxStep      = 28000;                                                       % Maximum training steps
goal         = 0.00001;                                                     % Target error
ln_phi       = length(hnn_phi)+2;                                   % Number of network layers
%% Pretrain model phi_net
rand('seed',70);
phi_net = newff(X(:,:,1),y(:,:,1),hnn_phi,tf_phi,'trainscg');


% Set training parameters
phi_net.trainparam.goal        = goal;      % Training target
phi_net.trainparam.epochs      = maxStep;   % Maximum number of training epochs.
phi_net.divideParam.trainRatio = 1;         % Use all data for training
phi_net.divideParam.valRatio   = 0;         % Disable validation data for generalization
phi_net.divideParam.testRatio  = 0;         % Disable test data
% Set network structure
%phi_net.layerConnect(4,1)      = 1; 
phi_net.biasConnect(ln_phi-1)        = false;     % Disable the bias term in the last layer
% Train the network
[phi_net,tr,py_tool] = train(phi_net,X(:,:,1),y(:,:,1));           % Train the network
view(phi_net);

%% Extract initial weights from the pretrained network

W_phi0        = cell(ln_phi,ln_phi);                                 % Initialize weights
B_phi0        = cell(1,ln_phi);                                      % Initialize thresholds

W_phi0{1,2}   = phi_net.IW{1};                 
W_phi0{2,3}   = phi_net.LW{2,1};               
W_phi0{3,4}   = phi_net.LW{3,2};               
W_phi0{4,5}   = phi_net.LW{4,3};               


B_phi0{2}     = phi_net.b{1,1};                  
B_phi0{3}     = phi_net.b{2,1};                  
B_phi0{4}     = phi_net.b{3,1};                  
B_phi0{5}     = zeros(5,1);                  


%% Pretrain discriminator h-net
rand('seed',70);
hnn_h                             = 64;                                                        % Number of hidden nodes (hideNodeNum)
tf_h                              = {'poslin','purelin'};

In                                = [X(:,:,1) X(:,:,2) X(:,:,3) X(:,:,4) X(:,:,5) X(:,:,6)];
[py0,A0]                          = predictBP(W_phi0,B_phi0,tf_phi,In);                             % Network prediction
                                                   

h_net = newff(A0{ln_phi-1},Labelall,hnn_h,tf_h,'trainlm');


% Set training parameters
h_net.trainparam.goal        = goal;      % Training target
h_net.trainparam.epochs      = 50;     % Maximum number of training epochs.
h_net.divideParam.trainRatio = 1;         % Use all data for training
h_net.divideParam.valRatio   = 0;         % Disable validation data for generalization
h_net.divideParam.testRatio  = 0;         % Disable test data
% Train the network
[h_net,tr_h,pyh_tool] = train(h_net,A0{ln_phi-1},Labelall);           % Train the network

view(h_net);

% Extract initial weights from the h-net
xx_min  = min(A0{ln_phi-1},[],2);
xx_max  = max(A0{ln_phi-1},[],2);
yy_min  = min(Labelall,[],2);
yy_max  = max(Labelall,[],2);
ln_h    = length(hnn_h)+2;  
W_h0    = cell(ln_h,ln_h);                                                
B_h0    = cell(1,ln_h);  

W_h0{1,2}   = h_net.IW{1} * 2 ./repmat(xx_max' -xx_min',size(h_net.IW{1},1),1);                 
W_h0{2,3}   = h_net.LW{2,1}.*repmat((yy_max -yy_min),1,size(h_net.LW{2,1},2))/2;                                           

B_h0{2}     = -h_net.IW{1}* (2*xx_min ./(xx_max - xx_min) + 1) + h_net.b{1,1};                  
B_h0{3}     = (yy_max -yy_min) .*h_net.b{2,1} /2 + (yy_max -yy_min)/2 + yy_min;                


% Check normalization
ppy        = predictBP(W_h0,B_h0,tf_h,A0{ln_phi-1});
simout     = sim(h_net,A0{ln_phi-1});   


%% meta learning
gamma     = 10;                                                           % Normalization parameter for a
SN        = 20;                                                           % Weight normalization value
mu_max    = 10000000000; 
min_grad  = 1e-5;
                                            
Wn_phi    = W_phi0;
Bn_phi    = B_phi0;

W_h      = W_h0;
B_h      = B_h0;
for t = 1 : 50
%-----Least-square to get $a$ from K-shot data-----
num = randi([1, 6]);
r2=num;
%if(r2>6)
    %r2=1;
%end

Xa  = X(:,1:1000,r2);                                                       % Randomly select data for adaptation, D_k^a
ya  = y(:,1:1000,r2);


[py0,A]   = predictBP(Wn_phi,Bn_phi,tf_phi,Xa);                             % Network prediction
A4        = A{ln_phi-1}';                                                          % Output of the inner DNN, \phi(x)  
Phi       = blkdiag(A4(1,:),A4(1,:),A4(1,:),A4(1,:),A4(1,:));          
for i     = 2:size(ya,2)
    Phi   = [Phi;blkdiag(A4(i,:),A4(i,:),A4(i,:),A4(i,:),A4(i,:))];
end
YY        = ya(:,1);
for i     = 2:size(ya,2)
    YY    = [YY;ya(:,i)];
end
a=(Phi'*Phi)\Phi'*YY;

%-----normalization------
if (norm(a)>gamma)
    a = gamma*a/norm(a);
end

 Wn_phi{ln_phi-1,ln_phi} = [a(1:5)';a(6:10)';a(11:15)';a(16:20)';a(21:25)'];                 % Fix the least-squares solution in the last layer
%-----Batch training \phi_net-----

 Xb  = X(:,1001:4000,r2);                                                   % Randomly select data for training, D_k^W
 yb  = y(:,1001:4000,r2);
 lb  = Label(:,1001:4000,r2);
 [Wn_phi,Bn_phi,loss,gradLen] = traingdxBP_phi_mse(Xb,yb,lb,hnn_phi,hnn_h,tf_phi,tf_h,Wn_phi,W_h,Bn_phi,B_h);       % Train the network
%[Es, Wn_phi,Bn_phi] = traingdxBP_phi_mse(Xb,yb,hnn_phi,tf_phi,tf_h,Wn_phi,W_h,Bn_phi,B_h);       % Train the network
%-----Discriminator training----- 
% rand('seed',70)
 mu=rand();
 if mu>0.5 
 [py_phi1,A_phi1]   = predictBP(Wn_phi,Bn_phi,tf_phi,Xb);
 [W_h,B_h]          = traingdxBP_h_mse(A_phi1{ln_phi-1},lb,hnn_h,tf_h,W_h,B_h);
 end


 
 %-----spectral normalization------

if (norm(Wn_phi{1,2})>SN)
 Wn_phi{1,2} = SN*Wn_phi{1,2}/norm(Wn_phi{1,2});
end

if (norm(Wn_phi{2,3})>SN)
 Wn_phi{2,3} = SN*Wn_phi{2,3}/norm(Wn_phi{2,3});
end

if (norm(Wn_phi{3,4})>SN)
 Wn_phi{3,4} = SN*Wn_phi{3,4}/norm(Wn_phi{3,4});
end

if (norm(Wn_phi{4,5})>SN)
 Wn_phi{4,5} = SN*Wn_phi{4,5}/norm(Wn_phi{4,5});
end


w12   = Wn_phi{1,2};                                                      % Extract network weights
w23   = Wn_phi{2,3};                                                      % Extract network weights
w34   = Wn_phi{3,4};                                                      % Extract network weights
w45   = Wn_phi{4,5};




b2    = Bn_phi{2};                                                         
b3    = Bn_phi{3};                                                         
b4    = Bn_phi{4};                                                         
b5    = Bn_phi{5};


    if loss < 0.000001   || gradLen <= min_grad                          
        break;                                                     
    end  
 end

%% Plot fitted curve comparison
for l=1:6
Xc  = X(:,5900:5999,l);
yc  = y(:,5900:5999,l);
[py0,A]   = predictBP(Wn_phi,Bn_phi,tf_phi,Xc);                               % Network prediction
A4=A{ln_phi-1}';
Phi = blkdiag(A4(1,:),A4(1,:),A4(1,:),A4(1,:),A4(1,:));
for i = 2:size(yc,2)
    Phi = [Phi;blkdiag(A4(i,:),A4(i,:),A4(i,:),A4(i,:),A4(i,:))];
end
YY=yc(:,1);
for i = 2:size(yc,2)
    YY = [YY;yc(:,i)];
end
a       =(Phi'*Phi)\Phi'*YY;
Wn_phi{4,5} = [a(1:5)';a(6:10)';a(11:15)';a(16:20)';a(21:25)'];
Bn_phi{5}   = zeros(5,1);
pyc     = predictBP(Wn_phi,Bn_phi,tf_phi,Xc); 
 % Inverse normalization
 yc = (yc+1).*(repmat(y_max-y_min,1,size(yc,2)))./2+repmat(y_min,1,size(yc,2));
 pyc = (pyc+1).*(repmat(y_max-y_min,1,size(pyc,2)))./2+repmat(y_min,1,size(pyc,2));
figure
[out_size,sample_num] = size(yc);  % Number of outputs and samples
for i = 1 : out_size
    % Plot the fitting result for the i-th training-data output
    subplot(out_size,1,i);
    
    ylabel(['f',num2str(i),]);
%     title(['Training data - output ',num2str(i),' fitting result'])
    hold on 
    plot(1:size(yc,2),yc(i,:),'b')
    plot(1:size(pyc,2),pyc(i,:),'r')
end 


end