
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
%% 数据归一化
Input  = [input(:,:,1) input(:,:,2) input(:,:,3) input(:,:,4) input(:,:,5) input(:,:,6)];
Output = [output(:,:,1) output(:,:,2) output(:,:,3) output(:,:,4) output(:,:,5) output(:,:,6)];

for i=1:6 %每组进行归一化（归一化标志为所有的数据）
data=double(input(:,:,i));
X(:,:,i) = 2*(data-repmat(min(Input,[],2),1,size(data,2)))./(repmat(max(Input,[],2)-min(Input,[],2),1,size(data,2)))-1;

data=double(output(:,:,i));
y(:,:,i) = 2*(data-repmat(min(Output,[],2),1,size(data,2)))./(repmat(max(Output,[],2)-min(Output,[],2),1,size(data,2)))-1;
end
%测试归一化
yy    = (y(:,:,1)+1).*(repmat(max(Output,[],2)-min(Output,[],2),1,size(y(:,:,1),2)))./2+repmat(min(Output,[],2),1,size(y(:,:,1),2));
x_min = min(Input,[],2);
x_max = max(Input,[],2);
y_min = min(Output,[],2);
y_max = max(Output,[],2);
%% 参数预设（模型phi网络）
SE1          = [16,64];
SE2          = [8,32];
hnn_phi      = [32,32,5];                                                % 隐节点个数(hideNodeNum)
tf_SE        = {'poslin','logsig'};
tf_phi       = {'poslin','poslin', 'purelin','purelin'};
maxStep      = 28000;                                                       % 最大训练步数
goal         = 0.00001;                                                     % 目标误差
ln_phi       = length(hnn_phi)+2;                                   % 网络层数
%% 模型phi_net预训练
rand('seed',70);
phi_net = newff(X(:,:,1),y(:,:,1),hnn_phi,tf_phi,'trainscg');


% 设置训练参数
phi_net.trainparam.goal        = goal;      % 训练目标
phi_net.trainparam.epochs      = maxStep;   % 最大训练次数.
phi_net.divideParam.trainRatio = 1;         % 全部数据用于训练
phi_net.divideParam.valRatio   = 0;         % 关掉泛化验证数据
phi_net.divideParam.testRatio  = 0;         % 关掉测试数据
% 设置网络结构
%phi_net.layerConnect(4,1)      = 1; 
phi_net.biasConnect(ln_phi-1)        = false;     % 关掉最后一层偏置项
% 网络训练
[phi_net,tr,py_tool] = train(phi_net,X(:,:,1),y(:,:,1));           % 训练网络
view(phi_net);

%% 提取预训练后网络的初始化权重

W_phi0        = cell(ln_phi,ln_phi);                                 % 初始化权重
B_phi0        = cell(1,ln_phi);                                      % 初始化阈值

W_phi0{1,2}   = phi_net.IW{1};                 
W_phi0{2,3}   = phi_net.LW{2,1};               
W_phi0{3,4}   = phi_net.LW{3,2};               
W_phi0{4,5}   = phi_net.LW{4,3};               


B_phi0{2}     = phi_net.b{1,1};                  
B_phi0{3}     = phi_net.b{2,1};                  
B_phi0{4}     = phi_net.b{3,1};                  
B_phi0{5}     = zeros(5,1);                  


%% Discriminator h-net预训练
rand('seed',70);
hnn_h                             = 64;                                                        % 隐节点个数(hideNodeNum)
tf_h                              = {'poslin','purelin'};

In                                = [X(:,:,1) X(:,:,2) X(:,:,3) X(:,:,4) X(:,:,5) X(:,:,6)];
[py0,A0]                          = predictBP(W_phi0,B_phi0,tf_phi,In);                             % 网络预测
                                                   

h_net = newff(A0{ln_phi-1},Labelall,hnn_h,tf_h,'trainlm');


% 设置训练参数
h_net.trainparam.goal        = goal;      % 训练目标
h_net.trainparam.epochs      = 50;     % 最大训练次数.
h_net.divideParam.trainRatio = 1;         % 全部数据用于训练
h_net.divideParam.valRatio   = 0;         % 关掉泛化验证数据
h_net.divideParam.testRatio  = 0;         % 关掉测试数据
% 网络训练
[h_net,tr_h,pyh_tool] = train(h_net,A0{ln_phi-1},Labelall);           % 训练网络

view(h_net);

% 提取h网络的初始化权重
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


%检测归一化
ppy        = predictBP(W_h0,B_h0,tf_h,A0{ln_phi-1});
simout     = sim(h_net,A0{ln_phi-1});   


%% meta learning
gamma     = 10;                                                           % a归一化参数
SN        = 20;                                                           % 权重归一化值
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

Xa  = X(:,1:1000,r2);                                                       % 随机选取用于自适应的数据D_k^a
ya  = y(:,1:1000,r2);


[py0,A]   = predictBP(Wn_phi,Bn_phi,tf_phi,Xa);                             % 网络预测
A4        = A{ln_phi-1}';                                                          % 内层DNN的输出\phi(x)  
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

 Wn_phi{ln_phi-1,ln_phi} = [a(1:5)';a(6:10)';a(11:15)';a(16:20)';a(21:25)'];                 % 将最小二乘解置于最后一层固定
%-----Batch training \phi_net-----

 Xb  = X(:,1001:4000,r2);                                                   % 随机选取用于训练的数据D_k^W
 yb  = y(:,1001:4000,r2);
 lb  = Label(:,1001:4000,r2);
 [Wn_phi,Bn_phi,loss,gradLen] = traingdxBP_phi_mse(Xb,yb,lb,hnn_phi,hnn_h,tf_phi,tf_h,Wn_phi,W_h,Bn_phi,B_h);       % 网络训练
%[Es, Wn_phi,Bn_phi] = traingdxBP_phi_mse(Xb,yb,hnn_phi,tf_phi,tf_h,Wn_phi,W_h,Bn_phi,B_h);       % 网络训练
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


w12   = Wn_phi{1,2};                                                      % 提取网络的权重
w23   = Wn_phi{2,3};                                                      % 提取网络的权重
w34   = Wn_phi{3,4};                                                      % 提取网络的权重
w45   = Wn_phi{4,5};




b2    = Bn_phi{2};                                                         
b3    = Bn_phi{3};                                                         
b4    = Bn_phi{4};                                                         
b5    = Bn_phi{5};


    if loss < 0.000001   || gradLen <= min_grad                          
        break;                                                     
    end  
 end

%% 绘制拟合曲线图对比
for l=1:6
Xc  = X(:,5900:5999,l);
yc  = y(:,5900:5999,l);
[py0,A]   = predictBP(Wn_phi,Bn_phi,tf_phi,Xc);                               % 网络预测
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
 %反归一化
 yc = (yc+1).*(repmat(y_max-y_min,1,size(yc,2)))./2+repmat(y_min,1,size(yc,2));
 pyc = (pyc+1).*(repmat(y_max-y_min,1,size(pyc,2)))./2+repmat(y_min,1,size(pyc,2));
figure
[out_size,sample_num] = size(yc);  % 输出的个数,样本个数
for i = 1 : out_size
    % 绘制训练数据第i个输出的拟合效果
    subplot(out_size,1,i);
    
    ylabel(['f',num2str(i),]);
%     title(['训练数据-第',num2str(i),'个输出的拟合效果'])
    hold on 
    plot(1:size(yc,2),yc(i,:),'b')
    plot(1:size(pyc,2),pyc(i,:),'r')
end 


end