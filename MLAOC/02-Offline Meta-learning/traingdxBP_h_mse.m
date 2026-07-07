function [W,B] = traingdxBP_h_mse(X,y,hnn,tf,W_h0,B_h0)
%------变量预计算与参数设置-----------
maxStep   = 50;
goal      = 0.00001;
lr        = 0.01;                                                  % 学习率
lr_inc    = 1.05;                                                  % 学习率提升系数
lr_dec    = 0.7;                                                   % 学习率下降系数
mc        = 0.9;                                                   % 动量
min_grad  = 1.0e-5;                                                % 最小梯度
max_perf_inc  = 1.04;                                              % 误差提升上限
inputNum  = size(X,1); %输入行数                                            % 输入变量个数
sampleNum = size(X,2); %输入列数（输入数据个数）                                            % 样本个数
outNum    = size(y,1); %输出维数                                           % 输出变量个数
nodeNum   = [inputNum,hnn,outNum];                                 % 每层的节点个数
																                            
%% ---------初始化WB-------------------                                                                                               % 初始化W,B
 W   = W_h0;
 B   = B_h0;                                    % 初始化W,B
%---------开始训练--------------------

for t = 1:maxStep
    % 计算当前梯度
    [py,A]  = predictBP(W,B,tf,X);                              % 计算网络的预测值
    [E2,E]  = calMSE(y,py);                                        % 计算误差
    [gW,gB] = calGrad(W,A,E,tf);                                   % 计算梯度
    %-------检查是否达到退出条件----------                         
    gradLen = calGradLen(gW,gB);                                   % 计算梯度值
    % 如果误差已达要求，或梯度过小,则退出训练                      
    if E2 < goal   || gradLen <= min_grad                          
        break;                                                     
    end                                                            
	% 计算本次的迭代量                                             
    WB  = encodeNetParam(W,B);                                     % 将W,B转成向量
    gWB = encodeNetParam(gW,gB);                                   % 将gW,gB转成向量
    if(t==1)                                                       % 如果是首轮迭代
        dWB = lr*gWB;                                              % 则初始化动量
    end                                                            
    dWB   = mc*dWB + (1-mc)*lr*gWB;                                % 本轮的动量为上次的动量与本次动量加权
	% 计算新解及其误差                                             
    newWB = WB + dWB;                                              % 计算新解
    [newW,newB]  = decodeNetParam(newWB,nodeNum);                  % 将新解从向量形式转换回网络结构形式
    newPy = predictBP(newW,newB,tf,X);                          % 计算新解的网络预测值
    newE2 = calMSE(y,newPy);                                       % 计算新解的网络误差
																   
	% 判断是否接受新解                                             
    if (newE2/E2) > max_perf_inc                                   % ----如果新解的误差上升太大-----
        lr  = lr*lr_dec;                                           % 减小学习率
        dWB = lr*gWB;                                              % 将动量更新为本次的梯度*学习率,因为只要学习率足够小,误差就能下降
    else                                                           % ----如果新解的误差下降或上升不太大-----
        if (newE2 < E2)                                            % 如果误差有所下降
            lr = lr*lr_inc;                                        % 则提升学习率,加快迭代速度
        end                                                        
		% ---接受新解---                                           
        W = newW;                                                  % 更新权重W
        B = newB;                                                  % 更新阈值B
    end
end
end


% ------误差计算函数-----------------
function [E2,E] = calMSE(y,py)                                     % 计算误差
% 用于计算误差，E返回向量，用于计算梯度                            
% E2则是均方误差，用于度量y与y0的误差大小                          
e  = y - py;                                                       % 计算各个样本的误差 y-\hat y
E  = 2*e/length(y(:));                                             % 样本的误差梯度，用于后续梯度的计算
E2 = sum(sum(e.*e))/length(y(:));                                  % 均方差
end                                                               
	

% -------梯度计算函数-------------
function  [gw,gb] = calGrad(W,A,E,tf)
layerNum = size(A,2);                              % 网络层数
gw       = cell(layerNum,layerNum);                % 初始化权重梯度
%-----逐层计算梯度--------                         
for i = layerNum-1 : -1 : 1                        % 计算第i层到i+1层的权值梯度,
     % --------计算目标层节点值的梯度------------ 
     targetTF  = tf{i};                            % 目标层的激活函数
     targetA   = A{i+1};                           % 目标层的激活值
     if(strcmp(targetTF,'purelin'))                % 根据节点的激活函数，计算节点的激活导数
         dA = ones(size(targetA));                 
     elseif(strcmp(targetTF,'tansig'))             
         dA = 1-targetA.*targetA;                  
     elseif(strcmp(targetTF,'poslin'))
         dA = double(targetA > 0); 
     end                                           
    %计算后一层的节点梯度                          
    if i == layerNum-1                             % 如果是最后一层
        dTargetN = E.*dA;                          % 直接计算节点梯度
    else                                           % 否则
        dTargetN = W{i+1,i+2}'*dTargetN.*dA;       % 使用递推公式计算
    end                                            
    %计算权重阈值梯度                              
    gw{i,i+1} = dTargetN* A{i}';                   % 计算权重的梯度
    gb{i+1}   = sum(dTargetN,2);                   % 计算阈值的梯度
end
end

% ----梯度长度计算--------------
function gradLen = calGradLen(dwCell,dbCell)
gradList = [];
%将每层的权值和阈值合并到向量中
for i = 1 : length(dwCell(:))
    curdW    = dwCell{i}; %
    gradList =  [gradList;curdW(:)];
end
for i = 1 : length(dbCell(:))
    curdB = dbCell{i};
    gradList =  [gradList;curdB(:)];
end
%计算梯度长度
gradLen = sqrt(sum(gradList.^2));
end



% ------将网络的所有参数转为向量-----
function X = encodeNetParam(W,B)
X        = [];                                                    % 初始化X
layerNum = size(W,1);                                             % 网络层数

 % 将每层的权值和阈值合并到向量中
for i = 1 : layerNum - 1       
    curW = W{i,i+1};                                              % 提出当前层的权重 
    X    =  [X;B{i+1};curW(:)];                                   % 将权重转为向量后,与B一起存到X中
end
end

% --------将向量X解码成网络的参数W,B-----------
function [W,B] = decodeNetParam(X,nodeNum) 
layerNum = size(nodeNum,2);                                       % 网络层数
W        = cell(layerNum,layerNum);                               % 初始化W
B        = cell(1,layerNum);                                      % 初始化B
pos      = 1;                                                     % 初始化数据指针
for i = 1 : layerNum-1                                            % 将每层的权值和阈值合并到向量中
    Wlen     = nodeNum(i)*nodeNum(i+1);                           % 当前层W的参数个数
    Blen = nodeNum(i+1);                                          % 目标层B的参数个数
    data    = X(pos:pos+Wlen+Blen-1);                             % 从X中读取本层参数的数据
    W{i,i+1} = reshape(data(Blen+1:end),nodeNum(i+1),nodeNum(i)); % 提出W的数据,转为矩阵后存到W中
    B{i+1}   = data(1:Blen);                                      % 提出并存储B的数据
    pos      = pos + Wlen + Blen;                                 % 将数据指针指向下一层
end
end