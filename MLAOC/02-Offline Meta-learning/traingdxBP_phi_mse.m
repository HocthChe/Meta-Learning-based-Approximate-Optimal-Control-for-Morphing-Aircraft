% 该版本以MSE为损失函数

function [W_phi,B_phi,newLoss,newE2,gradLen] = traingdxBP_phi_mse(X,y,label,hnn_phi, hnn_h, tf_phi,tf_h,W_phi0,W_h0,B_phi0,B_h0)
%% ------变量预计算与参数设置-----------
maxStep       = 50;
goal          = 0.00001;
lr            = 0.01;                                                  % 学习率
lr_inc        = 1.05;                                                  % 学习率提升系数
lr_dec        = 0.7;                                                   % 学习率下降系数
alpha         = 1.0e-3;                                                  % 超参数
mc            = 0.9;                                                   % 动量                                               
min_grad      = 1.0e-5;                                                % 最小梯度
max_perf_inc  = 1.04;                                                  % 误差提升上限
inputNum_phi  = size(X,1);                                             % phi网络输入变量个数
sampleNum     = size(X,2);                                             % 样本个数
outNum_phi    = size(y,1);                                             % phi网络输出变量个数
nodeNum_phi   = [inputNum_phi,hnn_phi,outNum_phi];                             % phi网络每层的节点个数



%% ---------初始化WB-------------------                              
 W_phi = W_phi0;                                                                  % 初始化W,B
 W_h   = W_h0;
 B_phi = B_phi0;
 B_h   = B_h0;
 %% ---------开始训练--------------------
 for t = 1:maxStep   

    [py_phi,A_phi]  = predictBP(W_phi,B_phi,tf_phi,X);                              % phi网络预测值
    [E2,E]          = calMSE(y,py_phi);                                             % 计算误差
    [dTargetNa]     = calGrada(W_phi,A_phi,E,tf_phi);                               % 计算phi网络固定权重的梯度     
    layernumer      = size(A_phi,2);
    
    
    [py_h,A_h]      = predictBP(W_h,B_h,tf_h,A_phi{layernumer-1});                   % h网络预测值
    [C2,C]          = calCE(label,py_h);                                             % 计算交叉熵
    [dTargetNh]     = calGradh(W_h,A_h,C,tf_h);                                      % 计算h网络固定权重的梯度     
    inputNum_h      = size(A_phi{layernumer-1},1);                                   % h网络输入变量个数
    outNum_h        = size(py_h,1);                                                  % h网络输出变量个数
    nodeNum_h       = [inputNum_h,hnn_h,outNum_h];                                   % h网络每层的节点个数

    [gW,gB]         = calGrad(W_phi,A_phi,tf_phi,dTargetNa,dTargetNh,alpha);         % 计算梯度
    Loss            = E2-alpha*C2;                                                   % 计算总损失

    %-------检查是否达到退出条件----------                         
    gradLen         = calGradLen(gW,gB);                                          % 计算梯度值
    % 如果误差已达要求，或梯度过小,则退出训练                      
    if (E2-alpha*C2) < goal   || gradLen <= min_grad                          
        break;                                                     
    end                                                            
	% 计算本次的迭代量                                             
    WB              = encodeNetParam(W_phi,B_phi);                                % 将W_phi,B_phi内层权重转成向量
    gWB             = encodeNetParam(gW,gB);                                      % 将gW,gB转成向量
    if(t==1)                                                                      % 如果是首轮迭代
        dWB = lr*gWB;                                                             % 则初始化动量
    end                                                            
    dWB   = mc*dWB + (1-mc)*lr*gWB;                                               % 本轮的动量为上次的动量与本次动量加权
	% 计算新解及其误差                                             
    newWB                = WB + dWB;                                              % 计算新解
    [newW_phi,newB_phi]  = decodeNetParam(newWB,nodeNum_phi,W_phi0,B_phi0);       % 将新解从向量形式转换回网络结构形式
    [newPy_phi,newA_phi] = predictBP(newW_phi,newB_phi,tf_phi,X);                 % 计算新解的phi网络预测值
    newE2                = calMSE(y,newPy_phi);                                           % 计算新解的phi网络误差
	[newPy_h]            = predictBP(W_h,B_h,tf_h,newA_phi{layernumer-1});                            % 计算新解的h网络预测值
    [newC2]              = calMSE(label,newPy_h);                                             % 计算新解的h网络误差															   
	newLoss              = newE2-alpha*newC2;                                             % 计算新解总损失
    
    % 判断是否接受新解                                             
    if (newLoss/Loss) > max_perf_inc                                              % ----如果新解的误差上升太大-----
        lr  = lr*lr_dec;                                                          % 减小学习率
        dWB = lr*gWB;                                                             % 将动量更新为本次的梯度*学习率,因为只要学习率足够小,误差就能下降
    else                                                                          % ----如果新解的误差下降或上升不太大-----
        if (newLoss < Loss)                                                       % 如果误差有所下降
            lr = lr*lr_inc;                                                       % 则提升学习率,加快迭代速度
        end                                                        
		% ---接受新解---                                           
        W_phi = newW_phi;                                                                 % 更新权重W
        B_phi = newB_phi;                                                                 % 更新阈值B
    end

 end

end
%% ------误差计算函数-----------------
function [E2,E] = calMSE(y,py_phi)                                 % 计算误差
% 用于计算误差，E返回向量，用于计算梯度                            
% E2则是均方误差，用于度量y与y0的误差大小                          
e  = y - py_phi;                                                   % 计算各个样本的误差
E  = 2*e/length(y(:));                                             % 样本的误差梯度，用于后续梯度的计算
E2 = sum(sum(e.*e))/length(y(:));                                  % 均方差
end                                                               


% ------交叉熵函数-----------------
function [C2,C] = calCE(label,py_h)                                    
% 用于计算交叉熵和返回向量                                                      
c  = label - py_h;                                                   % 计算各个样本的误差
C  = 2*c/length(label(:));                                             % 样本的误差梯度，用于后续梯度的计算
C2 = sum(sum(c.*c))/length(label(:));
end    

%% -------phi固定网络梯度计算函数-------------
% 计算固定梯度
function  [dTargetNa] = calGrada(W_phi,A_phi,E,tf)
layerNum = size(A_phi,2);                                              % 网络层数
for i = layerNum-1 : -1 : layerNum-2                                   % 计算第i层到i+1层的权值梯度,
     % --------计算目标层节点值的梯度------------ 
     targetTF  = tf{i};                                                % 目标层的激活函数
     targetA   = A_phi{i+1};                                           % 目标层的激活值
     if(strcmp(targetTF,'purelin'))                                    % 根据节点的激活函数，计算节点的激活导数
         dA = ones(size(targetA));                 
     elseif(strcmp(targetTF,'tansig'))             
         dA = 1-targetA.*targetA;                  
     elseif(strcmp(targetTF,'poslin'))
         dA = double(targetA > 0); 
     end                                           
    %计算后一层的节点梯度                          
    if i == layerNum-1                              % 如果是最后一层
        dTargetNa = E.*dA;                          % 直接计算节点梯度
    else                                            % 否则
        dTargetNa = W_phi{i+1,i+2}'*dTargetNa.*dA;       % 使用递推公式计算
    end                 
end
end



%% -------h网络固定梯度计算函数-------------

function  [dTargetNh]     = calGradh(W_h,A_h,C,tf_h)
layerNum = size(A_h,2);                              % 网络层数
%-----逐层计算梯度--------                         
for i = layerNum-1 : -1 : 1                        % 计算第i层到i+1层的权值梯度,
     % --------计算目标层节点值的梯度------------ 
     targetTF  = tf_h{i};                            % 目标层的激活函数
     targetA   = A_h{i+1};                           % 目标层的激活值
     if(strcmp(targetTF,'purelin'))                % 根据节点的激活函数，计算节点的激活导数
         dA = ones(size(targetA));                 
     elseif(strcmp(targetTF,'tansig'))             
         dA = 1-targetA.*targetA;                  
     elseif(strcmp(targetTF,'poslin'))
         dA = double(targetA > 0); 
     end                                           
    %计算后一层的节点梯度                          
    if i == layerNum-1                             % 如果是最后一层
        dTargetNh = C.*dA;                          % 直接计算节点梯度
    else                                           % 否则
        dTargetNh = W_h{i+1,i+2}'*dTargetNh.*dA;       % 使用递推公式计算
    end                                                

end
targetA   = A_h{1};
dA = ones(size(targetA));
dTargetNh = W_h{1,2}'*dTargetNh.*dA;
end

%% 计算phi网络的梯度
function  [gw,gb] = calGrad(W_phi,A_phi,tf_phi,dTargetNa,dTargetNh,alpha)
layerNum = size(A_phi,2);                              % 网络层数
gw       = cell(layerNum,layerNum);                    % 初始化权重梯度
dTargetN = dTargetNa-alpha*dTargetNh;
i        = layerNum-2;
gw{i,i+1} = dTargetN* A_phi{i}';                   % 计算权重的梯度
gb{i+1}   = sum(dTargetN,2);                   % 计算阈值的梯度
%-----逐层计算梯度--------                         
for i = layerNum-3 : -1 : 1                            % 计算第i层到i+1层的权值梯度,
     % --------计算目标层节点值的梯度------------ 
     targetTF  = tf_phi{i};                               % 目标层的激活函数
     targetA   = A_phi{i+1};                           % 目标层的激活值
     if(strcmp(targetTF,'purelin'))                    % 根据节点的激活函数，计算节点的激活导数
         dA = ones(size(targetA));                 
     elseif(strcmp(targetTF,'tansig'))             
         dA = 1-targetA.*targetA;                  
     elseif(strcmp(targetTF,'poslin'))
         dA = double(targetA > 0); 
     end                                           
    %计算后一层的节点梯度                          
                                        
        dTargetN = W_phi{i+1,i+2}'*dTargetN.*dA;       % 使用递推公式计算
                                               
    %计算权重阈值梯度                              
    gw{i,i+1} = dTargetN* A_phi{i}';                   % 计算权重的梯度
    gb{i+1}   = sum(dTargetN,2);                   % 计算阈值的梯度
end
end


%% ----梯度长度计算--------------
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



%% ------将网络的所有参数转为向量-----
function X = encodeNetParam(W,B)
X        = [];                                                    % 初始化X
layerNum = size(W,1);                                             % 网络层数

 % 将每层的权值和阈值合并到向量中
for i = 1 : layerNum - 2       
    curW = W{i,i+1};                                              % 提出当前层的权重 
    X    =  [X;B{i+1};curW(:)];                                   % 将权重转为向量后,与B一起存到X中
end
end

%% --------将向量X解码成网络的参数W,B-----------
function [W,B] = decodeNetParam(X,nodeNum_phi,W_phi0,B_phi0) 
layerNum = size(nodeNum_phi,2);                                           % 网络层数
W        = cell(layerNum,layerNum);                                       % 初始化W
B        = cell(1,layerNum);                                              % 初始化B
pos      = 1;                                                             % 初始化数据指针
for i = 1 : layerNum-2                                                    % 将每层的权值和阈值合并到向量中
    Wlen     = nodeNum_phi(i)*nodeNum_phi(i+1);                           % 当前层W的参数个数
    Blen = nodeNum_phi(i+1);                                              % 目标层B的参数个数
    data    = X(pos:pos+Wlen+Blen-1);                                     % 从X中读取本层参数的数据
    W{i,i+1} = reshape(data(Blen+1:end),nodeNum_phi(i+1),nodeNum_phi(i)); % 提出W的数据,转为矩阵后存到W中
    B{i+1}   = data(1:Blen);                                              % 提出并存储B的数据
    pos      = pos + Wlen + Blen;                                         % 将数据指针指向下一层
end
W{layerNum-1,layerNum} =  W_phi0{layerNum-1,layerNum};                    % 最后一层权重固定
B{layerNum} =  B_phi0{layerNum};
end