% -------BP的预测函数(返回预测值，和每层的激活值)------
function [y,A] = predictBP(W,B,tf,X)%计算各个神经元的值
ln = size(W,2);            % 网络层数
sn = size(X,2);            % 样本个数
A  = cell(1,ln);           % 初始化神经元激活值(每个神经元的值）

% 计算第1层的值
A{1} = X;           % 第1层的值就是输入

% 逐层计算激活值
for i = 2 : ln
    curTF = tf{i-1};%判断激活函数类型
    N = W{i-1,i}*A{i-1}+repmat(B{i},1,sn);
    if(strcmp(curTF,'purelin'))
        A{i} = N;
    elseif(strcmp(curTF,'tansig'))
        A{i} = tansig(N);
    elseif(strcmp(curTF,'poslin'))
        A{i} = poslin(N);   
    end
end

% 计算网络的输出
y = A{ln} ; % 网络的输出就是最后一层的值
end