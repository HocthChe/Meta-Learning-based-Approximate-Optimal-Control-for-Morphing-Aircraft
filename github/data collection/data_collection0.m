%%
%收集的数据为f(x+xe)+g(x+xe)ue

clear; 
close all;
global m g   Ix Iy Iz  rho qbar Ma   Ca S Td a xi_b


m = 1247;          %质量
g = 9.8;     
Ix=1420.9;         %滚动转动惯量
Iy=4067.5;         %俯仰转动惯量
Iz=4786.0;         %偏航转动惯量
Td=21.3;           %推力系数




Ca= 1.74;         %机翼平均几何弦长
S = 17.09;        %机翼参考面积
xi_b=0;
x_data = [];
f_data = [];

% W1 = zeros(45,10); W1(:,1) = ones(1,45)'; % W1(:,1) = W1(:,1)/sum(W1(:,1));
Nt = 30000;
xs = zeros(5,Nt);
xx = zeros(5,Nt);
u  = zeros(2,Nt);
uu  = zeros(2,Nt);

fk = zeros(5,Nt);
dt = 0.01;
tt = zeros(1,Nt);tt(1) = 0;
%% 平衡点
xe = [40;-0.0546*(xi_b)^3+0.1626*(xi_b)^2-0.2282*xi_b+0.1655;
    -0.0546*(xi_b)^3+0.1626*(xi_b)^2-0.2282*xi_b+0.1655;
    0;5000];
ue=[0.0071*(xi_b)^3-0.0254*(xi_b)^2-0.0969*xi_b-0.2687;
    -31.4718*(xi_b)^3+79.9797*(xi_b)^2-75.5495*xi_b+54.9813];

%%
xs(:,1) = [20;0.16;0.16;0.001;4900]; % [alpha beta gamav wl wn wm]'
u(:,1) = [0;0];
uu(:,1) = ue;
for k = 2:Nt
      
%     u(:,k-1) = [0;0];   
    V = xs(1,k-1);                                %x(x+xr)
    alpha = xs(2,k-1);
    theta = xs(3,k-1);
    q = xs(4,k-1);
    h = xs(5,k-1)/1000;
    xx(:,k-1) = [xs(1,k-1)-xe(1);xs(2,k-1)-xe(2);xs(3,k-1)-xe(3);xs(4,k-1)-xe(4); xs(5,k-1)-xe(5)];
    a=20.0468*sqrt(288.15-6.5*(h));                 %声速
    Ma=V/a;                                       %马赫数
    rho = 1.225*((1-(h)/44.3308)^4.2559);           %空气密度
    qbar = 0.5*rho*(V)^2;                         %动压
%气动参数
CL_a0=0.0098*Ma+0.4890*xi_b+0.3340;
CL_a=-0.0001*(h)-1.0597*Ma+6.0872*xi_b+5.9792;
CL_de=-0.0013*(h)+0.0316*Ma+0.4099;
CL_q=0.8710*Ma+5.1386*xi_b+9.6995;

CD_a0=0.0005*(h)-0.0277*Ma+0.0142*xi_b+0.0288;
CD_a=0.0001*(h)+0.0325*Ma+0.0906*xi_b+0.1883;
CD_a2=-0.0011*(h)-1.2434*Ma+0.1408*xi_b+2.1775;

CM_a0=-0.0001*(h)+0.0031*Ma-0.2436*xi_b+0.0121;
CM_a=-0.0001*(h)-0.0922*Ma-1.4954*xi_b-1.6444;
CM_d=0.0030*(h)-0.1256*Ma-0.9766;
CM_q=-0.6857*Ma-1.0762*xi_b-18.1012;

    
   f_x=[(-1/m)*qbar*S*(CD_a0+CD_a*alpha+CD_a2*alpha*alpha)-g*sin(theta-alpha);
   (-1/(m*V))*qbar*S*(CL_a0+CL_a*alpha+CL_q*(Ca/(2*V)*q))+q+g/V*cos(theta-alpha);
   q;
   (1/Iy)*qbar*S*Ca*(CM_a0+CM_a*alpha+CM_q*(Ca/(2*V)*q));
   V*sin(theta-alpha)];
   g_x=[0 1/m*Td*cos(alpha);
      (-1/(m*V))*qbar*S*CL_de (-1/(m*V))*Td*sin(alpha);
      0 0;
      (1/Iy)*qbar*S*Ca*CM_d 0;
      0 0];
   fk(:,k-1)=f_x+g_x*ue;%f(x+xr)+g(x+xr)ur
    Ac = fk(:,k-1)+g_x*u(:,k-1);
    xs(:,k) = xs(:,k-1)+Ac*dt;
    xx(:,k) = [xs(1,k)-xe(1);xs(2,k)-xe(2);xs(3,k)-xe(3);xs(4,k)-xe(4); xs(5,k)-xe(5)];
    u(:,k) = 0.3*[0.698132*(sin((k)/3000));90*(sin((k)/4000))]; 
    uu(:,k) = u(:,k)+ue;
    tt(k) = tt(k-1)+dt;
end
    V = xs(1,k);                                %x(x+xr)
    alpha = xs(2,k);
    theta = xs(3,k);
    q = xs(4,k);
    h = xs(5,k)/1000;
    xx(:,k-1) = [xs(1,k)-xe(1);xs(2,k)-xe(2);xs(3,k)-xe(3);xs(4,k)-xe(4); xs(5,k)-xe(5)];
    a=20.0468*sqrt(288.15-6.5*(h));                 %声速
    Ma=V/a;                                       %马赫数
    rho = 1.225*((1-(h)/44.3308)^4.2559);           %空气密度
    qbar = 0.5*rho*(V)^2;                         %动压
%气动参数
CL_a0=0.0098*Ma+0.4890*xi_b+0.3340;
CL_a=-0.0001*(h)-1.0597*Ma+6.0872*xi_b+5.9792;
CL_de=-0.0013*(h)+0.0316*Ma+0.4099;
CL_q=0.8710*Ma+5.1386*xi_b+9.6995;

CD_a0=0.0005*(h)-0.0277*Ma+0.0142*xi_b+0.0288;
CD_a=0.0001*(h)+0.0325*Ma+0.0906*xi_b+0.1883;
CD_a2=-0.0011*(h)-1.2434*Ma+0.1408*xi_b+2.1775;

CM_a0=-0.0001*(h)+0.0031*Ma-0.2436*xi_b+0.0121;
CM_a=-0.0001*(h)-0.0922*Ma-1.4954*xi_b-1.6444;
CM_d=0.0030*(h)-0.1256*Ma-0.9766;
CM_q=-0.6857*Ma-1.0762*xi_b-18.1012;

    
   f_x=[(-1/m)*qbar*S*(CD_a0+CD_a*alpha+CD_a2*alpha*alpha)-g*sin(theta-alpha);
   (-1/(m*V))*qbar*S*(CL_a0+CL_a*alpha+CL_q*(Ca/(2*V)*q))+q+g/V*cos(theta-alpha);
   q;
   (1/Iy)*qbar*S*Ca*(CM_a0+CM_a*alpha+CM_q*(Ca/(2*V)*q));
   V*sin(theta-alpha)];
   g_x=[0 1/m*Td*cos(alpha);
      (-1/(m*V))*qbar*S*CL_de (-1/(m*V))*Td*sin(alpha);
      0 0;
      (1/Iy)*qbar*S*Ca*CM_d 0;
      0 0];
   fk(:,k)=f_x+g_x*ue;%f(x+xr)+g(x+xr)ur
%%
figure(1)
subplot(5,1,1)
plot(tt,xx(1,:));
grid;

% figure(2)
subplot(5,1,2)
plot(tt,xx(2,:));
grid;

% figure(3)
subplot(5,1,3)
plot(tt,xx(3,:));
grid;

% figure(4)
subplot(5,1,4)
plot(tt,xx(4,:));
grid;

% figure(5)
subplot(5,1,5)
plot(tt,xx(5,:));
grid;

figure (2)
plot(tt,u(1,:));
hold on;
grid;

figure (3)
plot(tt,u(2,:));
hold on;
grid;

figure (4)
plot(tt,uu(1,:));
hold on;
grid;

figure (5)
plot(tt,uu(2,:));
hold on;
grid;

figure(6)
subplot(5,1,1)
plot(tt,fk(1,:));
grid;

% figure(2)
subplot(5,1,2)
plot(tt,fk(2,:));
grid;

% figure(3)
subplot(5,1,3)
plot(tt,fk(3,:));
grid;

% figure(4)
subplot(5,1,4)
plot(tt,fk(4,:));
grid;

% figure(5)
subplot(5,1,5)
plot(tt,fk(5,:));
grid;

 save('data_0','xx','fk')
