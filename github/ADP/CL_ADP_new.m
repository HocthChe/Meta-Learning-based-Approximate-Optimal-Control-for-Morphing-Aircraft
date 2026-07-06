% 2025/04/13 Use the newly trained domain-adversarial simplified-structure network
% 2025/04/24 Collect online data
% 2026/01/19 Record the total integral error
clear; 
close all;
global m g   Ix Iy Iz  rho qbar Ma   Ca S Td a xi_b


%% Load the shared representation function
%  load('weight_new.mat')
 %load('weight.mat')
% load('weight_new_20250416.mat')
 load('weight_SSML.mat')

% tf      = {'poslin','poslin', 'poslin','purelin','purelin'};
% tf      = {'tansig','tansig','tansig', 'purelin','purelin'};
tf      = {'poslin','poslin', 'purelin','purelin'};

W       = cellfun(@(x) x * 1, W_phi, 'UniformOutput', false);
B       = B_phi;
%%
m = 1247;          % Mass (kg)
g = 9.8;           % Gravitational acceleration
Ix=1420.9;         % Roll moment of inertia (kg.m^2)
Iy=4067.5;         % Pitch moment of inertia (kg.m^2)
Iz=4786.0;         % Yaw moment of inertia (kg.m^2)
Td=21.3;           % Thrust coefficient (N/%)




Ca = 1.74;         % Mean wing geometric chord (m)
S  = 17.09;        % Wing reference area (m^2)
Ta = 0.005*eye(25);   
Kx  = 10*eye(5);
ka = 0.003;
Bja = [];
% W1 = zeros(45,10); W1(:,1) = ones(1,45)'; % W1(:,1) = W1(:,1)/sum(W1(:,1));
Nt    = 12000;
xs    = zeros(5,Nt);
xn    = zeros(5,Nt);
hatxs = zeros(5,Nt);
xee   = zeros(5,Nt);
fk    = zeros(5,Nt);
fa    = zeros(5,Nt);
u     = zeros(2,Nt);
un    = zeros(2,Nt);
y     = zeros(1,Nt);
axi   = zeros(25,Nt);
cost  = zeros(1,Nt);
xxi   = zeros(1,Nt);xxi(1)=0;
dt    = 0.01;
tt    = zeros(1,Nt);tt(1) = 0;
Wc    = zeros(20,Nt);
Wa    = zeros(20,Nt);
Gamma = zeros(20,20,Nt);
delta = zeros(1,Nt);
Omega = zeros(20,Nt);
rou   = zeros(1,Nt);
e  = zeros(1,Nt);
%% LPV linearization
syms x1 x2 x3 x4 x5 xi_b;
xe    = [40;-0.0546*(xi_b)^3+0.1626*(xi_b)^2-0.2282*xi_b+0.1655;
        -0.0546*(xi_b)^3+0.1626*(xi_b)^2-0.2282*xi_b+0.1655;
        0;5000];
ur    = [0.0071*(xi_b)^3-0.0254*(xi_b)^2-0.0969*xi_b-0.2687;
        -31.4718*(xi_b)^3+79.9797*(xi_b)^2-75.5495*xi_b+54.9813];

x     = [x1;x2;x3;x4;x5];                                                   %x

V     = x1+xe(1);                                                           %x+xr
alpha = x2+xe(2);
theta = x3+xe(3);
q     = x4+xe(4);
h     = (x5+xe(5))/1000;
a     = 20.0468*sqrt(288.15-6.5*h);                                         % Speed of sound
Ma    = V/a;                                                                % Mach number
rho   = 1.225*((1-h/44.3308)^4.2559);                                       % Air density
qbar  = 0.5*rho*(V)^2;                                                      % Dynamic pressure
% Aerodynamic parameters
CL_a0 = 0.0098*Ma+0.4890*xi_b+0.3340;
CL_a  = -0.0001*h-1.0597*Ma+6.0872*xi_b+5.9792;
CL_de = -0.0013*h+0.0316*Ma+0.4099;
CL_q  = 0.8710*Ma+5.1386*xi_b+9.6995;

CD_a0 = 0.0005*h-0.0277*Ma+0.0142*xi_b+0.0288;
CD_a  = 0.0001*h+0.0325*Ma+0.0906*xi_b+0.1883;
CD_a2 = -0.0011*h-1.2434*Ma+0.1408*xi_b+2.1775;

CM_a0 = -0.0001*h+0.0031*Ma-0.2436*xi_b+0.0121;
CM_a  = -0.0001*h-0.0922*Ma-1.4954*xi_b-1.6444;
CM_d  = 0.0030*h-0.1256*Ma-0.9766;
CM_q  = -0.6857*Ma-1.0762*xi_b-18.1012;

f     = [(-1/m)*qbar*S*(CD_a0+CD_a*alpha+CD_a2*alpha*alpha)-g*sin(theta-alpha);
        (-1/(m*V))*qbar*S*(CL_a0+CL_a*alpha+CL_q*(Ca/(2*V)*q))+q+g/V*cos(theta-alpha);
        q;
        (1/Iy)*qbar*S*Ca*(CM_a0+CM_a*alpha+CM_q*(Ca/(2*V)*q));
        V*sin(theta-alpha)];%f(x+xr)
gfun  = [0 1/m*Td*cos(alpha);
        (-1/(m*V))*qbar*S*CL_de (-1/(m*V))*Td*sin(alpha);
        0 0;
        (1/Iy)*qbar*S*Ca*CM_d 0;
        0 0];%g(x+xr)

f_equ1 = f+gfun*ur; %f(x+xr)+g(x+xr)ur

fei   = [x1^2;x1*x2;x1*x3;x1*x4;x1*x5;
       x2^2;x2*x3;x2*x4;x2*x5;
       x3^2;x3*x4;x3*x5;
       x4^2;x4*x5;
       x5^2;
       x1^3;x2^3;x3^3;x4^3;x5^3];
fei_x_jac = jacobian(fei,x);
f_handle          = matlabFunction(f,'Vars',{x1,x2,x3,x4,x5,xi_b});
g_handle          = matlabFunction(gfun,'Vars',{x1,x2,x3,x4,x5,xi_b});
ur_handle         = matlabFunction(ur,'Vars',{xi_b});
fei_x_jac_handle  = matlabFunction(fei_x_jac,'Vars',{x1,x2,x3,x4,x5});

xn(:,1)      = [35;0.01;0.01;0;4980];
xee(:,1)     = double(subs(xe,{xi_b},1));
xs(:,1)      = xn(:,1)-xee(:,1);
hatxs(:,1)   = xn(:,1)-xee(:,1);
%hatxs(:,1)   = [0;0;0;0;0];
axi(:,1)     = 0.1*ones(25,1)+1e-4*linspace(-1,1,25)';
% Wa(:,1)      = 0*ones(20,1);
% Wc(:,1)      = 0*ones(20,1);
Gamma(:,:,1) = 20*eye(20);
M            = zeros(25,1);
Phi          = [];
mm           = 0;
p1           = 0;
p            = [];
Ns           = 50;
Q            = [2 0 0 0 0; 0 2000 0 0 0; 0 0 2000 0 0;0 0 0 2000 0;0 0 0 0 2];
R            = [500 0;0 5.07];
Rinv         = inv(R);
nu           = 0.0005;
etac1        = 3e-7;
etac2        = 1e-7;
etaa1        = 0.5;
etaa2        = 0.001;
beta         = 0.001;

GammaMin     = 1e-4;
GammaMax     = 200;

beScale      = [6;0.10;0.10;0.08;30];
beLevels     = [-1 -0.5 0.5 1];
bePairSigns  = [1 1;1 -1;-1 1;-1 -1];
beCandidatePoints = zeros(5,0);
for beDim = 1:5
    for beLevel = beLevels
        bePoint             = zeros(5,1);
        bePoint(beDim)      = beLevel*beScale(beDim);
        beCandidatePoints   = [beCandidatePoints bePoint];
    end
end
for beDim1 = 1:4
    for beDim2 = beDim1+1:5
        for beSignIdx = 1:size(bePairSigns,1)
            bePoint             = zeros(5,1);
            bePoint(beDim1)     = bePairSigns(beSignIdx,1)*beScale(beDim1);
            bePoint(beDim2)     = bePairSigns(beSignIdx,2)*beScale(beDim2);
            beCandidatePoints   = [beCandidatePoints bePoint];
        end
    end
end
rng(1);
beCandidatePoints = [beCandidatePoints diag(beScale)*(2*rand(5,80)-1)];
beCandidatePoints = unique(beCandidatePoints','rows')';
beCandidateCount  = size(beCandidatePoints,2);
Nbe               = min(50,beCandidateCount);
beLambdaTol       = 1e-8;
beLambdaMin       = zeros(1,Nt);
beRank            = zeros(1,Nt);

%% Load initial weights
load('W.mat')% Load K
Wa(:,1)=1.003*Wa(:,1);
Wc(:,1)=Wa(:,1);

e(1)=norm(xs(:,1),2);
%%
for k = 2:Nt
 f_x               = double(f_handle(xs(1,k-1),xs(2,k-1),xs(3,k-1),xs(4,k-1),xs(5,k-1),xxi(k-1)));%f(x+xr) ;
 g_x               = double(g_handle(xs(1,k-1),xs(2,k-1),xs(3,k-1),xs(4,k-1),xs(5,k-1),xxi(k-1)));%g(x+xr)
 ue                = double(ur_handle(xxi(k-1)));%ue
 fei_1             = double(fei_x_jac_handle(xs(1,k-1),xs(2,k-1),xs(3,k-1),xs(4,k-1),xs(5,k-1)));%\delta(x)
 
 fk(:,k-1)         = f_x+g_x*ue;%f(x+xr)+g(x+xr)*ur
 u(:,k-1)          = -0.5*Rinv*g_x'*fei_1'*Wa(:,k-1);
 un(:,k-1)         = u(:,k-1)+ue; %un=u+ue;

 % Neural network prediction
[pyj,Aj]           = predictBP(W,B,tf,xs);                                                      %\phi(x(0))
%Aj5                = Aj{4}';
Phi                = [Phi Aj{4}(:,k-1)];


% Maximum singular value algorithm
if mm==1        
        if p1==0
           S=Phi(:,k-1);p1=p1+1; p=[p k-1]; l=p1;
        end
        if p1>=1 && ((Phi(:,k-1)-S(:,l))'*(Phi(:,k-1)-S(:,l)))/(Phi(:,k-1)'*Phi(:,k-1))>0.001
            if p1<Ns
                S=[S Phi(:,k-1)];p=[p k-1];p1=p1+1; l=p1;
            else
                T=S; S_old=min(svd(S'));
                for j=1:Ns
                    S(:,j)=Phi(:,k-1); S_new(j)=min(svd(S')); S=T;
                end
                [S_newmax,index]=max(S_new); l=index;
                if S_newmax>S_old
                   S(:,index)=Phi(:,k-1);
                end
                p(index)=k-1;
            end
        end
        mm=0;
 end   
    mm=mm+1;

% Stack condition is satisfied
if p1==50
   ST=S';
    for j=1:50
        Bj                 = blkdiag(ST(j,:),ST(j,:),ST(j,:),ST(j,:),ST(j,:)); 
        Bja                = [Bja Bj'*(fk(:,p(j))-Bj*axi(:,p(j)))];
    end
    M                      = sum(Bja,2);
end
 

%[py0,A]           = predictBP(W,B,tf,xs(:,k-1));                                                      %\phi(x(0))
%  A5                = A{5}';
A5                =  Aj{4}(:,k-1)';
Ba(:,:,k-1)       = blkdiag(A5(1,:),A5(1,:),A5(1,:),A5(1,:),A5(1,:));   

% State
Ac                = fk(:,k-1)+g_x*u(:,k-1);
xs(:,k)           = xs(:,k-1)+Ac*dt;
e(k)              = norm(xs(:,k),2);
cost(k)           = cost(k-1)+norm(xs(:,k),2)*dt;

% Estimator and identification parameter update
axi(:,k)          = axi(:,k-1) +dt*(Ta* Ba(:,:,k-1)'*(xs(:,k-1)-hatxs(:,k-1))+Ta*ka*M);
fa(:,k-1)         = Ba(:,:,k-1)*axi(:,k-1);
Ax                = fa(:,k-1)+g_x*u(:,k-1)+Kx*(xs(:,k-1)-hatxs(:,k-1));
hatxs(:,k)        = hatxs(:,k-1)+Ax*dt;

% Actor and critic network weight update
delta(k-1)        = u(:,k-1)'*R*u(:,k-1)+xs(:,k-1)'*Q*xs(:,k-1)+Wc(:,k-1)'*fei_1*(Ba(:,:,k-1)*axi(:,k-1)+g_x*u(:,k-1));
Omega(:,k-1)      = fei_1*(Ba(:,:,k-1)*axi(:,k-1)+g_x*u(:,k-1));
rou(k-1)          = 1+nu*Omega(:,k-1)'*Gamma(:,:,k-1)*Omega(:,k-1);
beTauPool         = zeros(20,beCandidateCount);
beDeltaPool       = zeros(1,beCandidateCount);
beRhoPool         = zeros(1,beCandidateCount);
beActorPool       = zeros(20,beCandidateCount);
[~,AbePool]       = predictBP(W,B,tf,beCandidatePoints);
for beIdx = 1:beCandidateCount
    xbe           = beCandidatePoints(:,beIdx);
    fei_be        = double(fei_x_jac_handle(xbe(1),xbe(2),xbe(3),xbe(4),xbe(5)));
    g_be          = double(g_handle(xbe(1),xbe(2),xbe(3),xbe(4),xbe(5),xxi(k-1)));
    A5_be         = AbePool{4}(:,beIdx)';
    Ba_be         = blkdiag(A5_be(1,:),A5_be(1,:),A5_be(1,:),A5_be(1,:),A5_be(1,:));
    u_be          = -0.5*Rinv*g_be'*fei_be'*Wa(:,k-1);
    Omega_be      = fei_be*(Ba_be*axi(:,k-1)+g_be*u_be);
    delta_be      = u_be'*R*u_be+xbe'*Q*xbe+Wc(:,k-1)'*Omega_be;
    rou_be        = 1+nu*Omega_be'*Gamma(:,:,k-1)*Omega_be;
    Gsigma_be     = fei_be*g_be*Rinv*g_be'*fei_be';
    beTauPool(:,beIdx)    = Omega_be;
    beDeltaPool(beIdx)    = delta_be;
    beRhoPool(beIdx)      = rou_be;
    beActorPool(:,beIdx)  = Gsigma_be'*Wa(:,k-1)*(Omega_be'*Wc(:,k-1))/(4*rou_be);
end
beTauNorm        = beTauPool./repmat(sqrt(max(beRhoPool,eps)),20,1);
[~,~,bePerm]     = qr(beTauNorm,'vector');
beSelectedIdx    = bePerm(1:Nbe);
beSelectedTauNorm = beTauNorm(:,beSelectedIdx);
beGram           = beSelectedTauNorm*beSelectedTauNorm'/Nbe;
beGram           = (beGram+beGram')/2;
beLambdaMin(k-1) = min(eig(beGram));
beRank(k-1)      = rank(beSelectedTauNorm,beLambdaTol);
beCriticEx       = beTauPool(:,beSelectedIdx)*(beDeltaPool(beSelectedIdx)'./beRhoPool(beSelectedIdx)')/Nbe;
beActorEx        = sum(beActorPool(:,beSelectedIdx),2)/Nbe;
Wc(:,k)          = Wc(:,k-1)+dt*(-etac1*Gamma(:,:,k-1)*Omega(:,k-1)*delta(k-1)/rou(k-1)-etac2*Gamma(:,:,k-1)*beCriticEx);
GammaUpdateOn    = double(norm(Gamma(:,:,k-1))>=GammaMin && norm(Gamma(:,:,k-1))<=GammaMax);
Gamma(:,:,k)     = Gamma(:,:,k-1)+dt*(beta*Gamma(:,:,k-1)-etac1*GammaUpdateOn*Gamma(:,:,k-1)*Omega(:,k-1)*Omega(:,k-1)'*Gamma(:,:,k-1)/rou(k-1));
Gamma(:,:,k)     = (Gamma(:,:,k)+Gamma(:,:,k)')/2;
if norm(Gamma(:,:,k))>GammaMax
    Gamma(:,:,k) = Gamma(:,:,k)*GammaMax/norm(Gamma(:,:,k));
end
Gsigma           = fei_1*g_x*Rinv*g_x'*fei_1';
beActorOnline    = Gsigma'*Wa(:,k-1)*(Omega(:,k-1)'*Wc(:,k-1))/(4*rou(k-1));
Wa(:,k)          = Wa(:,k-1)+dt*(-etaa1*(Wa(:,k-1)-Wc(:,k-1))-etaa2*Wa(:,k-1)+etac1*beActorOnline+etac2*beActorEx);
%Wa(:,k)           = Wa(:,k-1);

%
tt(k)             = tt(k-1)+dt;
xxi(k)            = xi(tt(k));
Bja               = [];

% xn = x + xe
xee(:,k)        = double(subs(xe,{xi_b},1));
xn(:,k)         = xs(:,k)+xee(:,k);
end   
ue                = double(ur_handle(xxi(k-1)));%ue
u(:,k)            = -0.5*Rinv*g_x'*fei_1'*Wa(:,k);
un(:,k)           = u(:,k)+ue;

f_x               = double(f_handle(xs(1,k),xs(2,k),xs(3,k),xs(4,k),xs(5,k),xxi(k)));%f(x+xr) ;
g_x               = double(g_handle(xs(1,k),xs(2,k),xs(3,k),xs(4,k),xs(5,k),xxi(k)));%g(x+xr)
%ue                = double(subs(ur,{xi_b},xxi(k)));
fk(:,k)           = f_x+g_x*ue;%f(x+xr)+g(x+xr)*ur

[py0,A]           = predictBP(W,B,tf,xs(:,k));                                                      %\phi(x(0))
A5                = A{4}';
Ba(:,:,k)         = blkdiag(A5(1,:),A5(1,:),A5(1,:),A5(1,:),A5(1,:)); 
fa(:,k)           = Ba(:,:,k)*axi(:,k);

save('data_online','xs','fk')


%% Plotting
figure(1)
subplot(6,4,[1,2,5,6])
plot(tt,xs(1,:),tt,hatxs(1,:));
grid;


subplot(6,4,[3,4,7,8])
plot(tt,xs(2,:),tt,hatxs(2,:));
grid;


subplot(6,4,[9,10,13,14])
plot(tt,xs(3,:),tt,hatxs(3,:));
grid;


subplot(6,4,[11,12,15,16])
plot(tt,xs(4,:),tt,hatxs(4,:));
grid;


subplot(6,4,[18,19,22,23])
plot(tt,xs(5,:),tt,hatxs(5,:));
grid;

%%
figure (2)
subplot(3,1,1)
plot(tt,u(1,:));
ylabel('\delta_e/(^。)','Fontname', 'simfang','FontSize',12);
hold on;
grid;


subplot(3,1,2)
plot(tt,u(2,:));
ylabel('\delta_t/%','Fontname', 'simfang','FontSize',12);
hold on;
grid;

subplot(3,1,3)
plot(tt,xxi(:));
xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('\xi','Fontname', 'simfang','FontSize',12);
hold on;
grid;
%%
figure(3)
subplot(6,4,[1,2,5,6])
plot(tt,xs(1,:),tt,0*ones(1,Nt),'--');
% xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('V/(m/s)','Fontname', 'simfang','FontSize',12);
grid;


subplot(6,4,[3,4,7,8])
plot(tt,xs(2,:)*57.295779513,tt,0*ones(1,Nt),'--');
% xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('\alpha/(^。)','Fontname', 'simfang','FontSize',12);
grid;


subplot(6,4,[9,10,13,14])
plot(tt,xs(3,:)*57.295779513,tt,0*ones(1,Nt),'--');
% xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('\theta/(^。)','Fontname', 'simfang','FontSize',12);
grid;


subplot(6,4,[11,12,15,16])
plot(tt,xs(4,:)*57.295779513,tt,0*ones(1,Nt),'--');
% xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('q/((^。)/s)','Fontname', 'simfang','FontSize',12);
grid;


subplot(6,4,[18,19,22,23])
plot(tt,xs(5,:),tt,0*ones(1,Nt),'--');
 xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('h/m','Fontname', 'simfang','FontSize',12);
grid;
%%
figure(4)
subplot(6,4,[1,2,5,6])
plot(tt,xn(1,:),tt,40*ones(1,Nt),'--');
% xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('V/(m/s)','Fontname', 'simfang','FontSize',12);
grid;


subplot(6,4,[3,4,7,8])
plot(tt,xn(2,:),tt,xee(2,k)*ones(1,Nt),'--');
% xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('\alpha/(red)','Fontname', 'simfang','FontSize',12);
grid;


subplot(6,4,[9,10,13,14])
plot(tt,xn(3,:),tt,xee(3,k)*ones(1,Nt),'--');
% xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('\theta/(rad)','Fontname', 'simfang','FontSize',12);
grid;


subplot(6,4,[11,12,15,16])
plot(tt,xn(4,:),tt,xee(4,k)*ones(1,Nt),'--');
% xlabel('t/s','Fontname','simfang','FontSize',12);0.
ylabel('q/((rad)/s)','Fontname', 'simfang','FontSize',12);
grid;


subplot(6,4,[18,19,22,23])
plot(tt,xn(5,:),tt,5000*ones(1,Nt),'--');
 xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('h/m','Fontname', 'simfang','FontSize',12);
grid;
%%
figure (5)
subplot(2,1,1)
plot(tt,un(1,:));
ylabel('\delta_e/(rad)','Fontname', 'simfang','FontSize',12);
hold on;
grid;


subplot(2,1,2)
plot(tt,un(2,:));
xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('\delta_t/%','Fontname', 'simfang','FontSize',12);
hold on;
grid;

%%
figure (6)
plot(tt,xxi(:));
xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('\xi','Fontname', 'simfang','FontSize',12);
hold on;
grid;

figure (7)
plot(tt,e(:));
xlabel('t/s','Fontname','simfang','FontSize',12);
ylabel('\xi','Fontname', 'simfang','FontSize',12);
hold on;
grid;

%%
save('data_e2','e')
