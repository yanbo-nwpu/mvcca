function [S,obj] = main_MVCCA(X,Y,dim,beta)
c=length(unique(Y));
V=length(X);
n=size(X{1},1);
lambda=2^10;%sc
zr=1e-11;

A=ones(n,n)/n-eye(n);

BB=0;
for i=1:V
    d(i)=size(X{i},2);
    A1=constructW_PKN(X{i},10);
    BB=BB+A1;
end
SS=(BB+BB')/2;
L=diag(sum(SS,2))-SS+eye(n)*eps;

[F, temp, ev]=eig1(L,c+1, 0);
F=F(:,2:c+1);
F = F./repmat(sqrt(sum(F.^2,2)),1,c);

S=SS./V;
sum_dim=sum(d);
reduced_d=dim;

W0 = orth(rand(sum_dim,reduced_d));
iter=20;
obj=zeros(iter,1);

W=cell(V,1);
count=1;
for i=1:V
    W{i,1}=W0(count:count+d(i)-1,:);
    count=count+d(i);
end
for t=1:iter
    gamma1 = -1;
    gamma2 = 1;
    count1=1;
    while abs(gamma2 - gamma1) > 1e-5
        % update alpha
        M=S-gamma2*A;
        for i=1:V
            Q{i,1}=X{i}*W{i};
            Q_ba(:,i)=reshape(Q{i,1},[],1);
            P{i,1}=M*Q{i,1};
            P_ba(:,i)=reshape(P{i,1},[],1);
        end
        PQ_ba=P_ba'*Q_ba;
        alpha = eig1(PQ_ba,1,1);

        % update W
        B_ba=[];
        for i=1:V
            B_ba=[B_ba,alpha(i)*X{i}];
        end
        W0=eig1(B_ba'*M*B_ba,reduced_d,1);
        W=cell(V,1);
        count=1;
        for i=1:V
            W{i,1}=W0(count:count+d(i)-1,:);
            count=count+d(i);
        end

        
        FW_sum=0;
        for i=1:V
            FW{i,1}=alpha(i)*X{i}*W{i};
            FW_sum=FW_sum+FW{i,1};
        end
        FW_sumT=FW_sum*FW_sum';
        gamma1 = gamma2;
        gamma2=sum(FW_sumT.*S,'all')/sum(FW_sumT.*A,'all');
        count1 = count1+1;
        if count1 > 10
            break;
        end
    end


    % update S
    R=FW_sumT./sum(FW_sumT.*A,'all');
    distance= pdist(F);
    K=lambda*squareform(distance.^2);
    U=K-R;
    for i =1:n
        x=EProjSimplex_new(-U(i,:)'/(2*beta));
        S(i,:)=x';
    end

    % updata F
    S=(S+S')/2;
    L=diag(sum(S,2))-S+eye(n)*eps;
    F_old=F;
    [F, temp3, ev]=eig1(L,c, 0);
    obj(t)=gamma2-beta*sum(S.^2,'all')+lambda*trace(F'*L*F);
    fprintf('iter:%d\n',t);

    fn1 = sum(ev(1:c));
    fn2 = sum(ev(1:c+1));
    if fn1 > zr
        lambda = 2*lambda;
    elseif fn2 < zr
        lambda = lambda/2;
        F = F_old;
    else
        break;
    end
end
end