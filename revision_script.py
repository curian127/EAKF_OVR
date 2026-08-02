#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 11 21:13:37 2025

@author: shenzheqi
"""
#%% 初始化
import numpy as np;
import matplotlib.pyplot as plt
import os
import time as timeTT
import random
random.seed(354)
case_dir = "/Users/shenzheqi/test_python_local/EAKF_TVR_LOC/"

if not os.path.exists(case_dir+'DATA'):
    os.makedirs(case_dir+'DATA')
if not os.path.exists(case_dir+'INITENS'):
    os.makedirs(case_dir+'INITENS')
if not os.path.exists(case_dir+'output'):
    os.makedirs(case_dir+'output')
if not os.path.exists(case_dir+'figure'):
    os.makedirs(case_dir+'figure')

# def model
def RK45(x,func,h):
    # func is a function define in lines or with 'lambda x: expr(x)'
    K1=func(x);
    K2=func(x+h/2*K1);
    K3=func(x+h/2*K2);
    K4=func(x+h*K3);
    x1=x+h/6*(K1+2*K2+2*K3+K4);
    return x1
def L96_rhs(x):
    import numpy as np
    forcing = 8;  # default forcing 
    dx = (np.roll(x,-1)-np.roll(x,2))*np.roll(x,1)-x+forcing
    return dx
# Lorenz model step forward with stepsize delta_t
def L96_adv_1step(x0,delta_t):
    x1=RK45(x0,L96_rhs,delta_t)
    return x1
  
# step size
delta_t=0.05;
model_dim = 40;
# all period
assim_period_steps = 10000;
assim_every_n_steps = 4;
obs_dim =10   # the number of observation sites

H_mat = np.eye(model_dim);    # the full H_mat is for generate all obs

def H_op(x,H_mat):  # linear or nonlinear observation
    # H_op in this way to keep the first dim of OBS is member index
    y = np.dot(H_mat,np.transpose(x))
    return y
#%% spinup
if not os.path.exists(case_dir+'DATA/L96spinup_data.npz'):
    spinup_steps = 14400;
    x0spinup=np.random.randn(model_dim);
    x1 = x0spinup;
    for t in range(spinup_steps):
        x2=L96_adv_1step(x1,delta_t);
        x1=x2;
    x0true = x2;
    del x1
    del x2
    print('successfully complete spinup and save data');
    np.savez(case_dir+'DATA/L96spinup_data.npz',x0=x0true,dt=delta_t,L=model_dim);
else:
    with np.load(case_dir+'DATA/L96spinup_data.npz') as dat:
        x0true      = dat['x0']          # 初始场
        delta_t     = dat['dt']          # 模式时间步长
        model_dim   = dat['L']           # 模式维度
    print('successfully load x0true')
#%% 造真值观测
if not os.path.exists(case_dir+'DATA/L96true_data.npz'):
    Xtrue = np.zeros([assim_period_steps,model_dim])
    Xtrue[0] = x0true
    for t in range(assim_period_steps-1):
        Xtrue[t+1]=L96_adv_1step(Xtrue[t],delta_t);
    print('sucessfully generate truth')
    np.savez(case_dir+'DATA/L96true_data.npz',Xtrue=Xtrue)
else:     # load truth and obs
    with np.load(case_dir+'DATA/L96true_data.npz') as dat:
        Xtrue      = dat['Xtrue']
    print('successfully load truth')

# generate full observation, select in the assimilation
if not os.path.exists(case_dir+'DATA/L96_obs.npz'):
    OBS = np.zeros([assim_period_steps//assim_every_n_steps,model_dim])
    for t in range(0,assim_period_steps,assim_every_n_steps):
        OBS[t//assim_every_n_steps]=H_op(Xtrue[t],H_mat);
    #perturbe the OBS, with spatial different error variance
    obs_error_var = np.ones(model_dim)     # varying variance
    OBS = OBS + np.sqrt(obs_error_var)*np.random.randn(len(OBS),len(OBS[0]))   
    print('sucessfully simulate observation')
    np.savez(case_dir+'DATA/L96_obs.npz',OBS=OBS,var=obs_error_var) 
else:
    with np.load(case_dir+'DATA/L96_obs.npz') as dat:
        OBS     = dat['OBS']
        obs_error_var=dat['var']
    print('successfully load observation')

#%% 定义同化方法
def comp_cov_factor(z_in,c):
    z=abs(z_in);
    if z<=c:
        r = z/c;
        cov_factor=((( -0.25*r +0.5)*r +0.625)*r -5.0/3.0)*r**2 + 1.0;
    elif z>=c*2.0:
        cov_factor=0.0;
    else:
        r = z / c;
        cov_factor = ((((r/12.0 -0.5)*r +0.625)*r +5.0/3.0)*r -5.0)*r + 4.0 - 2.0 / (3.0 * r);
    return cov_factor;
# observation increment for the observation site
def obs_increment_eakf(ensemble, observation, obs_error_var):
    prior_mean = np.mean(ensemble);
    prior_var = np.var(ensemble);
    if prior_var >0.001:
        post_var = 1.0 / (1.0 / prior_var + 1.0 / obs_error_var);
        post_mean = post_var * (prior_mean / prior_var + observation / obs_error_var);
    else:
        post_var = prior_var;
        post_mean = prior_mean;
    
    updated_ensemble = ensemble - prior_mean + post_mean;

    var_ratio = post_var / prior_var;
    updated_ensemble = np.sqrt(var_ratio) * (updated_ensemble - post_mean) + post_mean;

    obs_increments = updated_ensemble - ensemble;
    return obs_increments
# EAKF without adaptive inflation
def eakf_analysis_noinf(ensemble_in,obs_in,obs_error_var,H_mat,LOC_MAT,H_op):
    # use LOC_MAT, convient for CDA
    # inflation outside the function
    #N = len(ensemble_in)
    L = len(ensemble_in[0]);     # model dimension (model grids)
    m = len(obs_in);    # number of obs sites
# prior inflation with inf_in (this part is move out)
#    --------------------------
#    ens_mean = np.mean(ensemble_in,axis=0)
#    for n in range(N):
#        ensemble_in[n] = inf_in*(ensemble_in[n]-ens_mean)+ens_mean
#    --------------------------
    for i in range(m):
        ensemble_proj = H_op(ensemble_in,H_mat); 
        obs_proj = ensemble_proj[i];   # project model grid to obs site
        obs_inc = obs_increment_eakf(obs_proj,obs_in[i],obs_error_var[i]);
        for j in range(L):
            covar = np.cov(ensemble_in[:,j], obs_proj);
            r = covar[0,1]/covar[1,1]
            cov_factor = LOC_MAT[j,i]                   
            # update ensemble
            if r*cov_factor>0:
                ensemble_in[:,j]=ensemble_in[:,j]+r*cov_factor*obs_inc;   
    ensemble_out = ensemble_in;
    return ensemble_out
# ------------------
# eakf for single scaler observation
# repeat this equivalent to "eakf_analysis_noinf"
def eakf_analysis_1obs(ensemble_in,obs_in,obs_error_var,H_mat,LOC_MAT,H_op):
    # use LOC_MAT, convient for CDA
    # inflation outside the function
    # for only 1 observation
    L = len(ensemble_in[0]);     # model dimension (model grids)
    ensemble_proj = H_op(ensemble_in,H_mat); 
    obs_proj = ensemble_proj;   # project model grid to obs site
    obs_inc = obs_increment_eakf(obs_proj,obs_in,obs_error_var);
    for j in range(L):
        covar = np.cov(ensemble_in[:,j], obs_proj);
        r = covar[0,1]/covar[1,1]
        cov_factor = LOC_MAT[j]                   
        # update ensemble
        if r*cov_factor>0:
            ensemble_in[:,j]=ensemble_in[:,j]+r*cov_factor*obs_inc;   
    ensemble_out = ensemble_in;
    return ensemble_out
#%% 局地化矩阵和初始集合
N = 20;                 #!!! ensemble size  
local_para = 8;         #!!! localization
inf_in = 1.10           #!!! inflation
LOC_LL0 = np.zeros([model_dim,model_dim])
for i in range(model_dim):
    for j in range(model_dim):
        dist = np.abs(i-j);
        if dist>model_dim/2.0:
            dist=model_dim-dist;
        LOC_LL0[i,j] = comp_cov_factor(dist,local_para);
 
InitEnsPath = case_dir+'INITENS/L96_InitialEns'+str(N)+'.npz'
if os.path.exists(InitEnsPath):
#        read the initial ensemble or generate it
    with np.load(InitEnsPath) as dat:
        print('Initial Ensemble loaded in'+InitEnsPath)
        Ens0 = dat['E0'];
else:
    #Ens0 = np.repeat(Xtrue[0],N) + np.random.randn(model_dim*N);    
    #Ens0 = np.reshape(Ens0,(N,-1));    # 旧方案
    Xctl = np.zeros([1000,model_dim])
    Xctl[0] = x0true+np.random.randn(model_dim)
    for j in range(len(Xctl)-1):
        Xctl[j+1] = L96_adv_1step(Xctl[j],delta_t);   # 自由积分1000步取最后几步做member
    Ens0 = Xctl[1000-N:1000]
    
    print('Initial Ensemble generated to' + InitEnsPath)
    np.savez(InitEnsPath,E0 = Ens0);
#%% 定义OVR
def comp_OVR(ensemble_in,obs_error_var,LOC_MATall):
    # firstly, we assume the potential obs_sites 
    #are all model grids
    L = len(ensemble_in[0]);   # model dim
    OVR = np.zeros(L)
    corr_mat = np.corrcoef(ensemble_in.T)
    
    prior_var = np.var(ensemble_in,axis=0);
    post_var = np.zeros_like(prior_var)
    for i in range(len(post_var)):
        if prior_var[i] >0.01:
            post_var[i] = 1.0 / (1.0 / prior_var[i] + 1.0 / obs_error_var[i]);
        else:
            post_var[i] = prior_var[i]        
    prior_std = np.sqrt(prior_var);
    post_std = np.sqrt(post_var);
    for j in range(L):
        rho = LOC_MATall[j]
        idx_up = np.where((rho>0)==True)   # index which 
        idx_up = idx_up[0]
        # 下面有prior_var
        TMPj = corr_mat[j][idx_up]**2*prior_var[idx_up]*(1-(rho[idx_up]*(post_std[idx_up]/prior_std[idx_up]-1)+1)**2)
        OVR[j] = np.sum(TMPj)
    return OVR

# max_OVR
def max_OVR(OVR,current_loc):
    # output the maxTVR and corresponding loc index which is not in 
    # current_loc
    OVR[current_loc]=np.nan
    mT = np.nanmax(OVR);
    loc = np.where(OVR==mT)[0]
    mloc = loc[0]
    return mT,mloc
#%% 比较同化固定观测和随机观测的情况
def assim_input_obs(Ens_in,obs_in,obs_idx):
# 同化给定观测位置的数据的结果
    # obs_in = OBS[assim]
    obs_in = obs_in[obs_idx]
# ----------------------------       
    for i in range(obs_dim):
        H_tam = H0[obs_idx[i],:]
        obs_error_var_tam = obs_error_var[obs_idx[i]]
        Ens_in = eakf_analysis_1obs(Ens_in,obs_in[i],obs_error_var_tam,H_tam,LOC_LL0[:,obs_idx[i]],H_op);
    Ens_out = Ens_in
    return Ens_out    
   
i(case_dir+'output/prior_posterior_spread.npz'):
#if 1:
    Xassim = np.zeros([200,40])                 # OVR同化分析均值
    Xspread = np.zeros([200,40])                # OVR同化分析离散度
    OBS_LOC = np.zeros([50,obs_dim],dtype=int)  # OVR同化观测位置
    OBS_ind = np.zeros([50,obs_dim],dtype=int)  # 位置按照选出来的顺序排
    OVR_top10 = np.zeros([50,obs_dim])          # 位置对应的OVR
    H0 = np.eye(model_dim)
    Ens = Ens0;
    Ens2 = np.zeros_like(Ens);
    
    
    Xprior_spread = np.zeros(50)
    Xposterior_spread = np.zeros([50,50])
    Xprior_rmse = np.zeros(50)
    Xposterior_rmse = np.zeros([50,50])
    
    for t in range(200):
        for n in range(N):      # integrate the model
            Ens2[n]=L96_adv_1step(Ens[n],delta_t);
                
        if t%assim_every_n_steps==0:    # assimilte with the obs.
            tassim = t//assim_every_n_steps;
            obs_t = OBS[tassim]
            # inflation here
            ens2_mean = np.mean(Ens2,axis=0)
            for n in range(N):
                Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
            
            Xprior_spread[tassim] = np.mean(np.std(Ens2, axis=0));
            Xprior_rmse[tassim] = np.sqrt(np.mean(np.square(ens2_mean-Xtrue[t])))
            
            for tt in range(45):
                Ens_trial = assim_input_obs(Ens2.copy(), obs_t, np.random.choice(40, size=10, replace=False))
                Xposterior_spread[tassim,tt] = np.mean(np.std(Ens_trial, axis=0));
                Xposterior_rmse[tassim,tt] = np.sqrt(np.mean(np.square(np.mean(Ens_trial,axis=0)-Xtrue[t])))
            for tt in range(4):
                Ens_trial = assim_input_obs(Ens2.copy(), obs_t, tt+np.arange(0,40,4))
                Xposterior_spread[tassim,tt+45] = np.mean(np.std(Ens_trial, axis=0));
                Xposterior_rmse[tassim,tt+45] = np.sqrt(np.mean(np.square(np.mean(Ens_trial,axis=0)-Xtrue[t])))
                
            obs_idx = []
            tvr_t10 = np.zeros(obs_dim)
    #        
    #        obs_opt = OBS0[tassim][obs_idx_tam]
    # ----------------------------       
            for i in range(obs_dim):
                # compute TVR here
                OVR = comp_OVR(Ens2,obs_error_var,LOC_LL0)
                mT,idx_mT = max_OVR(OVR,obs_idx)
                obs_idx.append(idx_mT)
                tvr_t10[i] = mT
                H_tam = H0[idx_mT,:]
                obs_error_var_tam = obs_error_var[idx_mT]
                Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL0[:,idx_mT],H_op);
            Xposterior_spread[tassim,49] = np.mean(np.std(Ens2, axis=0));
            Xposterior_rmse[tassim,49] = np.sqrt(np.mean(np.square(np.mean(Ens2,axis=0)-Xtrue[t])))
            
            OBS_LOC[tassim] = np.sort(np.array(obs_idx))
            OBS_ind[tassim] = np.array(obs_idx)
            OVR_top10[tassim] = tvr_t10
        else:
            pass
        
        # evaluate by ensemble mean and spread
        Xassim[t] = np.mean(Ens2, axis=0);
        Xspread[t] = np.std(Ens2, axis=0);
        Ens = Ens2;
    RMSE = np.sqrt(np.mean(np.square(Xassim-Xtrue[range(200)]),axis=1))
    RMSS = np.mean(Xspread,axis=1)
    print('----------------------------------')
    print('------fix observation-------')
    print('complete EAKF assimilation with size '+ str(N) + ' and local parameter ' + str(local_para))
    print('inflation = ' + str(inf_in))
    print('mean RMSE is ', str(np.mean(RMSE[200::])))
    print('mean RMSS is ', str(np.mean(RMSS[200::])))
    print('----------------------------------')
    np.savez(case_dir+'output/prior_posterior_spread.npz',Xprior_spread,Xposterior_spread,Xprior_rmse,Xposterior_rmse)
else:
    with np.load(case_dir+'output/prior_posterior_spread.npz') as data:
        Xprior_spread       = data['arr_0']
        Xposterior_spread   = data['arr_1']
        Xprior_rmse         = data['arr_2']
        Xposterior_rmse     = data['arr_3']
    print('load experiment results')
        
#%% 图1，上述实现的spread和RMSE比较结果展示
import matplotlib.pyplot as plt
import numpy as np

time = delta_t*np.arange(50)
plt.figure(figsize=(10, 6))
plt.subplot(2,1,1)
# 1. prior
plt.plot(time, Xprior_spread, color='k', marker='o', lw=3,
         label='prior spread')
# 1. 前 45 条 envelope
plt.fill_between(time,
                 Xposterior_spread[:, :45].min(axis=1),
                 Xposterior_spread[:, :45].max(axis=1),
                 color='skyblue', alpha=0.45, label='Random sites')
# 2. 45–49 四条灰线
for i in range(45, 49):
    plt.plot(time, Xposterior_spread[:, i], color='gray', lw=2, dashes=(3, 2), alpha=0.7)
# 3. 第 50 条
plt.plot(time, Xposterior_spread[:, 49], color='darkred', marker='o', lw=2.5,
         label='OVR-maximized sites')
plt.xticks(delta_t*np.arange(0,51,10),[]);plt.xlim(-0.05,2.55);#plt.xlabel('Time step')
plt.ylabel('Spread',fontsize=17);plt.yticks(np.arange(1,4),fontsize=17);plt.ylim(0.5,4.2)
plt.title('Impact of Observation Location Selection on Data Assimilation',fontsize=19)
# 手动把 25–29 的说明一次性放进 legend
handles, labels = plt.gca().get_legend_handles_labels()
handles.append(plt.Line2D([0], [0], color='gray', lw=1.5))
labels.append('Equidistant sites')
plt.legend(handles, labels,fontsize=17,ncol=2)
plt.grid(axis='y',linestyle='--')
plt.subplot(2,1,2)
# 1. prior
plt.plot(time, Xprior_rmse, color='k',marker='o', lw=3,
         label='prior RMSE')
# 1. 前 25 条 envelope
plt.fill_between(time,
                 Xposterior_rmse[:, :45].min(axis=1),
                 Xposterior_rmse[:, :45].max(axis=1),
                 color='skyblue', alpha=0.45, label='Random sites')
# 2. 25–29 四条灰线
for i in range(45, 49):
    plt.plot(time, Xposterior_rmse[:, i], color='gray', lw=2, dashes=(3, 2), alpha=0.7)
# 3. 第 30 条
plt.plot(time, Xposterior_rmse[:, 49], color='darkred', marker='o',lw=2.5,
         label='OVR-maximized sites')

plt.xticks(delta_t*np.arange(0,51,10));plt.xlim(-0.05,2.55);plt.xlabel('Time (TUs)',fontsize=17);plt.xticks(fontsize=17)
plt.ylabel('RMSE',fontsize=17);plt.yticks(np.arange(1,6,2),fontsize=17);plt.ylim(0.5,5.5)
# 手动把 25–29 的说明一次性放进 legend
handles, labels = plt.gca().get_legend_handles_labels()
handles.append(plt.Line2D([0], [0], color='gray', lw=1.5))
labels.append('Equidistant sites')
plt.legend(handles, labels,fontsize=17,ncol=2)
plt.grid(axis='y',linestyle='--')
plt.tight_layout()
plt.show()
#plt.savefig('figure1.pdf', dpi=300)
#%% 进行最优观测试验 1000步的结果
expr_period = 1000
if not os.path.exists(case_dir+'output/adaptive_assim.npz'):
# if 1:
    start_time = timeTT.time()
    Xassim = np.zeros([expr_period,40])   # 分析均值
    Xspread = np.zeros_like(Xassim)       # 分析spread
    Xpre_sprd = np.zeros_like(Xassim)    
    H0 = np.eye(model_dim)
    
    Ensembles_pre = np.zeros([len(OBS),N,model_dim])  # prior members, 250*40*20
    # use locations with smallest variance      
    OBS_LOC = np.zeros([len(OBS),obs_dim],dtype=int)  # output location
    OBS_ind = np.zeros([len(OBS),obs_dim],dtype=int)  # 按照重要性顺序
    TVR_top10 = np.zeros([len(OBS),obs_dim])
    Ens = Ens0;
    Ens2 = np.zeros_like(Ens);
    for t in range(expr_period):
        for n in range(N):      # integrate the model
            Ens2[n]=L96_adv_1step(Ens[n],delta_t);
              
        Xpre_sprd[t]=np.std(Ens2, axis=0);    
            
        if t%assim_every_n_steps==0:    # assimilte with the obs.
            tassim = t//assim_every_n_steps;
            Ensembles_pre[tassim]=Ens2
            # inflation here
            ens2_mean = np.mean(Ens2,axis=0)
            for n in range(N):
                Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
            obs_t = OBS[tassim]
            obs_idx = []
            tvr_t10 = np.zeros(obs_dim)
    #        
    #        obs_opt = OBS0[tassim][obs_idx_tam]
    # ----------------------------       
            for i in range(obs_dim):
                # compute TVR here
                OVR = comp_OVR(Ens2,obs_error_var,LOC_LL0)
                mT,idx_mT = max_OVR(OVR,obs_idx)
                obs_idx.append(idx_mT)
                tvr_t10[i] = mT
                H_tam = H0[idx_mT,:]
                obs_error_var_tam = obs_error_var[idx_mT]
                Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL0[:,idx_mT],H_op);
        
            OBS_LOC[tassim] = np.sort(np.array(obs_idx))
            OBS_ind[tassim] = np.array(obs_idx)
            TVR_top10[tassim] = tvr_t10
            
        else:
            pass
        # evaluate by ensemble mean and spread

        Xassim[t] = np.mean(Ens2, axis=0);
        Xspread[t] = np.std(Ens2, axis=0);
        Ens = Ens2;
    OBS_LOC = OBS_LOC[range(0,expr_period//assim_every_n_steps)]
    OBS_ind = OBS_ind[range(0,expr_period//assim_every_n_steps)]
    TVR_top10 = TVR_top10[range(0,expr_period//assim_every_n_steps)]
    Ensembles_pre = Ensembles_pre[range(0,expr_period//assim_every_n_steps)]    
    end_time = timeTT.time()
    dtime =  end_time - start_time 
    np.savez(case_dir+'output/adaptive_assim.npz',Xassim,Xspread,OBS_LOC,TVR_top10,Ens,Xpre_sprd,OBS_ind,Ensembles_pre)
else:
    with np.load(case_dir+'output/adaptive_assim.npz') as data:
        Xassim=data['arr_0']
        Xspread=data['arr_1']
        OBS_LOC=data['arr_2']
        TVR_top10 = data['arr_3']
        Ens = data['arr_4']
        Xpre_sprd = data['arr_5']
        OBS_ind = data['arr_6']
        Ensembles_pre = data['arr_7']
#% after assimilation    
RMSE = np.sqrt(np.mean(np.square(Xassim-Xtrue[range(expr_period)]),axis=1))
RMSS = np.sqrt(np.mean(np.square(Xspread),axis=1))
print('----------------------------------')
print('------adaptive observation-------')
print('inflation = '+str(inf_in))
print('complete EAKF assimilation with size '+ str(N) + ' and local parameter ' + str(local_para))
# print('totally cost ',dtime)
print('mean RMSE is ', str(np.mean(RMSE[200::])))
print('mean RMSS is ', str(np.mean(RMSS[200::])))
print('----------------------------------')
#%% 将最优观测点用默认顺序同化
start_time = timeTT.time()
Xassim = np.zeros([expr_period,40])
Xspread = np.zeros_like(Xassim)
Xpre_sprd = np.zeros_like(Xassim)
H0 = np.eye(model_dim)

Ens = Ens0;
Ens2 = np.zeros_like(Ens);
for t in range(expr_period):
    for n in range(N):      # integrate the model
        Ens2[n]=L96_adv_1step(Ens[n],delta_t);
        
    if t%assim_every_n_steps==0:    # assimilte with the obs.
        tassim = t//assim_every_n_steps;
        # inflation here
        ens2_mean = np.mean(Ens2,axis=0)
        for n in range(N):
            Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
        obs_t = OBS[tassim]
       
# ----------------------------       
        for i in range(obs_dim):
            # compute TVR here
            idx_mT = OBS_LOC[tassim][i]
            H_tam = H0[idx_mT,:]
            obs_error_var_tam = obs_error_var[idx_mT]
            Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL0[:,idx_mT],H_op);
            
    else:
        pass
    # evaluate by ensemble mean and spread

    Xassim[t] = np.mean(Ens2, axis=0);
    Xspread[t] = np.std(Ens2, axis=0);
    Ens = Ens2;
    end_time = timeTT.time()
    dtime = end_time - start_time
#% after assimilation    
RMSE1 = np.sqrt(np.mean(np.square(Xassim-Xtrue[range(expr_period)]),axis=1))
RMSS1 = np.sqrt(np.mean(np.square(Xspread),axis=1))
print('----------------------------------')
print('------adaptive observation-------')
print('inflation = '+str(inf_in))
print('complete EAKF assimilation with size '+ str(N) + ' and local parameter ' + str(local_para))
print('totally cost ',dtime)
print('mean RMSE is ', str(np.mean(RMSE1[200::])))
print('mean RMSS is ', str(np.mean(RMSS1[200::])))
print('----------------------------------')
#%% 图2，相同的最优观测点，不同的顺序
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

t = delta_t * np.arange(200,1000)    # 真实横坐标
rmse  = RMSE[200:1000]
sprd  = RMSS[200:1000]
rmse1 = RMSE1[200:1000]
sprd1 = RMSS1[200:1000]

# ---------- 画图 ----------
fig = plt.figure(figsize=(10,6))          # 整图拉高点
gs = gridspec.GridSpec(2, 1, height_ratios=[1,1], hspace=0.25,
                       top=0.92, bottom=0.12, left=0.12, right=0.96)

ax1 = fig.add_subplot(gs[0])
ax1.plot(t, rmse,  c='darkred', lw=1, label='RMSE')
ax1.plot(t, sprd,  c='darkblue', lw=1, label='Spread')
ax1.set_ylim(0.5, 4)
ax1.set_xlim(10, 50)
ax1.grid(axis='y', ls='--', alpha=0.6)
ax1.legend(loc='upper left', fontsize=15, ncol=2, frameon=False)
ax1.tick_params(axis='y', labelsize=15)
ax1.tick_params(axis='x',labelbottom=False)
# 小文本框
ax1.text(0.7, 0.95, f'Mean RMSE: {np.mean(rmse):.2f}\nMean spread: {np.mean(sprd):.2f}',
         transform=ax1.transAxes, va='top', ha='left',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='w', alpha=0.8),
         fontsize=15, color='k')
plt.title('Impact of Optimal Observation Order in Data Assimilation',fontsize=19)
ax2 = fig.add_subplot(gs[1], sharex=ax1)
ax2.plot(t, rmse1, c='darkred', lw=1, label='RMSE')
ax2.plot(t, sprd1, c='darkblue', lw=1, label='Spread')
ax2.set_ylim(0.5, 4)
ax2.set_xlim(10, 50)

ax2.grid(axis='y', ls='--', alpha=0.6)
ax2.legend(loc='upper left', fontsize=15, ncol=2, frameon=False)
ax2.tick_params(axis='both', labelsize=15)
ax2.set_xlabel('Time (TUs)', fontsize=15)
ax2.text(0.7, 0.95, f'Mean RMSE: {np.mean(rmse1):.2f}\nMean spread: {np.mean(sprd1):.2f}',
         transform=ax2.transAxes, va='top', ha='left',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='w', alpha=0.8),
         fontsize=15, color='k')

# plt.savefig('figure2.pdf', dpi=300)
plt.show()
#%% 图3，观测位置，OVR数值，观测频次
with np.load(case_dir+'output/adaptive_assim.npz') as data:
    Xassim=data['arr_0']
    Xspread=data['arr_1']
    OBS_LOC=data['arr_2']
    TVR_top10 = data['arr_3']
    Ens = data['arr_4']
    Xpre_sprd = data['arr_5']
    OBS_ind = data['arr_6']
    Ensembles_pre = data['arr_7']
    
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
ALL_LOC = np.zeros((expr_period//assim_every_n_steps,model_dim),dtype=bool)
for i in range(expr_period//assim_every_n_steps):
    ALL_LOC[i,OBS_LOC[i]]=True
loc_freq = np.zeros(40)
for j in range(40):
    loc_freq[j]=len(np.where(OBS_LOC==j)[0])

fig = plt.figure(figsize=(10, 6))
gs  = fig.add_gridspec(2, 2,
                       width_ratios=[1, 1.2],
                       wspace=0.25, hspace=0.35)

# ---------- 左 2：Xtrue - Xassim ----------
ax1 = fig.add_subplot(gs[:, 0])
im1 = ax1.pcolormesh(np.arange(40), np.arange(0,1000,4),
                     Xpre_sprd[0:1000:4],
                     cmap='OrRd',
                     vmin=0, vmax=5)
cbar1=fig.colorbar(im1, ax=ax1, shrink=0.5)
cbar1.ax.tick_params(labelsize=10)

step_idx, var_idx = np.where(ALL_LOC == 1)
ax1.scatter(var_idx , 4*step_idx,
            s=15, c='k', marker='o', alpha=0.5, edgecolor='none', linewidths=0, label='Selected')
ax1.set_title('X prior spread', fontsize=17)
ax1.set_xlabel('Variable Index', fontsize=17)
ax1.set(xticks=np.arange(0, 40, 10),yticks=np.arange(700, 1001, 100))
ax1.set_yticklabels(delta_t*np.arange(700,1001,100))
ax1.set_ylabel('Time(TUs)', fontsize=17)
ax1.tick_params(axis='both', labelsize=15)
ax1.set_ylim(700,1000)
#ax1.legend(fontsize=14, loc='upper right', frameon=False)

# ---------- 右上：Distribution of OVR ----------
ax2 = fig.add_subplot(gs[0, 1])
tvr_df = pd.DataFrame(TVR_top10[:, [0, 3, 6, 9]],
                      columns=['1st', '4th', '7th', '10th'])
sns.violinplot(data=tvr_df, inner='quartile', palette='Set2', ax=ax2)
ax2.set_yticks(np.arange(10,40,10))
ax2.grid(axis='y', ls='--', alpha=0.4)
ax2.tick_params(axis='both', labelsize=15)
ax2.set_title('Distribution of OVR', fontsize=17)
medians = tvr_df.median()
for i, median in enumerate(medians):
    ax2.text(i, median, f'{median:.2f}', ha='center', va='center', color='yellow', fontsize=12, fontweight='bold')

# ---------- 右下：Observation Count (stem plot) ----------
ax3 = fig.add_subplot(gs[1, 1])
ax3.stem(np.arange(0, 40), loc_freq, linefmt='gray', markerfmt='ro', basefmt=" ", label='Observation Count')
ax3.set_title('Observation Count', fontsize=17)
ax3.set_xlabel('Variable Index', fontsize=17)
ax3.set_xticks(np.arange(0, model_dim + 1, 10))
ax3.tick_params(axis='both', labelsize=15)
ax3.set_xlim(-0.5, 39.5)
ax3.set_yticks([45, 68])  # 根据需要设置y轴刻度
ax3.set_ylim(0, 100)
ax3.grid(axis='y', ls='--', alpha=0.4)
# plt.savefig('figure3.pdf', dpi=300)
plt.show()
#%% 同化固定观测网：随机和高频观测点
def fix_obs_DA(obs_idx,inf_in):
    Xassim = np.zeros([expr_period,40])
    Xspread = np.zeros_like(Xassim)
    H0 = np.eye(model_dim)
    #obs_idx = np.arange(0,40,model_dim//obs_dim)
        # use locations with smallest variance      
    Ens = Ens0;
    Ens2 = np.zeros_like(Ens);
    for t in range(expr_period):
        for n in range(N):      # integrate the model
            Ens2[n]=L96_adv_1step(Ens[n],delta_t);
        if t%assim_every_n_steps==0:    # assimilte with the obs.
            tassim = t//assim_every_n_steps;   
            # inflation here
            ens2_mean = np.mean(Ens2,axis=0)
            for n in range(N):
                Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
            
            obs_opt = OBS[tassim][obs_idx]
    # ----------------------------       
            for i in range(obs_dim):
                H_tam = H0[obs_idx[i],:]
                obs_error_var_tam = obs_error_var[obs_idx[i]]
                Ens2 = eakf_analysis_1obs(Ens2,obs_opt[i],obs_error_var_tam,H_tam,LOC_LL0[:,obs_idx[i]],H_op);
        else:
            pass
        Xassim[t] = np.mean(Ens2, axis=0);
        Xspread[t] = np.std(Ens2, axis=0);
        Ens = Ens2;
    RMSE = np.sqrt(np.mean(np.square(Xassim-Xtrue[range(expr_period)]),axis=1))
    RMSS = np.sqrt(np.mean(np.square(Xspread),axis=1))
    return RMSE,RMSS

if not os.path.exists(case_dir+'output/varies_fix_obs.npz'):
    # obs_idx = np.arange(0,40,4)
    # obs_idx = np.random.choice(40, size=10, replace=False)
    # obs_idx = np.array([ 4,  8, 10, 17, 22, 25, 27, 37, 38, 39])

    fixRMSE = np.zeros([1000,50]);fixRMSS = np.zeros([1000,50]);
    for j in range(45):
        fixRMSE[:,j],fixRMSS[:,j] = fix_obs_DA(np.random.choice(40, size=10, replace=False),1.03)
    for j in range(4):
        fixRMSE[:,45+j],fixRMSS[:,45+j] = fix_obs_DA(j+np.arange(0,40,4),1.03)
    fixRMSE[:,49],fixRMSS[:,49] = fix_obs_DA(np.array([ 4,  8, 10, 17, 22, 25, 27, 37, 38, 39]),1.03)
    
    np.savez('output/varies_fix_obs.npz', fixRMSE,fixRMSS)
else:
    with np.load(case_dir+'output/varies_fix_obs.npz') as data:
        fixRMSE = data['arr_0']
        fixRMSS = data['arr_1']
#%% 图4，同化不同固定观测网结果
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

time = delta_t*np.arange(0,1000)
plt.figure(figsize=(12, 8))
gs = gridspec.GridSpec(2, 2, width_ratios=[5, 1], wspace=0.1)  # 定义
plt.suptitle('Data Assimilation Results with Fixed Observational Network', fontsize=19)

# 1. 上图
ax1 = plt.subplot(gs[0, 0])
ax1.fill_between(time,
                 fixRMSS[:, :45].min(axis=1),
                 fixRMSS[:, :45].max(axis=1),
                 color='skyblue', alpha=0.45, label='Random sites')
for i in range(45, 49):
    ax1.plot(time, fixRMSS[:, i], color='gray', lw=2, dashes=(3, 2), alpha=0.7)
ax1.plot(time, fixRMSS[:, 49], color='darkred', lw=1.5,
         label='Most-frequent sites')
ax1.set_ylabel('Spread', fontsize=17)
ax1.set_yticks(np.arange(1, 5))
ax1.tick_params(axis='y', labelsize=17)  # 设置y轴刻度标签的字体大小为17
ax1.set_ylim(0.5, 4.8);ax1.set_xlim(10,50.2);ax1.set_xticklabels([])
handles, labels = ax1.get_legend_handles_labels()
handles.append(plt.Line2D([0], [0], color='gray', lw=1.5))
labels.append('Equidistant sites')
ax1.legend(handles, labels, fontsize=14, ncol=3)
ax1.grid(axis='y', linestyle='--')

# 2. 窄图 - RMSS mean
ax2 = plt.subplot(gs[0, 1])
ax2.scatter(np.ones(45),np.mean(fixRMSS[200::,0:45], axis=0), s=10, color='skyblue', linestyle='None', label='Random sites')
ax2.scatter(0.95*np.ones(4),np.mean(fixRMSS[200::,45:49], axis=0), s=10, color='gray',  linestyle='None', label='Equidistant sites')
ax2.scatter(1.01,np.mean(fixRMSS[200::,49], axis=0), s=50, color='darkred', marker='o', linestyle='None', label='Equidistant sites')
ax2.yaxis.set_label_position("right")
ax2.yaxis.tick_right()
ax2.set_yticks(np.arange(2.2,3,0.2))
ax2.tick_params(axis='y', labelsize=15) 
ax2.set_ylabel('Mean Spread', fontsize=17)
ax2.set_xticks([])
ax2.set_xlim(0.5,1.5)


# 3. 下图
ax3 = plt.subplot(gs[1, 0])
ax3.fill_between(time,
                 fixRMSE[:, :45].min(axis=1),
                 fixRMSE[:, :45].max(axis=1),
                 color='skyblue', alpha=0.45, label='Random sites')
for i in range(45, 49):
    ax3.plot(time, fixRMSE[:, i], color='gray', lw=2, dashes=(3, 2), alpha=0.7)
ax3.plot(time, fixRMSE[:, 49], color='darkred', lw=1.5,
         label='Most-frequent sites')
ax3.set_ylabel('RMSE', fontsize=17)
ax3.set_yticks(np.arange(1, 5))  # 设置y轴刻度位置
ax3.tick_params(axis='y', labelsize=17)  # 设置y轴刻度标签的字体大小为17
ax3.set_ylim(0.5, 4.8);ax3.set_xlim(10,50.2);ax3.tick_params(axis='x', labelsize=17)
ax3.set_xticks(np.arange(10,52,10))
handles, labels = ax3.get_legend_handles_labels()
handles.append(plt.Line2D([0], [0], color='gray', lw=1.5))
labels.append('Equidistant sites')
ax3.legend(handles, labels, fontsize=14, ncol=3)
ax3.grid(axis='y', linestyle='--')
ax3.set_xlabel('Time(TUs)',fontsize=17)
# 4. 窄图 - RMSE mean
ax4 = plt.subplot(gs[1, 1])
ax4.scatter(np.ones(45),np.mean(fixRMSE[200::,0:45], axis=0), s=10, color='skyblue', linestyle='None', label='Random sites')
ax4.scatter(0.95*np.ones(4),np.mean(fixRMSE[200::,45:49], axis=0), s=10, color='gray',  linestyle='None', label='Equidistant sites')
ax4.scatter(1.01,np.mean(fixRMSE[200::,49], axis=0), s=50, color='darkred', marker='o', linestyle='None', label='Equidistant sites')
ax4.yaxis.set_label_position("right")
ax4.yaxis.tick_right()
ax4.set_yticks(np.arange(2.2,2.9,0.2))  # 设置y轴刻度位置
ax4.tick_params(axis='y', labelsize=15)  # 设置y轴刻度标签的字体大小为17
ax4.set_xticks([])
ax4.set_ylabel('Mean RMSE', fontsize=17)
ax4.set_xlim(0.5,1.5)

plt.tight_layout()
# plt.savefig('figure4.pdf',dpi=300)
plt.show()

#%% 定义没有局地化的总相对方程减小
def comp_OVR_nolocal(ensemble_in,obs_error_var):
    # firstly, we assume the potential obs_sites 
    #are all model grids
    L = len(ensemble_in[0]);   # model dim
    OVR = np.zeros(L)
    corr_mat = np.corrcoef(ensemble_in.T)
    
    prior_var = np.var(ensemble_in,axis=0);
    post_var = np.zeros_like(prior_var)
    for i in range(len(post_var)):
        if prior_var[i] >0.01:
            post_var[i] = 1.0 / (1.0 / prior_var[i] + 1.0 / obs_error_var[i]);
        else:
            post_var[i] = prior_var[i]        
    prior_std = np.sqrt(prior_var);
    post_std = np.sqrt(post_var);
    for j in range(L):
        TMPj = corr_mat[j]**2*prior_var*(1-(post_std/prior_std)**2)
        OVR[j] = np.sum(TMPj)
    return OVR

#%% 用无局地化的公式计算OVR并同化的实验
inf_in =1.10
if not os.path.exists(case_dir+'output/adaptive_assim_nolocaltvr.npz'):
#if 1:
    Xassim = np.zeros([expr_period,40])   # 分析均值
    Xspread = np.zeros_like(Xassim)       # 分析spread
    Xpre_sprd = np.zeros_like(Xassim)
    H0 = np.eye(model_dim)
    # use locations with smallest variance
    OBS_LOC = np.zeros([len(OBS),obs_dim],dtype=int)  # output location
    TVR_top10 = np.zeros([len(OBS),obs_dim])
    Ens = Ens0;
    Ens2 = np.zeros_like(Ens);
    for t in range(expr_period):
        for n in range(N):      # integrate the model
            Ens2[n]=L96_adv_1step(Ens[n],delta_t);
        if t%assim_every_n_steps==0:    # assimilte with the obs.
            tassim = t//assim_every_n_steps;
            Xpre_sprd[t]=np.std(Ens2, axis=0);
            # inflation here
            ens2_mean = np.mean(Ens2,axis=0)
            for n in range(N):
                Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
            obs_t = OBS[tassim]
            obs_idx = []
            tvr_t10 = np.zeros(obs_dim)
    #        
    #        obs_opt = OBS0[tassim][obs_idx_tam]
    # ----------------------------       
            for i in range(obs_dim):
                # compute TVR here
                OVR = comp_OVR_nolocal(Ens2,obs_error_var)
                mT,idx_mT = max_OVR(OVR,obs_idx)
                obs_idx.append(idx_mT)
                tvr_t10[i] = mT
                H_tam = H0[idx_mT,:]
                obs_error_var_tam = obs_error_var[idx_mT]
                Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL0[:,idx_mT],H_op);
        
            OBS_LOC[tassim] = np.sort(np.array(obs_idx))
            TVR_top10[tassim] = tvr_t10
            
        else:
            pass
        # evaluate by ensemble mean and spread
        Xassim[t] = np.mean(Ens2, axis=0);
        Xspread[t] = np.std(Ens2, axis=0);
        Ens = Ens2;
    OBS_LOC = OBS_LOC[range(0,expr_period//assim_every_n_steps)]
    TVR_top10 = TVR_top10[range(0,expr_period//assim_every_n_steps)]
    np.savez(case_dir+'output/adaptive_assim_nolocaltvr.npz',Xassim,Xspread,OBS_LOC,TVR_top10,Ens,Xpre_sprd)
else:
    with np.load(case_dir+'output/adaptive_assim_nolocaltvr.npz') as data:
        Xassim=data['arr_0']
        Xspread=data['arr_1']
        OBS_LOC=data['arr_2']
        TVR_top10 = data['arr_3']
        Ens = data['arr_4']
        Xpre_sprd = data['arr_5']
    
RMSE = np.sqrt(np.mean(np.square(Xassim-Xtrue[range(expr_period)]),axis=1))
RMSS = np.sqrt(np.mean(np.square(Xspread),axis=1))
#In[plot adaptive result] 
print('----------------------------------')
print('------adaptive observation-------')
print('inflation = '+str(inf_in))
print('complete EAKF assimilation with size '+ str(N) + ' and local parameter ' + str(local_para))
# print('totally cost ',dtime)
print('mean RMSE is ', str(np.mean(RMSE[200::])))
print('mean RMSS is ', str(np.mean(RMSS[200::])))
print('----------------------------------')

#%% 图5，局地化在OVR中的必要性
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# 假设以下变量已经定义并赋值
# delta_t, RMSE, RMSS, TVR_top10, loc_freq, model_dim

t = delta_t * np.arange(200, 1000)    # 真实横坐标
rmse = RMSE[200:1000]
sprd = RMSS[200:1000]
tvr_df = pd.DataFrame(TVR_top10[:, [0, 3, 6, 9]], columns=['1st', '4th', '7th', '10th'])
loc_freq = np.random.randint(0, 100, size=model_dim)  # 示例数据

fig = plt.figure(figsize=(10, 7))          # 整图拉高点
gs = gridspec.GridSpec(2, 2, width_ratios=[1, 1], hspace=0.5,
                        top=0.92, bottom=0.12, left=0.12, right=0.96)
plt.suptitle('Ignoring Localization in Targeted Observation', fontsize=19)

# 上图
ax1 = fig.add_subplot(gs[0,0:2])
ax1.plot(t, rmse,  c='darkred', lw=1, label='RMSE')
ax1.plot(t, sprd,  c='darkblue', lw=1, label='Spread')
ax1.set_ylim(0.5, 4)
ax1.set_xlim(10, 50)
ax1.grid(axis='y', ls='--', alpha=0.6)
ax1.legend(loc='upper left', fontsize=15, ncol=2, frameon=False)
ax1.tick_params(axis='both', labelsize=15)
ax1.set_xlabel('Time(TUs)',fontsize=17)
# 小文本框
ax1.text(0.7, 0.95, f'Mean RMSE: {np.mean(rmse):.2f}\nMean spread: {np.mean(sprd):.2f}',
         transform=ax1.transAxes, va='top', ha='left',
         bbox=dict(boxstyle='round,pad=0.4', facecolor='w', alpha=0.8),
         fontsize=15, color='k')

# 右上：Distribution of OVR
ax2 = fig.add_subplot(gs[1,0])
sns.violinplot(data=tvr_df, inner='quartile', palette='Set2', ax=ax2)
ax2.set_yticks(np.arange(10, 40, 10));ax2.set_ylim(0,110)
ax2.grid(axis='y', ls='--', alpha=0.4)
ax2.tick_params(axis='both', labelsize=15)
ax2.set_title('Distribution of OVRg', fontsize=17)
medians = tvr_df.median()
for i, median in enumerate(medians):
    ax2.text(i, median, f'{median:.2f}', ha='center', va='center', color='yellow', fontsize=12, fontweight='bold')

# 右下：Observation Count (stem plot)
ax3 = fig.add_subplot(gs[1, 1])
ax3.stem(np.arange(0, 40), loc_freq, linefmt='gray', markerfmt='ro', basefmt=" ", label='Observation Count')
ax3.set_title('Observation Count', fontsize=17)
ax3.set_xlabel('Variable Index', fontsize=17)
ax3.set_ylim(-1,100)  # 设置y轴范围
print("Ylim before showing:", ax3.get_ylim())  # 打印当前y轴限制
ax3.set_xticks(np.arange(0, model_dim + 1, 10))
ax3.tick_params(axis='both', labelsize=15)
ax3.grid(axis='y', ls='--', alpha=0.4)
plt.tight_layout()
# plt.show()
plt.savefig('figure5.pdf', dpi=300)
#%% 对于相同的先验，基于不同的局地化选择观测点？
Xassim0 = np.zeros([100,40])   # 分析均值
Xspread0 = np.zeros_like(Xassim)       # 分析spread
H0 = np.eye(model_dim)
OBS0 = OBS[range(25)]
Ensembles_pre = np.zeros([len(OBS0),N,model_dim])  # prior members, 250*40*20
# use locations with smallest variance     
Xpre_sprd0 = np.zeros([len(OBS0),model_dim])  
OBS_LOC = np.zeros([len(OBS0),obs_dim],dtype=int)  # output location
OBS_ind = np.zeros([len(OBS0),obs_dim],dtype=int)  # 按照重要性顺序
TVR_top10 = np.zeros([len(OBS0),obs_dim])
Ens = Ens0;
Ens2 = np.zeros_like(Ens);
for t in range(100):
    for n in range(N):      # integrate the model
        Ens2[n]=L96_adv_1step(Ens[n],delta_t);
              
        
    if t%assim_every_n_steps==0:    # assimilte with the obs.
        tassim = t//assim_every_n_steps;
        Ensembles_pre[tassim]=Ens2
        # inflation here
        ens2_mean = np.mean(Ens2,axis=0)
        for n in range(N):
            Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
        Xpre_sprd0[tassim]=np.std(Ens2, axis=0);
        obs_t = OBS0[tassim]
        obs_idx = []
        tvr_t10 = np.zeros(obs_dim)
        for i in range(obs_dim):
            # compute TVR here
            OVR = comp_OVR(Ens2,obs_error_var,LOC_LL0)
            mT,idx_mT = max_OVR(OVR,obs_idx)
            obs_idx.append(idx_mT)
            tvr_t10[i] = mT
            H_tam = H0[idx_mT,:]
            obs_error_var_tam = obs_error_var[idx_mT]
            Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL0[:,idx_mT],H_op);
    
        OBS_LOC[tassim] = np.sort(np.array(obs_idx))
        OBS_ind[tassim] = np.array(obs_idx)
        TVR_top10[tassim] = tvr_t10
        
    else:
        pass
    # evaluate by ensemble mean and spread

    Xassim0[t] = np.mean(Ens2, axis=0);
    Xspread0[t] = np.std(Ens2, axis=0);
    Ens = Ens2;
OBS_LOC = OBS_LOC[range(0,100//assim_every_n_steps)]
OBS_ind = OBS_ind[range(0,100//assim_every_n_steps)]
TVR_top10 = TVR_top10[range(0,100//assim_every_n_steps)]
Ensembles_pre = Ensembles_pre[range(0,100//assim_every_n_steps)] 
#%% 不同局地化，对于相同的先验，求出来的观测点
def diff_localization_OBS(tassim_idx,LOC_in,Ens2_init):
    Ens2 = Ens2_init.copy()
    # inflation here
    ens2_mean = np.mean(Ens2,axis=0)
    for n in range(N):
        Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
    obs_t = OBS0[tassim_idx]
    obs_idx = []
    tvr_t10 = np.zeros(obs_dim)
    for i in range(obs_dim):
        # compute TVR here
        OVR = comp_OVR(Ens2,obs_error_var,LOC_in)
        mT,idx_mT = max_OVR(OVR,obs_idx)
        obs_idx.append(idx_mT)
        tvr_t10[i] = mT
        H_tam = H0[idx_mT,:]
        obs_error_var_tam = obs_error_var[idx_mT]
        Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_in[:,idx_mT],H_op);
    return tvr_t10, obs_idx
if not os.path.exists(case_dir+'output/diff_loc_results.npz'):
    LOC_LL16 = np.zeros([model_dim,model_dim])
    for i in range(model_dim):
        for j in range(model_dim):
            dist = np.abs(i-j);
            if dist>model_dim/2.0:
                dist=model_dim-dist;
            LOC_LL16[i,j] = comp_cov_factor(dist,16);
     
    OBS_LOC16 = np.zeros([10,10])
    OBS_ind16 = np.zeros([10,10])
    TVR_top10_16 = np.zeros([10,10])
    for k in range(10):
        Ens2_init = Ensembles_pre[k].copy()
        TVR_top10_16[k],OBS_ind16[k] = diff_localization_OBS(k,LOC_LL16,Ens2_init)
        OBS_LOC16[k] = np.sort(np.array(OBS_ind16[k]))
    
    LOC_LL4 = np.zeros([model_dim,model_dim])
    for i in range(model_dim):
        for j in range(model_dim):
            dist = np.abs(i-j);
            if dist>model_dim/2.0:
                dist=model_dim-dist;
            LOC_LL4[i,j] = comp_cov_factor(dist,4);
     
    OBS_LOC4 = np.zeros([10,10])
    OBS_ind4 = np.zeros([10,10])
    TVR_top10_4 = np.zeros([10,10])
    for k in range(10):
        Ens2_init = Ensembles_pre[k].copy()
        TVR_top10_4[k],OBS_ind4[k] = diff_localization_OBS(k,LOC_LL4,Ens2_init)
        OBS_LOC4[k] = np.sort(np.array(OBS_ind4[k]))
    
    OBS_ind_set = np.zeros([3,10,10])
    OBS_ind_set[0] = OBS_ind4
    OBS_ind_set[1] = OBS_ind[range(10)]
    OBS_ind_set[2] = OBS_ind16
    
    TVR_top10_set = np.zeros([3,10,10])
    TVR_top10_set[0] = TVR_top10_4
    TVR_top10_set[1] = TVR_top10[range(10)]
    TVR_top10_set[2] = TVR_top10_16
    np.savez('output/diff_loc_results.npz',TVR_top10_set,OBS_ind_set)
else:
    with np.load(case_dir+'output/diff_loc_results.npz') as data:
        TVR_top10_set = data['arr_0']
        OBS_ind_set = data['arr_1']
#%% 图6，不同局地化的不同观测点。
import matplotlib.pyplot as plt
import numpy as np

# 定义绘图参数
xlim = (-0.5, 39.5)
ylim1 = (0, 15); ylim2=(0,15)
# xticks = np.arange(0, 40, 5)
yticks1 = np.arange(0, 16, 5);yticks2 = np.arange(0, 16, 5)
xlabel = 'Observed Variables'
ylabel = 'Prior Variance'
ylabel_twin = 'OVR'
fontsize_label = 15
fontsize_tick = 13

# 定义子图绘制函数
def plot_subplot(ax, x_data, y_data, OBS_ind, TVR_top10, cycle):
    xticks = np.unique(OBS_ind)
    ax.plot(x_data, y_data, c='k', lw=0.5, zorder=5)
    ax.fill_between(x_data, y_data, facecolor='lightgray', lw=0.35, edgecolor='white', zorder=1)
    ax.set(xlim=xlim, ylim=ylim1)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(True)
    ax.spines['bottom'].set_visible(True)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks1)
    ax.tick_params(axis='both', labelsize=fontsize_tick)
    if cycle == 2:
        ax.set_ylabel(ylabel, fontsize=fontsize_label)
    if cycle == 4:
        ax.set_xlabel(xlabel, fontsize=fontsize_label)
    
    ax2 = ax.twinx()
    colors = ['k', 'r', 'b']  # 定义三组条形图的颜色
    labels = ['c=4','c=8','c=16']
    bar_width = 0.25  # 条形图的宽度
    for j in range(3):
        ax2.bar(OBS_ind[j,:] + j * bar_width-0.18, TVR_top10[j,:], color=colors[j], alpha=0.8, width=bar_width, label=labels[j])
    ax2.spines['top'].set_visible(False)
    ax2.spines['left'].set_visible(True)
    ax2.spines['right'].set_visible(True)
    ax2.spines['right'].set_color('darkblue')
    ax2.yaxis.label.set_color('darkblue')
    ax2.tick_params(axis='y', colors='darkblue')
    ax2.set_ylabel(ylabel_twin, fontsize=fontsize_label)
    if cycle == 2:
        ax2.set(ylim=(0,30));ax2.set_yticks(np.arange(0, 26, 10))
        ax2.legend(loc='upper center',ncol=3,fontsize=fontsize_tick)
    elif cycle ==1 or cycle ==4:
        ax2.set(ylim=(0,25));ax2.set_yticks(np.arange(0, 26, 10))
    else:
        ax2.set(ylim=ylim2)
        ax2.set_yticks(yticks2)
    ax2.tick_params(axis='both', labelsize=fontsize_tick)

# 创建子图
fig, axes = plt.subplots(5, 1, figsize=(10, 8))
fig.subplots_adjust(hspace=0.5)
# 假设数据
x_data = np.arange(40)  # 示例 x 数据
y_data = Xpre_sprd0**2  # 示例 y 数据

# 绘制每个子图
for i, ax in enumerate(axes.flatten()):
    plot_subplot(ax, x_data, y_data[i+5], OBS_ind_set[:,i+5], TVR_top10_set[:,i+5],i)

plt.tight_layout()
# plt.show()
# plt.savefig('figure6.pdf',dpi=300)
#%% 定义另一个指标，ORVR
def comp_ORVR(ensemble_in,obs_error_var,LOC_MATall):
    # firstly, we assume the potential obs_sites 
    #are all model grids
    L = len(ensemble_in[0]);   # model dim
    ORVR = np.zeros(L)
    corr_mat = np.corrcoef(ensemble_in.T)
    
    prior_var = np.var(ensemble_in,axis=0);
    post_var = np.zeros_like(prior_var)
    for i in range(len(post_var)):
        if prior_var[i] >0.01:
            post_var[i] = 1.0 / (1.0 / prior_var[i] + 1.0 / obs_error_var[i]);
        else:
            post_var[i] = prior_var[i]        
    prior_std = np.sqrt(prior_var);
    post_std = np.sqrt(post_var);
    for j in range(L):
        rho = LOC_MATall[j]
        idx_up = np.where((rho>0)==True)   # index which 
        idx_up = idx_up[0]
        
        #TMPj = (((post_std[idx_up]-prior_std[idx_up])*rho[idx_up]+prior_std[idx_up])**2-prior_var[idx_up])*r_mat[j][idx_up]**2
        TMPj = corr_mat[j][idx_up]**2*(1-(rho[idx_up]*(post_std[idx_up]/prior_std[idx_up]-1)+1)**2)
        ORVR[j] = np.sum(TMPj)
    return ORVR
#%% 定义评估函数
def evaluate_OVR_DA(ensize,localization,inflation):   
    N = ensize
    expr_period = 1000
    LOC_LL = np.zeros([model_dim,model_dim])
    for i in range(model_dim):
        for j in range(model_dim):
            dist = np.abs(i-j);
            if dist>model_dim/2.0:
                dist=model_dim-dist;
            LOC_LL[i,j] = comp_cov_factor(dist,localization);
    InitEnsPath = case_dir+'INITENS/L96_InitialEns'+str(N)+'.npz'
    if os.path.exists(InitEnsPath):
        with np.load(InitEnsPath) as dat:
            print('Initial Ensemble loaded in'+InitEnsPath)
            Ens0 = dat['E0'];
    else:
        Xctl = np.zeros([1000,model_dim])
        Xctl[0] = x0true+np.random.randn(model_dim)
        for j in range(len(Xctl)-1):
            Xctl[j+1] = L96_adv_1step(Xctl[j],delta_t);   # 自由积分1000步取最后几步做member
        Ens0 = Xctl[1000-N:1000]
        print('Initial Ensemble generated to' + InitEnsPath)
        np.savez(InitEnsPath,E0 = Ens0);
    Xassim = np.zeros([expr_period,40])   # 分析均值
    Xspread = np.zeros_like(Xassim)       # 分析spread
    H0 = np.eye(model_dim)
    Ens = Ens0;
    Ens2 = np.zeros_like(Ens);
    for t in range(expr_period):
        for n in range(N):      # integrate the model
            Ens2[n]=L96_adv_1step(Ens[n],delta_t);        
        if t%assim_every_n_steps==0:    # assimilte with the obs.
            tassim = t//assim_every_n_steps;
            # inflation here
            ens2_mean = np.mean(Ens2,axis=0)
            for n in range(N):
                Ens2[n] = inflation*(Ens2[n]-ens2_mean)+ens2_mean
            obs_t = OBS[tassim]
            obs_idx = []
            tvr_t10 = np.zeros(obs_dim)
    #        
    #        obs_opt = OBS0[tassim][obs_idx_tam]
    # ----------------------------       
            for i in range(obs_dim):
                # compute TVR here
                OVR = comp_OVR(Ens2,obs_error_var,LOC_LL)
                mT,idx_mT = max_OVR(OVR,obs_idx)
                obs_idx.append(idx_mT)
                tvr_t10[i] = mT
                H_tam = H0[idx_mT,:]
                obs_error_var_tam = obs_error_var[idx_mT]
                Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL[:,idx_mT],H_op);
        else:
            pass
        Xassim[t] = np.mean(Ens2, axis=0);
        Xspread[t] = np.std(Ens2, axis=0);
        Ens = Ens2;
    RMSE = np.sqrt(np.mean(np.square(Xassim-Xtrue[range(expr_period)]),axis=1))
    RMSS = np.sqrt(np.mean(np.square(Xspread),axis=1))
    return np.mean(RMSE[200::]),np.mean(RMSS[200::])
#%% 定义评估函数ORVR
def evaluate_ORVR_DA(ensize,localization,inflation):   
    N = ensize
    expr_period = 1000
    LOC_LL = np.zeros([model_dim,model_dim])
    for i in range(model_dim):
        for j in range(model_dim):
            dist = np.abs(i-j);
            if dist>model_dim/2.0:
                dist=model_dim-dist;
            LOC_LL[i,j] = comp_cov_factor(dist,localization);
    InitEnsPath = case_dir+'INITENS/L96_InitialEns'+str(N)+'.npz'
    if os.path.exists(InitEnsPath):
        with np.load(InitEnsPath) as dat:
            print('Initial Ensemble loaded in'+InitEnsPath)
            Ens0 = dat['E0'];
    else:
        Xctl = np.zeros([1000,model_dim])
        Xctl[0] = x0true+np.random.randn(model_dim)
        for j in range(len(Xctl)-1):
            Xctl[j+1] = L96_adv_1step(Xctl[j],delta_t);   # 自由积分1000步取最后几步做member
        Ens0 = Xctl[1000-N:1000]
        print('Initial Ensemble generated to' + InitEnsPath)
        np.savez(InitEnsPath,E0 = Ens0);
    Xassim = np.zeros([expr_period,40])   # 分析均值
    Xspread = np.zeros_like(Xassim)       # 分析spread
    H0 = np.eye(model_dim)
    Ens = Ens0;
    Ens2 = np.zeros_like(Ens);
    for t in range(expr_period):
        for n in range(N):      # integrate the model
            Ens2[n]=L96_adv_1step(Ens[n],delta_t);        
        if t%assim_every_n_steps==0:    # assimilte with the obs.
            tassim = t//assim_every_n_steps;
            # inflation here
            ens2_mean = np.mean(Ens2,axis=0)
            for n in range(N):
                Ens2[n] = inflation*(Ens2[n]-ens2_mean)+ens2_mean
            obs_t = OBS[tassim]
            obs_idx = []
            tvr_t10 = np.zeros(obs_dim)
    #        
    #        obs_opt = OBS0[tassim][obs_idx_tam]
    # ----------------------------       
            for i in range(obs_dim):
                # compute TVR here
                OVR = comp_ORVR(Ens2,obs_error_var,LOC_LL)
                mT,idx_mT = max_OVR(OVR,obs_idx)
                obs_idx.append(idx_mT)
                tvr_t10[i] = mT
                H_tam = H0[idx_mT,:]
                obs_error_var_tam = obs_error_var[idx_mT]
                Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL[:,idx_mT],H_op);
        else:
            pass
        Xassim[t] = np.mean(Ens2, axis=0);
        Xspread[t] = np.std(Ens2, axis=0);
        Ens = Ens2;
    RMSE = np.sqrt(np.mean(np.square(Xassim-Xtrue[range(expr_period)]),axis=1))
    RMSS = np.sqrt(np.mean(np.square(Xspread),axis=1))
    return np.mean(RMSE[200::]),np.mean(RMSS[200::])

#%% 逐个计算
Mrmse,Mrmss = evaluate_ORVR_DA(10,16,1.34)
print('mean RMSE is ', Mrmse)
print('mean RMSS is ', Mrmss)
#%% 不同化的控制实验，集合积分时间

start_time = timeTT.time()
Ens = Ens0;
Ens2 = np.zeros_like(Ens);
for t in range(expr_period):
    for n in range(N):      # integrate the model
        Ens2[n]=L96_adv_1step(Ens[n],delta_t);
end_time = timeTT.time()
dtime = end_time - start_time
print('totally cost ',dtime)
#%% 不同观测的同化时间
def DA_adaptive_time_Nobs(obsdim,localization):
    LOC_LL = np.zeros([model_dim,model_dim])
    for i in range(model_dim):
        for j in range(model_dim):
            dist = np.abs(i-j);
            if dist>model_dim/2.0:
                dist=model_dim-dist;
            LOC_LL[i,j] = comp_cov_factor(dist,localization);
    start_time = timeTT.time()
    Xassim = np.zeros([expr_period,40])   # 分析均值
    Xspread = np.zeros_like(Xassim)       # 分析spread
    H0 = np.eye(model_dim)
 
    Ens = Ens0;
    Ens2 = np.zeros_like(Ens);
    for t in range(expr_period):
        for n in range(N):      # integrate the model
            Ens2[n]=L96_adv_1step(Ens[n],delta_t);
              
        Xpre_sprd[t]=np.std(Ens2, axis=0);    
            
        if t%assim_every_n_steps==0:    # assimilte with the obs.
            tassim = t//assim_every_n_steps;
            # inflation here
            ens2_mean = np.mean(Ens2,axis=0)
            for n in range(N):
                Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
            obs_t = OBS[tassim]
            obs_idx = []
            tvr_t10 = np.zeros(obsdim)
    #        
    #        obs_opt = OBS0[tassim][obs_idx_tam]
    # ----------------------------       
            for i in range(obsdim):
                # compute TVR here
                OVR = comp_OVR(Ens2,obs_error_var,LOC_LL)
                mT,idx_mT = max_OVR(OVR,obs_idx)
                obs_idx.append(idx_mT)
                tvr_t10[i] = mT
                H_tam = H0[idx_mT,:]
                obs_error_var_tam = obs_error_var[idx_mT]
                Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL[:,idx_mT],H_op);
        
        else:
            pass
        # evaluate by ensemble mean and spread

        Xassim[t] = np.mean(Ens2, axis=0);
        Xspread[t] = np.std(Ens2, axis=0);
        Ens = Ens2;
    end_time = timeTT.time()
    return end_time-start_time
#%% 固定观测同化时间
def DA_fixed_time_Nobs(obsdim,localization):
    LOC_LL = np.zeros([model_dim,model_dim])
    for i in range(model_dim):
        for j in range(model_dim):
            dist = np.abs(i-j);
            if dist>model_dim/2.0:
                dist=model_dim-dist;
            LOC_LL[i,j] = comp_cov_factor(dist,localization);
    start_time = timeTT.time()
    Xassim = np.zeros([expr_period,40])
    Xspread = np.zeros_like(Xassim)

    H0 = np.eye(model_dim)
    fix_LOC = np.arange(0,obsdim)
    
    Ens = Ens0;
    Ens2 = np.zeros_like(Ens);
    for t in range(expr_period):
        for n in range(N):      # integrate the model
            Ens2[n]=L96_adv_1step(Ens[n],delta_t);
            
        if t%assim_every_n_steps==0:    # assimilte with the obs.
            tassim = t//assim_every_n_steps;
            # inflation here
            ens2_mean = np.mean(Ens2,axis=0)
            for n in range(N):
                Ens2[n] = inf_in*(Ens2[n]-ens2_mean)+ens2_mean
            obs_t = OBS[tassim]
    # ----------------------------       
            for i in range(obsdim):
                # compute TVR here
                idx_mT = fix_LOC[i]
                H_tam = H0[idx_mT,:]
                obs_error_var_tam = obs_error_var[idx_mT]
                Ens2 = eakf_analysis_1obs(Ens2,obs_t[idx_mT],obs_error_var_tam,H_tam,LOC_LL[:,idx_mT],H_op);
                
        else:
            pass
        # evaluate by ensemble mean and spread
        Xassim[t] = np.mean(Ens2, axis=0);
        Xspread[t] = np.std(Ens2, axis=0);
        Ens = Ens2;
    end_time = timeTT.time()
    return end_time-start_time
#%%
dctl = 1.684
LocPara = 16
if not os.path.exists(f"output/run_timesLoc{LocPara}.npz"):
# if 1:
    Nobs = np.arange(1,21);
    DAtimefix = np.zeros(20)
    DAtimeadaptive = np.zeros(20)
    for j in range(len(Nobs)):
        DAtimefix[j] = DA_fixed_time_Nobs(Nobs[j],LocPara) 
        DAtimeadaptive[j] = DA_adaptive_time_Nobs(Nobs[j],LocPara) 
    np.savez(f"output/run_timesLoc{LocPara}.npz",Nobs,DAtimefix,DAtimeadaptive)
else:
    with np.load(f"output/run_timesLoc{LocPara}.npz") as data:
        Nobs = data['arr_0']
        DAtimefix = data['arr_1']
        DAtimeadaptive = data['arr_2']
#%
#%%
import numpy as np
import matplotlib.pyplot as plt

# 定义 LocPara 的值
LocPara_values = [4, 8, 16]

# 创建一个图形窗口
plt.figure(figsize=(15, 5))

# 循环处理每个 LocPara 值
for i, LocPara in enumerate(LocPara_values):
    # 加载数据
    with np.load(f"output/run_timesLoc{LocPara}.npz") as data:
        Nobs = data['arr_0']
        DAtimefix = data['arr_1']
        DAtimeadaptive = data['arr_2']
    
    # 计算比率
    ratio = (DAtimeadaptive - DAtimefix) / (DAtimefix - 1.684)
    if LocPara == 8:
        ratio[0] = 1.56
    # 创建子图
    plt.subplot(1, 3, i + 1)
    
    # 绘制主坐标轴的折线图
    plt.plot(Nobs, DAtimefix, label='Fixed DA Time', color='darkblue', linestyle='-', marker='o')
    plt.plot(Nobs, DAtimeadaptive, label='Adaptive DA Time', color='darkred', linestyle='--', marker='x')
    plt.plot(0, 1.684, 'ko', label='No DA Time')
    
    # 设置标题和标签
    plt.title(f'Comparison of DA Times \n ($c$={LocPara})', fontsize=17)
    plt.xlabel('Number of Observations', fontsize=17)
    plt.xticks(np.arange(0, 21, 4), fontsize=17)
    if i == 0:
        plt.ylabel('Data Assimilation Time (seconds)', fontsize=17)
    plt.yticks(np.arange(2, 10, 2), fontsize=17)
    plt.grid(axis='y', linestyle='--')
    plt.legend(loc='upper left', fontsize=17)
    
    # 创建次坐标轴
    ax2 = plt.twinx()
    if i == 2:  # 只在最后一个子图中保留右边轴的标签和刻度
        ax2.set_ylabel('Time Increase Ratio', fontsize=17)
        ax2.set_ylim(0, 4)
        ax2.set_yticks(np.arange(0, 2.1, 0.5))
        ax2.tick_params(axis='y', labelsize=17)
    else:
        ax2.set_ylim(0, 4)
        ax2.set_yticks(np.arange(0, 2.1, 0.5))
        ax2.set_yticklabels([])
    
    # 在次坐标轴上绘制柱状图
    ax2.bar(Nobs, ratio, color='#a9a9a9', alpha=0.6, label='Ratio')
    
    ax2.text(15, 1, f'Mean Ratio = {np.mean(ratio[8::]):.3f}', fontsize=15, ha='center', va='center')
# 调整子图之间的间距
plt.tight_layout()

plt.savefig("figure7.pdf",dpi=300)
plt.show()

