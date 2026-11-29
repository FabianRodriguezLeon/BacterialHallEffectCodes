#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  2 01:35:00 2026

@author: fabianrodriguez
"""

import os
os.environ["PATH"] += os.pathsep + "/Library/TeX/texbin"

import numpy as np
import scienceplots
import matplotlib.pyplot as plt
import scipy as sp
import matplotlib.ticker as ticker
from scipy.special import factorial, hermite
from scipy.integrate import quad

from scipy.integrate import simpson
from scipy.integrate import cumulative_simpson


# Initial parameters (um and s units considered)
V = 27
nu_0 = 0.22
b = 5
alpha = 0.33
lamb = 1.62
d = 3 #Dimension
H = 50
rho_0 = 1
kappa = 3 #Inverse proportionality constant

#lp reescaled

lp = 1/(kappa*b)

#Fixed memory value for E. coli
tau = 19

# b_mn matrix for the linear case
def b_mn(m,n):
    Hn, Hm = hermite(n), hermite(m)
    def integrand(x):
        return np.exp(lamb*x - x**2/2) * Hn(x/np.sqrt(2)) * Hm(x/np.sqrt(2))
    integral, error = quad(integrand, -np.inf, np.inf)
    return (1/np.sqrt(2 * np.pi * 2**(m + n) *factorial(n)*factorial(m))) * integral

# c_mn1 matrix
def c_mn1(m,n,tau):
    delta_mn = 1 if m==n else 0
    result = nu_0*tau*b_mn(m,n)*(1-alpha) + m*delta_mn
    return result

#Sources

def h_n(n, tau):
    delta_1n = 1 if n == 1 else 0
    return - ((nu_0 * tau)**2) * b * delta_1n

def g_n(n, tau):
    delta_0n = 1 if n==0 else 0 
    return -((nu_0 * tau)**2 )* delta_0n

N = 10 #Define the truncation of the linear system (we utilized N = 10 for all plots)

#Construct the matrix elements based on the above analytical expresions
C = np.array([[c_mn1(m, n, tau) for n in range(N)] for m in range(N)])
h = np.array([h_n(n, tau) for n in range(N)])
g = np.array([g_n(n, tau) for n in range(N)])
CC = C @ C
hattau = nu_0 * tau
I = np.eye(N)

#Flow velocity range
u_maxs = [10, 30, 50, 70]

#Define vorticity profile for Poiseuille
def omega(z, umax):
    return umax*z/H #we set zeta = z_physical/H

#Microchannel dimensions
z = np.linspace(-H, H, 1000)/H #zeta = z_physical/H

#Dictionaries for transport coefficient values as function of vorticity (w). Each key correspond
#to a diferent flow velocity magnitude (u_maxs). 
mu_para = {}
mu_perp = {}
mu_omega = {}
D_para = {}
D_perp = {}
D_omega = {}
for um in u_maxs:
    
    w = omega(z, um)
    
    P0 = np.zeros_like(w)
    R0 = np.zeros_like(w)
    O0 = np.zeros_like(w)
    Q0 = np.zeros_like(w)
    S0 = np.zeros_like(w)
    T0 = np.zeros_like(w)
    
    for i, wi in enumerate(w):
        
        #Define the Hermitian A matrix
        A = CC + (wi*tau)**2 * I  
        
        #Solve for each coefficient arragement
        P = np.linalg.solve(A, g)
        R = np.linalg.solve(A, h)
        O = C @ P / hattau
        Q = C @ R / hattau
        S = hattau*np.linalg.solve(C, P)
        T = hattau*np.linalg.solve(C, R)
        
    #Select the relevant contributions
        
    #Parallel to the signals
        P0[i] = P[0]
        R0[i] = R[0]
    #Perpendicular to the signals
        O0[i] = O[0]
        Q0[i] = Q[0]
            
    #Along the rotation axis
        S0[i] = S[0]
        T0[i] = T[0]
        
    #Define the transport coefficients
     
    D_para[um] = -O0*(V**2)/(d*nu_0) 
    D_perp[um] = -P0*(V**2)/(d*nu_0**2)*w
    mu_para[um] = Q0*(V**2)/(d*hattau)
    mu_perp[um] = (V**2)/(d*nu_0*hattau)*R0*w  
  
    
rho_graph = {}
Jx_graph = {}
drho_dz_graph = {}
for um in u_maxs:
    D_para_vals  = D_para[um] 
    D_perp_vals =  D_perp[um] 
    mu_para_vals = mu_para[um] 
    mu_perp_vals = mu_perp[um]  

    integrand = mu_para_vals/D_para_vals
    z_fis = H*z
    int_c = cumulative_simpson(integrand, x=z_fis, initial=0)

    #Bacterial density
    rho = rho_0 * np.exp(lp * int_c) 
    norm = simpson(rho, x=z_fis)
    rho_graph[um] = 2*H*rho/norm 
    
    #Rate of change of bacterial density
    drho_dz_graph[um] = lp * integrand *rho
    
    #Bacterial current
    term1 = -lp*mu_perp_vals*rho
    term2 = rho * um* (1 - z**2)
    term3 = lp * (D_perp_vals * mu_para_vals)/(D_para_vals)*rho 
    Jx = term1 + term2 + term3
    Jx_graph[um] = Jx
    
 
    
##########################################################################    

pt = 1./72.27 # Hundreds of years of history... 72.27 points to an inch.

jour_sizes = {"PRE": {"onecol": 246.*pt, "twocol": 510.*pt},
              "CQG": {"onecol": 374.*pt}, # CQG is only one column
              # Add more journals below. Can add more properties to each journal
             }
golden = (1 + 5 ** 0.5) / 2

textwidth = 3.31314
aspect_ratio = 6/8
scale = 1
figwidth = textwidth * scale
figheight = figwidth * aspect_ratio

plt.style.use(["science"])  # Need SciencePlots pip package
import matplotlib
matplotlib.use("pgf")

matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "font.family": "serif",
    "text.usetex": True,
    "pgf.rcfonts": False,
    "font.size": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "pgf.preamble": "\n".join([
        r"\usepackage{siunitx}",
        r"\usepackage{amsmath}",
        r"\usepackage{amssymb}",
    ]),
})


import string
from matplotlib.transforms import ScaledTranslation


fig, axes = plt.subplots(1, 2, figsize=(figwidth, figheight))
ax1 = axes[0]
ax2 = axes[1]


#Bacterial density
for vm, rho in rho_graph.items():
    ax1.plot(z, rho, linewidth=1.2)

ax1.locator_params(axis='y', nbins=6)
plt.locator_params(axis='x', nbins=4)
ax1.ticklabel_format(axis='y', style='sci', scilimits=(0, 0), useMathText=True)
ax1.set_xlabel(r'$z/H$')
ax1.set_ylabel(r'$\hat\rho(z)$')
ax1.grid(False)
ax1.margins(x=0)

#Laboratory bacterial current
for vm, Jx in Jx_graph.items():
    ax2.plot(z, Jx/(rho_0*V), linewidth=1.2)

ax2.locator_params(axis='y', nbins=6)
plt.locator_params(axis='x', nbins=3)
ax2.set_xlabel(r'$z/H$')
ax2.set_ylabel(r'$J_{{lab}}^x(z)/(\rho_0 V)$')
ax2.grid(False)
ax2.margins(x=0)
ax2.axhline(0, color='black', lw=0.8, alpha=0.6, linestyle='--')

#Labels (a), (b), (c), etc
labels_abc = string.ascii_lowercase
for i, ax in enumerate(axes.flat):    
    ax.text(
        0.0, 1.0, f"({labels_abc[i]})", transform=(
            ax.transAxes + ScaledTranslation(-40/72, -0/72, fig.dpi_scale_trans)))



plt.tight_layout()

plt.savefig('PoiseuilleZsignal.pgf')
plt.savefig('PoiseuilleZsignal.pdf')

plt.close(fig) 

