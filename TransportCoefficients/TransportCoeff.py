#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jul 14 17:29:58 2026

@author: Fabian Rodriguez-Leon
"""


import numpy as np
import scienceplots
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from scipy.special import factorial, hermite
from scipy.integrate import quad


#Initial parameters
V = 1
nu_0 = 1
b = 1
alpha_is = 0
lamb = 1
d = 3 #Dimension

lp = 1 #Note that the lp value is not relevant for the preceding plots

#Define the memory regimes. In this case we consider
# short memory (0.1s), moderate memory (1s), and long memory (10s)
taus = [0.1, 1, 10]

# b_mn for the linear case
def b_mn(m,n):
    Hn, Hm = hermite(n), hermite(m)
    def integrand(x):
        return np.exp(lamb*x - x**2/2) * Hn(x/np.sqrt(2)) * Hm(x/np.sqrt(2))
    integral, error = quad(integrand, -np.inf, np.inf)
    return (1/np.sqrt(2 * np.pi * 2**(m + n) *factorial(n)*factorial(m))) * integral 

# c_mn1 matrix
def c_mn1(m,n,tau):
    delta_mn = 1 if m==n else 0
    result = nu_0*tau*b_mn(m,n) + m*delta_mn
    return result

#Source terms
def h_n(n, tau):
    delta_1n = 1 if n == 1 else 0
    return - ((nu_0 * tau)**2) * b * delta_1n

def g_n(n, tau):
    delta_0n = 1 if n==0 else 0 
    return -((nu_0 * tau)**2 )* delta_0n


#Define the range of the vorticity magnitude 
w = np.linspace(0, 15, 500)


#Dictionaries for transport coefficient values as function of vorticity (w). Each key correspond
#to a diferent memory regime (tau)
mu_para = {}
mu_perp = {}
mu_omega = {}
D_para = {}
D_perp = {}
D_omega = {}
for tau in taus:

    N = 10 #Define the truncation of the linear system (we utilized N = 10 for all plots)

    #Construct the matrix elements based on the above analytical expresions
    C = np.array([[c_mn1(m, n, tau) for n in range(N)] for m in range(N)]) 
    h = np.array([h_n(n, tau) for n in range(N)])
    g = np.array([g_n(n, tau) for n in range(N)])

    #Dimensionless memory parameter
    hattau = nu_0 * tau
    CC = C@C
    I = np.eye(N)
    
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
    #Diffusions
    D_para[tau] = -O0*(V**2)/(d*nu_0) 
    D_perp[tau] = -P0*(V**2)/(d*nu_0**2)*w
    D_omega[tau] = -S0*(V**2)/(d*nu_0**3)*w**2
    

    #Introduce the reescaling factor tau**(0.5) for the mobilities 
    #such that the reescaled mobilities have comparable values in the figure. 
    factor = tau**(0.5)/(V*nu_0**(0.5))

    #Mobilities
    mu_para[tau] = factor*Q0*(V**2)/(d*hattau)
    mu_perp[tau] = factor*(V**2)/(d*nu_0*hattau)*R0*w
    mu_omega[tau] = factor*(V**2)/(d*nu_0**2 *hattau )*T0*w**2
    
 
    

##########################################################################    

pt = 1./72.27 # Hundreds of years of history... 72.27 points to an inch.

jour_sizes = {"PRE": {"onecol": 246.*pt, "twocol": 510.*pt},
              "CQG": {"onecol": 374.*pt}, # CQG is only one column
              # Add more journals below. Can add more properties to each journal
             }
golden = (1 + 5 ** 0.5) / 2

textwidth = 7.05826 
aspect_ratio = 2/4
scale = 1
figwidth = textwidth * scale
figheight = figwidth * aspect_ratio

plt.style.use(["science"])  # Need SciencePlots pip package
import matplotlib
matplotlib.use("pgf")

matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
    "font.family": "serif",
    "text.usetex": True,
    "pgf.rcfonts": False,
    "font.size": 10,          
    "axes.labelsize": 10,     
    "xtick.labelsize": 10,    
    "ytick.labelsize": 10,    
    "legend.fontsize": 10,    
})
import string
from matplotlib.transforms import ScaledTranslation

fig, axes = plt.subplots(2, 3, figsize=(figwidth, figheight), sharex=True)
(ax_mu_para, ax_mu_perp, ax_mu_omega) = axes[0]
(ax_D_para, ax_D_perp, ax_D_omega) = axes[1]

def plot_panel(ax, data_dict, ylabel):
    for tau, y in data_dict.items():
        ax.plot(w, y, linewidth=1.2)
    ax.set_ylabel(ylabel, rotation=0, labelpad=15)
    ax.axhline(0, color='black', lw=0.8, alpha=0.6, linestyle='dashed')
    ax.locator_params(axis='y', nbins=5)
    ax.grid(False)
    ax.margins(x=0)

#Mobilities
plot_panel(ax_mu_para,  mu_para,  r'$\hat{\mu}_{\parallel}$')
plot_panel(ax_mu_perp,  mu_perp,  r'$\hat{\mu}_{\perp}$')
plot_panel(ax_mu_omega, mu_omega, r'$\hat{\mu}_{\Omega}$')

#Diffusions
plot_panel(ax_D_para,  D_para,  r'$\hat{D}_{\parallel}$')
plot_panel(ax_D_perp,  D_perp,  r'$\hat{D}_{\perp}$')
plot_panel(ax_D_omega, D_omega, r'$\hat{D}_{\Omega}$')

for ax in axes[1]:
    ax.set_xlabel(r'$\Omega/\nu_0$')   
    
#Labels (a), (b), (c), etc
labels_abc = string.ascii_lowercase
for i, ax in enumerate(axes.flat):    
    ax.text(
        0.0, 1.0, f"({labels_abc[i]})", transform=(
            ax.transAxes + ScaledTranslation(-40/72, -0/72, fig.dpi_scale_trans)))

fig.tight_layout()
plt.savefig("TransportCoefficients.pgf")
plt.savefig('TransportCoefficients.pdf')


