
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from scipy.integrate import odeint
import networkx as nx

# Parameters for FHN model
a, b, tau = 0.7, 0.8, 12.5
epsilon = 0.08  # timescale separation
D = 0.1 # diffusive coupling strength
N = 100   # number of neurons

G = nx.watts_strogatz_graph(N, 2, 0.)  # Create a Watts-Strogatz small-world network
A = nx.to_numpy_array(G)  # Adjacency matrix of the network

# FHN dynamics with diffusive coupling
def fhn_ring(y, t, N, D, a, b, tau, I_ext):
    u = y[:N]
    w = y[N:]
    du_dt = np.zeros(N)
    dw_dt = np.zeros(N)
    
    # Apply diffusive coupling on u
    for i in range(N):
        left = sum(u[i-1:i-7]) if i > 0 else sum(u[N-1:N-7])
        right = sum(u[(i+1) % N : (i+7) % N])
    coupling = D * np.dot(A, u) #(left + right - 6 * u[i])
    du_dt = u - u**3 / 3 - w + I_ext + coupling
    dw_dt = epsilon * (u + a - b * w) / tau
    return np.concatenate([du_dt, dw_dt])

# Initial conditions: random small perturbations
np.random.seed(42) #
u0 = np.zeros(N)
w0 = np.zeros(N)
#range = 23,27
#ln = len(range)
#u0[20:30] = np.random.rand(10) * 7.1
#w0[20:30] = np.random.rand(10) * 7.1
I_ext = np.zeros(N)  # External input current for each neuron
I_ext[20:30] = np.random.uniform(0.9, 1.1, 10)  # External input current for each neuron
#u0[10:40] = np.ones(30) * 50 
y0 = np.concatenate([u0, w0])

# Time array
t = np.linspace(0, 2000, 10000)

# Solve ODEs
sol = odeint(fhn_ring, y0, t, args=(N, D, a, b, tau, I_ext))
u = sol[:, :N]

# Plot u vs time for all neurons
plt.figure(figsize=(10, 6))
plt.subplot(2, 1, 1)
for i in range(N):
    plt.plot(t, u[:, i], label=f'Neuron {i+1}', alpha=0.8)
plt.title(f'Synchronized FHN Neurons in Ring Network (Diffusive Coupling = {D})')
plt.xlabel('Time')
plt.ylabel('Membrane Potential (u)')
plt.grid(True)
plt.tight_layout()

plt.subplot(2, 1, 2)
plt.imshow(u, aspect='auto', origin='lower', cmap='viridis')
plt.colorbar(label='Membrane Potential (u)')
#plt.savefig(f'Images1/Coupling={D}_I={I_ext}.png')
plt.show()
