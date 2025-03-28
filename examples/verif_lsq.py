import pickle

import torch
import torch.nn.functional as F
import math
from torch.autograd import Variable
import matplotlib.pyplot as plt

from hatorch.quantizers.weights.lsqweigths import LsqWeightsQuantizer
from hatorch.quantizers.weights.lsqweigthsrscm import LsqWeightsRscmQuantizer

####################################################################################################
# Stolen from hustzxd's github : https://github.com/hustzxd/LSQuantization/blob/master/STE_LSQ.ipynb
####################################################################################################

nbits = 3
Qn = -2 ** (nbits - 1)
Qp = 2 ** (nbits - 1) - 1
# g = math.sqrt(weight.numel() * Qp)
g = 1

ws = []
wqs = []
alpha_grads = []
targets = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float).to("cpu")

for i in range(1000):
    weight = Variable(torch.Tensor([(i * 0.01) - 5]), requires_grad=True)
    alpha = torch.ones(1, requires_grad=True)
    ws.append(weight.data[0])
    w_q = LsqWeightsRscmQuantizer.apply(weight, alpha, targets, Qn, Qp, g)
    wqs.append(w_q.data[0])
    w_q.backward(retain_graph=True)
    alpha_grads.append(alpha.grad)

with open('quantizers/alpha_grad_rscmlsq.pkl', 'wb') as output:
     pickle.dump(alpha_grads, output)


plt.subplot(2, 1, 1)

plt.plot(ws, wqs)
plt.title('LSQuantization')
plt.ylabel('vhat')

plt.subplot(2, 1, 2)

plt.plot(ws, alpha_grads)
plt.ylabel('\partial vhat / alpha')
plt.xlabel('v')

plt.show()