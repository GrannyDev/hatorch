import pickle

import torch
import torch.nn.functional as F
import math
from torch.autograd import Variable
import matplotlib.pyplot as plt
import matplotlib

from hatorch.quantizers.weights.lsqweigths import LsqWeightsQuantizer
from hatorch.quantizers.weights.lsqweigthsrscm import LsqWeightsRscmQuantizer

matplotlib.use("pgf")
matplotlib.rcParams.update({
    "pgf.texsystem": "pdflatex",
    'font.family': 'serif',
    'text.usetex': True,
    'pgf.rcfonts': False,
})

####################################################################################################
# Stolen from hustzxd's github : https://github.com/hustzxd/LSQuantization/blob/master/STE_LSQ.ipynb
####################################################################################################

nbits = 4
Qn = -2 ** (nbits - 1)
Qp = 2 ** (nbits - 1) - 1
# g = math.sqrt(weight.numel() * Qp)
g = 1

targets = torch.tensor([-20, -13, -8, -6, -5, -3, -2, -1, 0, 1, 2, 4, 5, 7, 12, 19], dtype=torch.float).to("cpu")

Qn_rscm = torch.min(targets).item()
Qp_rscm =torch.max(targets).item()
g = 1

ws = []
wqs_int4 = []
wqs_rscm = []
alpha_grads_int4 = []
alpha_grads_rscm = []


# Compute for both quantizers
for i in range(4100):
    value = (i * 0.01) - 21
    weight = Variable(torch.Tensor([value]), requires_grad=True)
    alpha_int4 = torch.ones(1, requires_grad=True)
    alpha_rscm = torch.ones(1, requires_grad=True)

    ws.append(weight.data.item())

    # INT4 quantization
    w_q_int4 = LsqWeightsQuantizer.apply(weight, alpha_int4, Qn, Qp, g)
    wqs_int4.append(w_q_int4.data.item())
    w_q_int4.backward(retain_graph=True)
    alpha_grads_int4.append(alpha_int4.grad.item())

    # RSCM quantization (run separately to prevent in-place gradient overwrite)
    weight_rscm = Variable(torch.Tensor([value]), requires_grad=True)
    w_q_rscm = LsqWeightsRscmQuantizer.apply(weight_rscm, alpha_rscm, targets, Qn_rscm, Qp_rscm, g)
    wqs_rscm.append(w_q_rscm.data.item())
    w_q_rscm.backward(retain_graph=True)
    alpha_grads_rscm.append(alpha_rscm.grad.item())

# Plot vhat comparison
plt.subplot(2, 1, 1)
plt.plot(ws, wqs_int4, label='INT4', color='#5e81ac', alpha=0.8)
plt.plot(ws, wqs_rscm, label='Fig. 6', color='#b48ead', alpha=0.8)
plt.title('LSQ quantizer for INT4 and the RSCM in Fig. 6', fontsize=15)
plt.ylabel('vhat', fontsize=15)
plt.legend()

# Plot gradient comparison
plt.subplot(2, 1, 2)
plt.plot(ws, alpha_grads_int4, label='INT4', color='#5e81ac', alpha=0.8)
plt.plot(ws, alpha_grads_rscm, label='Fig. 6', color='#b48ead', alpha=0.8)
plt.xlabel('v', fontsize=15)
plt.ylabel('dvhat/ds', fontsize=15)
plt.legend()

plt.tight_layout()
plt.savefig("lsq_comparison.pgf", format='pgf')
#plt.show()
