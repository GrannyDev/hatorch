import torch
from torch.autograd import Variable
import matplotlib.pyplot as plt
import matplotlib

from hatorch.quantizers.autograd.lsq_uniform_quantizer import LsqUniformQuantizer

# matplotlib.use("pgf")
# matplotlib.rcParams.update({
#     "pgf.texsystem": "pdflatex",
#     'font.family': 'serif',
#     'text.usetex': True,
#     'pgf.rcfonts': False,
# })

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
for i in range(2000):
    value = (i * 0.01) - 10
    weight = Variable(torch.Tensor([value]), requires_grad=True)
    alpha_int4 = torch.ones([], requires_grad=True)
    bias_int4 = torch.zeros([], requires_grad=True)
    is_init = torch.Tensor([True])

    ws.append(weight.data.item())

    # INT4 quantization
    w_q_int4 = LsqUniformQuantizer.apply(weight, alpha_int4, bias_int4, Qn, Qp, g)
    wqs_int4.append(w_q_int4.data.item())
    w_q_int4.backward(retain_graph=True)
    alpha_grads_int4.append(alpha_int4.grad.item())

# Plot vhat comparison
plt.subplot(2, 1, 1)
plt.plot(ws, wqs_int4, label='INT4', color='#5e81ac', alpha=0.8)
# plt.plot(ws, wqs_rscm, label='Fig. 6', color='#b48ead', alpha=0.8)
plt.title('LSQ quantizer for INT4', fontsize=15)
plt.ylabel('vhat', fontsize=15)
plt.legend()

# Plot gradient comparison
plt.subplot(2, 1, 2)
plt.plot(ws, alpha_grads_int4, label='INT4', color='#5e81ac', alpha=0.8)
# plt.plot(ws, alpha_grads_rscm, label='Fig. 6', color='#b48ead', alpha=0.8)
plt.xlabel('v', fontsize=15)
plt.ylabel('dvhat/ds', fontsize=15)
plt.legend()

plt.tight_layout()
# plt.savefig("lsq_comparison.pgf", format='pgf')
plt.show()
