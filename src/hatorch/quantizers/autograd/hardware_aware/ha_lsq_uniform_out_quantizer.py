import torch
from torch.autograd import Function

class HaLsqUniformOutQuantizer(torch.autograd.Function):
    @staticmethod
    def forward(ctx,
                x: torch.Tensor,
                bias: torch.Tensor,
                scale_w: torch.Tensor,
                scale_a: torch.Tensor,
                qn: int,
                qp: int) -> torch.Tensor:
        """
        x       : int32 accumulator Tensor, shape [N, C, ...]
        bias    : float32 bias per-channel (shape [C] or scalar or None)
        scale_w : float32 weight scale (shape [C] or scalar)
        scale_a : float32 activation scale (shape [C] or scalar)
        qn, qp  : integer min/max output levels
        """
        k = torch.arange(qn+1, qp+1, device=x.device, dtype=torch.float32)
        sa = scale_a.to(x.device).float()
        sw = scale_w.to(x.device).float()
        if bias is not None:
            b = bias.to(x.device).float()
        else:
            b = torch.zeros_like(sa)

        raw = ((k.unsqueeze(-1) - 0.5) * sa.view(1, -1) - b.view(1, -1)) \
              / sw.view(1, -1)
        if raw.shape[1] == 1:
            raw = raw.view(-1)
        T = torch.ceil(raw).to(torch.int32)

        N, C = x.shape[0], x.shape[1]
        x_flat = x.permute(1, 0, *range(2, x.dim())).reshape(C, -1)

        if T.dim() == 2:
            Tc = T.transpose(0, 1)
        else:
            Tc = T.unsqueeze(0).expand(C, -1)


        idx_cm = (x_flat.unsqueeze(2) >= Tc.unsqueeze(1)).sum(dim=2)
        y_cm = idx_cm.to(torch.int32) + qn
        y_cm = y_cm.clamp(qn, qp)
        y = y_cm.reshape([C, *x.shape[0:1], *x.shape[2:]]).permute(1, 0, *range(2, x.dim()))

        return y.to(torch.float32)

    @staticmethod
    def backward(ctx, grad_out):
        # straight-through estimator
        return grad_out, None, None, None, None, None
