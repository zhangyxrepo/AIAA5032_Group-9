"""Fixed spectral projector and post-AdamW update (not gradient projection)."""
import torch


class GramAccumulator:
    def __init__(self, dim, device='cpu'):
        self.gram = torch.zeros(dim, dim, dtype=torch.float64, device=device)
        self.count = 0

    @torch.no_grad()
    def add(self, vectors):
        if vectors.ndim < 2 or vectors.shape[-1] != self.gram.shape[0]:
            raise ValueError("reference activation width mismatch")
        x = vectors.detach().reshape(-1, self.gram.shape[0]).to(self.gram)
        if not torch.isfinite(x).all(): raise ValueError('non-finite reference activation')
        self.gram.addmm_(x.T, x)
        self.count += x.shape[0]

    def finalize(self, relative_threshold):
        if self.count == 0 or not 0 <= relative_threshold <= 1: raise ValueError('invalid reference statistics')
        vals, vecs = torch.linalg.eigh((self.gram+self.gram.T)/2)
        if vals[-1] <= 0: raise ValueError('zero-energy reference')
        threshold = relative_threshold * vals[-1]
        weak = vals <= threshold
        return {'basis': vecs[:,weak].cpu().contiguous(),
                'protected': vecs[:,~weak].cpu().contiguous(),
                'eigenvalues': vals.cpu(), 'epsilon': float(threshold), 'count': self.count}


def projected_step(delta, basis):
    if delta.ndim != 2 or basis.ndim != 2 or delta.shape[1] != basis.shape[0]:
        raise ValueError('incompatible weight / projector dimensions')
    u = basis.to(device=delta.device, dtype=delta.dtype)
    return (delta @ u) @ u.T


class ProjectedAdamW(torch.optim.AdamW):
    """AdamW maintains ordinary moments, then replaces its signed weight step.

    The selected parameters must be float32/64, avoiding BF16 quantization of
    small updates. Other trainable language parameters receive normal AdamW.
    """
    def __init__(self, params, projectors, **kwargs):
        super().__init__(params, **kwargs)
        owned = {id(p) for g in self.param_groups for p in g['params']}
        self.projectors = {}
        shared = {}
        for p, basis in projectors.items():
            if id(p) not in owned or p.ndim != 2 or p.dtype not in (torch.float32,torch.float64):
                raise ValueError('projected parameter must be owned 2-D FP32/FP64 weight')
            if basis.ndim != 2 or basis.shape[0] != p.shape[1] or basis.shape[1] > basis.shape[0]: raise ValueError('projector width mismatch')
            if not torch.isfinite(basis).all(): raise ValueError('nonfinite basis')
            key = (id(basis), p.device, p.dtype)
            if key not in shared:
                shared[key] = basis.detach().to(device=p.device, dtype=p.dtype)
            self.projectors[p] = shared[key]
        self.last_diagnostics = {}

    @torch.no_grad()
    def step(self, closure=None, *, diagnostics=False):
        if closure is not None: raise ValueError('closure not supported')
        # AdamW is separable by parameter. Process selected weights individually to
        # bound temporary storage by the largest selected matrix, not all 54.
        # The non-projected weights retain the native batched optimizer path.
        self.last_diagnostics = {}
        groups = self.param_groups
        try:
            for group in groups:
                original = group['params']
                try:
                    self.param_groups = [group]
                    group['params'] = [p for p in original if p not in self.projectors]
                    if group['params']:
                        super().step()
                    for p in original:
                        if p not in self.projectors or p.grad is None:
                            continue
                        before = p.detach().clone()
                        group['params'] = [p]
                        super().step()
                        delta = p - before
                        p.copy_(before + projected_step(delta, self.projectors[p]))
                        if diagnostics:
                            actual = p-before
                            residual = actual-projected_step(actual,self.projectors[p])
                            self.last_diagnostics[p] = {'proposed_norm': float(delta.norm()),
                                'applied_norm': float(actual.norm()), 'off_subspace_norm': float(residual.norm())}
                        del before, delta
                        if diagnostics:
                            del actual, residual
                finally:
                    group['params'] = original
        finally:
            self.param_groups = groups
        return None
