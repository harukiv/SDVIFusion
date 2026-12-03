import torch

class FisherEWC:
    def __init__(self, model):
        self.model = model
        self.fisher = {}
        self.params_old = {}

    def snapshot_params(self):
        self.params_old = {}
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                self.params_old[name] = p.detach().clone()

    def ewc_loss(self, lambda_ewc=1.0):
        if len(self.fisher) == 0 or len(self.params_old) == 0:
            return None

        loss = None

        for name, p in self.model.named_parameters():
            if name in self.fisher and name in self.params_old:
                fisher = self.fisher[name].to(p.device)
                old_p = self.params_old[name].to(p.device)

                term = torch.sum(fisher * (p - old_p) ** 2)
                loss = term if loss is None else loss + term

        if loss is None:
            return None

        return lambda_ewc * loss

    def estimate_fisher(self, dataloader, spin, tcf, adapter, task_model, task_loss_fn, fusion_loss_fn,
                        task_name, device, max_batches=50, use_task_loss=True):
        fisher = {}
        for name, p in self.model.named_parameters():
            if p.requires_grad:
                fisher[name] = torch.zeros_like(p, device=device)

        spin.eval()
        tcf.eval()
        adapter.eval()
        task_model.eval()

        num_batches = 0

        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= max_batches:
                break

            image_ir = batch["ir"].to(device)
            image_vis = batch["vis_rgb"].to(device)
            image_y = batch["vis_y"].to(device)
            cb = batch["cb"].to(device)
            cr = batch["cr"].to(device)

            adapter.zero_grad()

            with torch.no_grad():
                spin_out = spin(image_y, image_vis)
                vis_feat = spin_out["vis_feat"]
                pseudo_ir_feat = spin_out["pseudo_ir_feat"]

            adapter_out = adapter(vis_feat=vis_feat, pseudo_ir_feat=pseudo_ir_feat, task_name=task_name)

            out = tcf(vis_feat=vis_feat, pseudo_ir_feat=pseudo_ir_feat, vis_y=image_y,
                      adapter_residuals=adapter_out["adapter_residuals"], return_features=False)
            fused_y = out["fused_img"]
            fused_rgb = ycbcr_to_rgb_for_fisher(fused_y, cb, cr)

            if use_task_loss:
                task_loss = task_loss_fn(task_model, fused_rgb, batch, device)
                loss = task_loss
            else:
                loss, _ = fusion_loss_fn(fused_img=fused_y, image_ir=image_ir, image_y=image_y)

            loss.backward()

            for name, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[name] += p.grad.detach() ** 2

            num_batches += 1

        for name in fisher:
            fisher[name] = fisher[name] / max(num_batches, 1)

        if len(self.fisher) == 0:
            self.fisher = fisher
        else:
            for name in fisher:
                if name in self.fisher:
                    self.fisher[name] = self.fisher[name] + fisher[name]
                else:
                    self.fisher[name] = fisher[name]

        self.snapshot_params()

    def get_low_fisher_masks(self, ratio=0.3):
        if len(self.fisher) == 0:
            return None

        masks = {}
        for name, f in self.fisher.items():
            threshold = torch.quantile(f.flatten(), ratio)
            masks[name] = (f <= threshold).float()

        return masks

def ycbcr_to_rgb_for_fisher(y, cb, cr):
    cb_shift = cb - 0.5
    cr_shift = cr - 0.5

    r = y + 1.402 * cr_shift
    g = y - 0.344136 * cb_shift - 0.714136 * cr_shift
    b = y + 1.772 * cb_shift

    rgb = torch.cat([r, g, b], dim=1)
    return rgb.clamp(0.0, 1.0)