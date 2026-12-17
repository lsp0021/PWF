import torch
from torch import nn


def sigmoid(x):
    y = torch.clamp(x.sigmoid(), min=1e-4, max=1 - 1e-4)
    return y


def _neg_loss(pred, gt):
    '''Modified focal loss. Exactly the same as CornerNet.
    Runs faster and costs a little bit more memory
    Arguments:
        pred (batch x c x h x w)
        gt_regr (batch x c x h x w)
    '''
    pos_inds = gt.eq(1).float()
    neg_inds = gt.lt(1).float()

    neg_weights = torch.pow(1 - gt, 4)

    loss = 0

    pos_loss = torch.log(pred) * torch.pow(1 - pred, 2) * pos_inds
    neg_loss = torch.log(1 - pred) * torch.pow(pred, 2) * neg_weights * neg_inds

    num_pos = pos_inds.float().sum()
    pos_loss = pos_loss.sum()
    neg_loss = neg_loss.sum()

    if num_pos == 0:
        loss = loss - neg_loss
    else:
        loss = loss - (pos_loss + neg_loss) / num_pos
    return loss


class FocalLoss(nn.Module):
    '''Wrap the focal loss in a PyTorch module.'''

    def __init__(self):
        super(FocalLoss, self).__init__()
        self.neg_loss = _neg_loss

    def forward(self, out, target):
        return self.neg_loss(out, target)


class OTLoss(nn.Module):
    def __init__(self, norm=1):
        super(OTLoss, self).__init__()
        import geomloss

        self.Loss = geomloss.SamplesLoss(loss='sinkhorn', p=norm, backend='tensorized')

    def forward(self, pre: torch.Tensor, gt):
        pre = pre.contiguous()
        return self.Loss(pre, gt).mean()


def load_network(net, model_dir, strict=True, map_location=None):
    """Load CIEN inference weights, preserving the original checkpoint key mapping."""
    checkpoint = torch.load(model_dir, map_location=map_location or 'cpu', weights_only=False)
    weights = checkpoint['net']
    net.load_state_dict({key: weights[key] for key in net.state_dict()}, strict=strict)
    return checkpoint.get('epoch', -1) + 1
