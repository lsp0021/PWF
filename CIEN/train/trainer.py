import torch
from torch import nn

from .utils import FocalLoss, OTLoss, sigmoid


def collect_training(poly, ct_01):
    """Collect ground-truth polygons for valid centers across the batch."""
    batch_size = ct_01.size(0)
    poly = torch.cat([poly[i][ct_01[i]] for i in range(batch_size)], dim=0)
    return poly


class NetworkWrapper(nn.Module):
    """Compute and report the center heatmap and contour losses for CIEN."""

    def __init__(self, net, weight_dict=None):
        super(NetworkWrapper, self).__init__()
        self.net = net
        self.ct_crit = FocalLoss()  # Focal loss for center detection.
        self.py_crit = OTLoss()  # Optimal transport loss for polygon vertices.
        self.weight_dict = weight_dict  # Weights for the three contour stages.

    def forward(self, batch):
        """Return predictions and, for labeled batches, the total loss and its components."""
        output = self.net(batch['inp'], batch)

        if 'test' in batch['meta']:
            return output

        scalar_stats = {}
        loss = 0.0

        # Exclude padded centers when gathering ground-truth polygons.
        ct_01 = batch['ct_01'].bool()
        img_gt_polys = collect_training(batch['img_gt_polys'], ct_01)
        # Convert feature map coordinates to input image coordinates for the contour losses.
        output.update({'img_gt_polys': img_gt_polys * 4})

        # Apply focal loss to the predicted center probabilities.
        ct_loss = self.ct_crit(sigmoid(output['ct_hm']), batch['ct_hm'])
        scalar_stats.update({'ct_loss': ct_loss})
        loss += ct_loss

        num_polys = len(output['poly_init'])
        if num_polys == 0:
            # Keep the zero losses connected to the computation graph for empty batches.
            init_py_loss = torch.sum(output['poly_init']) * 0.0
            coarse_py_loss = torch.sum(output['poly_coarse']) * 0.0
            final_py_loss = torch.sum(output['poly_final']) * 0.0
        else:
            # Compare each refinement stage with the same ground-truth vertices.
            init_py_loss = self.py_crit(output['poly_init'], output['img_gt_polys'])
            coarse_py_loss = self.py_crit(output['poly_coarse'], output['img_gt_polys'])
            final_py_loss = self.py_crit(output['poly_final'], output['img_gt_polys'])

        # Log the unweighted loss for each stage.
        scalar_stats.update({'init_py_loss': init_py_loss})
        scalar_stats.update({'coarse_py_loss': coarse_py_loss})
        scalar_stats.update({'final_py_loss': final_py_loss})

        # Add the weighted contour losses to the center loss.
        loss += init_py_loss * self.weight_dict['init']
        loss += coarse_py_loss * self.weight_dict['coarse']
        loss += final_py_loss * self.weight_dict['final']
        scalar_stats.update({'loss': loss})

        return output, loss, scalar_stats
