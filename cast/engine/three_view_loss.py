"""Indoor training criterion from the CASTv2 trainval module."""
from typing import Dict
import torch
from engine.losses import SpotMatchingLoss, KeypointMatchingLoss

class OverallLoss(torch.nn.Module):
    def __init__(self, cfg):
        super(OverallLoss, self).__init__()
        self.weight_spot_loss = cfg.weight_spot_loss
        self.weight_feat_loss = cfg.weight_feat_loss
        self.weight_desc_loss = cfg.weight_desc_loss
        self.weight_overlap_loss = cfg.weight_overlap_loss
        self.weight_corr_loss = cfg.weight_corr_loss
        self.weight_trans_loss = cfg.weight_trans_loss
        self.weight_rot_loss = cfg.weight_rot_loss
        self.pretrain_feat_epochs = cfg.pretrain_feat_epochs
        
        self.spot_matching_loss = SpotMatchingLoss(cfg)
        self.kpt_matching_loss = KeypointMatchingLoss(cfg.r_p, cfg.r_n)
        self.register_buffer('I3x3', torch.eye(3))
    
    def forward(self, output_dict: Dict[str, torch.Tensor], epoch) -> Dict[str, torch.Tensor]:
        l_spot,l_feat = self.spot_matching_loss(output_dict)
        loss = l_feat * self.weight_feat_loss + l_spot * self.weight_spot_loss
        
        loss_dict = {'l_spot':l_spot, 'l_feat':l_feat}

        l_desc, l_ov, l_corr = self.kpt_matching_loss(output_dict)
        l_trans = torch.norm(output_dict['transform'][:3, 3] - output_dict['gt_transform'][:3, 3])
        l_rot = torch.norm(output_dict['transform'][:3, :3].T @ output_dict['gt_transform'][:3, :3] - self.I3x3)
        loss = loss + l_desc * self.weight_desc_loss + l_ov * self.weight_overlap_loss + l_corr * self.weight_corr_loss
        
        loss_dict.update({'l_corr':l_corr, 'l_desc':l_desc, 'l_ov':l_ov})

        l_trans2 = torch.norm(output_dict['refined_transform'][:3, 3] - output_dict['gt_transform'][:3, 3])
        l_rot2 = torch.norm(output_dict['refined_transform'][:3, :3].T @ output_dict['gt_transform'][:3, :3] - self.I3x3)

        if epoch > self.pretrain_feat_epochs:
            loss = loss + l_trans.clamp_max(2.) * self.weight_trans_loss + l_rot.clamp_max(1.) * self.weight_rot_loss
            loss = loss + l_trans2.clamp_max(2.) * self.weight_trans_loss + l_rot2.clamp_max(1.) * self.weight_rot_loss
        
        ret_dict = {'loss':loss, 'l_rot':l_rot}
        ret_dict.update(loss_dict)
        return ret_dict
