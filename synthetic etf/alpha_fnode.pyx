import sys
import numpy as np
from factornode import ksim_alpha


class Recq1199(ksim_alpha.KsimAlpha):
    def drv_init(self):
        super().drv_init()
        self.mpm_fml = '{{FML}}'


    def drv_generate(self, didx, tidx):
        fmgr = self.mpm_fml_mgr.go_to_interval(didx, tidx)
        ret = fmgr.fml(self.mpm_fml)
        self.set_alpha(ret)


def create(cfg):
    return Recq1199(cfg)