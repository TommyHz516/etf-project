import numpy as np

from zsim import nio
from zsim import simcfg
from zsim import dmgrbase
from zsim import univbase
from zsim import zsimutil


class DmgrUniv(dmgrbase.DataManagerMapped):

    def __init__(self):
        super(DmgrUniv, self).__init__()

        self.divTaxFactorMap = dict()

    def dependencies(self):
        self.dr.register_dependency(self.tag, "close");

    def initialize(self, pathname, cfg):
        super(DmgrUniv, self).initialize(pathname, cfg)

        self.meta['dataPath'] = cfg.get('dataPath')
        self.add_daily_data(self.tag,
                            dtype=np.bool_,
                            initval=np.False_,
                            handler=nio.NIOHandler)

    def load_data(self, di_start):
        # ignore warnings on comparing with NaNs
        errSetting = np.seterr(invalid='ignore', divide='ignore')
        uid_maps = dict(zip(univbase.instruments, range(len(univbase.instruments))))
        univ_mmap = self.dr.getdata(self.tag)
        for di in range(di_start, len(univbase.dates)):

            univ_mmap[di] = np.False_
            filename = zsimutil.instantiate(self.meta['dataPath'], date=univbase.dates[di], forward=False)
            updated = 0

            univs = open(filename).read().strip().split('\n')
            for u in univs:
                if u in uid_maps:
                    ii = uid_maps[u]
                    updated += 1
                    univ_mmap[di, ii] = np.True_

            print("[%s] Updated %d corporate actions on %d" % (self.tag, updated, univbase.dates[di]))

        errSetting = np.seterr(invalid=errSetting['invalid'], divide=errSetting['divide'])


def create(cfg):
    return DmgrUniv()
