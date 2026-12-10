"""IF-owned density-fitting settings on PySCF's ordinary DF wrapper."""

from pyscf.df.df_jk import _DFHF


class _IFDensityFit(_DFHF):
    def nuc_grad_method(self, *args, **kwargs):
        raise NotImplementedError("IF nuclear gradients are unavailable")

    Gradients = nuc_grad_method

    @property
    def only_dfj(self):
        # Keep PySCF's storage name so copying and undo_df retain their usual
        # behavior when the DF class (and this descriptor) is removed.
        return self.__dict__.get("only_dfj")

    @only_dfj.setter
    def only_dfj(self, value):
        previous = self.only_dfj
        self.__dict__["only_dfj"] = value
        if previous != value:
            self._sync_if_method_identity()
