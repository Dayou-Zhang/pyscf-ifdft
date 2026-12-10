"""Short-lived, memory-bounded replay for exact two-phase SCF integration."""

from time import perf_counter

import numpy as np
from pyscf.dft import numint


def _allocate(shape):
    return np.empty(shape, dtype=np.float64)


def _own_array(array):
    return np.array(array, copy=True, order="K")


class QuadratureWorkspace:
    """Own data for one potential build; never attach this object to a method.

    Functional evaluators may reserve additional complete array groups before
    traversing the grid. The allocator knows no functional-specific fields.
    """

    def __init__(self, ni, mol, grids, dms, *, hermi=1, max_memory=2000, cache=False):
        self.ni, self.mol, self.grids = ni, mol, grids
        self.dms = tuple(dms)
        self.nao, self.ngrid = mol.nao_nr(), len(grids.weights)
        self.available_mb = max(0.0, float(max_memory))
        self.budget = int(self.available_mb * 1e6 * .25) if cache else 0
        self.allocated = 0
        self.stats = dict(cache_budget_bytes=self.budget, cache_bytes=0,
                          cache_peak_bytes=0, cache_tier="off")
        self.pass_index = 0
        self.start = self.stop = 0
        self._records = None
        self._stretched = {}
        self._ao_bytes = 0
        self._record_index = 0
        self._complete = False
        self.makers = [ni._gen_rho_evaluator(mol, dm, hermi, False, grids)[0] for dm in dms]
        arrays = self.allocate_tier({"rho": (len(dms), 5, self.ngrid)})
        self._rho = arrays.get("rho")
        if self._rho is not None:
            self.stats["cache_tier"] = "density"

    @property
    def max_memory(self):
        # Reserve retained storage before choosing the streaming block size.
        return max(0.0, self.available_mb - self.allocated / 1e6)

    def add(self, key, value):
        self.stats[key] = self.stats.get(key, 0) + value

    def call(self, name, function, *args, points=0, **kwargs):
        start = perf_counter()
        result = function(*args, **kwargs)
        self.add(name + "_seconds", perf_counter() - start)
        if points:
            self.add(name + "_points", points)
        return result

    def allocate_tier(self, shapes):
        size = sum(int(np.prod(shape)) * 8 for shape in shapes.values())
        if not size or self.allocated + size > self.budget:
            return {}
        start = perf_counter()
        arrays = {}
        try:
            for name, shape in shapes.items():
                arrays[name] = _allocate(shape)
                live = self.allocated + sum(a.nbytes for a in arrays.values())
                self.stats["cache_peak_bytes"] = max(self.stats["cache_peak_bytes"], live)
        except MemoryError:
            arrays.clear()
            self.add("cache_allocation_failures", 1)
            return {}
        finally:
            self.add("cache_allocation_seconds", perf_counter() - start)
        self.allocated += size
        self.stats["cache_bytes"] = self.allocated
        return arrays

    def enable_ao(self, stretched_count=0):
        if self._rho is None:
            return
        masks = getattr(self.grids, "non0tab", None)
        mask_size = ((self.ngrid + numint.BLKSIZE - 1) // numint.BLKSIZE) * self.mol.nbas
        if masks is not None:
            mask_size = max(mask_size, masks.nbytes)
        size = (4 + stretched_count) * self.ngrid * self.nao * 8 + mask_size
        if self.allocated + size <= self.budget:
            self._ao_bytes = size
            self.allocated += size
            self.stats["cache_bytes"] = self.allocated
            self._records = []
            self.stats["cache_tier"] = "ao"

    def _drop_ao(self):
        self._records = None
        self._stretched.clear()
        self.allocated -= self._ao_bytes
        self._ao_bytes = 0
        self.stats["cache_bytes"] = self.allocated
        self.stats["cache_tier"] = "compact" if self._rho is not None else "off"
        self.add("cache_allocation_failures", 1)

    def blocks(self):
        self.pass_index += 1
        self.start = self.stop = 0
        if self._records is not None and self._complete:
            for index, block in enumerate(self._records):
                self._record_index = index
                self.start, self.stop = self.stop, self.stop + len(block[2])
                self.add("primary_ao_replayed_points", len(block[2]))
                yield block
            return
        iterator = iter(self.ni.block_loop(
            self.mol, self.grids, self.nao, 1, max_memory=self.max_memory))
        while True:
            start = perf_counter()
            try:
                ao, mask, weight, coords = next(iterator)
            except StopIteration:
                break
            self.add("primary_ao_seconds", perf_counter() - start)
            self.add("primary_ao_evaluated_points", len(weight))
            self.start, self.stop = self.stop, self.stop + len(weight)
            if self._records is not None:
                try:
                    start = perf_counter()
                    # block_loop owns a reusable AO buffer. Keep independent,
                    # layout-preserving copies and only the relevant mask rows.
                    owned_mask = (None if mask is None else
                                  mask[:(len(weight) + numint.BLKSIZE - 1) // numint.BLKSIZE].copy())
                    self._records.append((_own_array(ao), owned_mask, weight, coords))
                    self._record_index = len(self._records) - 1
                    self.add("cache_copy_seconds", perf_counter() - start)
                    self.stats["cache_peak_bytes"] = max(self.stats["cache_peak_bytes"], self.allocated)
                except MemoryError:
                    owned_mask = None
                    self._drop_ao()
            yield ao, mask, weight, coords
        self._complete = True

    def rho(self, ao, mask):
        if self._rho is not None and self.pass_index > 1:
            self.add("density_replayed_points", (self.stop - self.start) * len(self.dms))
            return self._rho[:, :, self.start:self.stop]
        start = perf_counter()
        rho = np.asarray([make(0, ao, mask, "MGGA") for make in self.makers])
        self.add("density_seconds", perf_counter() - start)
        self.add("density_evaluated_points", rho.shape[-1] * len(self.dms))
        if self._rho is not None:
            start = perf_counter()
            self._rho[:, :, self.start:self.stop] = rho
            self.add("cache_copy_seconds", perf_counter() - start)
        return rho

    def stretched_ao(self, index, mol, coords, mask):
        # The caller must supply a mask valid for this AO molecule, not merely
        # the (possibly more compact) primary basis.
        key = (self._record_index, index)
        if self._records is not None and self.pass_index > 1:
            self.add("stretched_ao_replayed_points", len(coords))
            return self._stretched[key]
        ao = self.call("stretched_ao", self.ni.eval_ao, mol, coords, deriv=0,
                       non0tab=mask, cutoff=self.grids.cutoff, points=len(coords))
        if self._records is not None:
            try:
                start = perf_counter()
                self._stretched[key] = _own_array(ao)
                self.add("cache_copy_seconds", perf_counter() - start)
            except MemoryError:
                self._drop_ao()
        return ao
