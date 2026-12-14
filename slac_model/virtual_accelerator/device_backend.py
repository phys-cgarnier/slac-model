from slac_tools.lazy_pv import LazyPV
import numpy as np

class _OfflinePV(LazyPV):
    """A LazyPV that can never open a real EPICS connection."""

    def _ensure_connected(self):
        raise RuntimeError(f"{self.pvname} is not served by the virtual accelerator")

class ModelPV(_OfflinePV):
    """LazyPV backed by an in-process LUMEModel instead of EPICS."""
    def __init__(self, pvname, model):
        super().__init__(pvname)
        self._model = model

    def get(self, as_numpy=False, as_string=False, timeout=None, **kw):
        v = self._model.get([self.pvname])[self.pvname]
        if hasattr(v, "detach"):                 # torch -> numpy
            v = v.detach().cpu().numpy()
        if isinstance(v, np.ndarray) and v.ndim > 0:
            print(v.shape)
            return v.ravel()
        if np.ndim(v) == 0:
            return np.asarray(v).item()                   # Screen.image reshapes itself
        return v

    def put(self, value=None, wait=False, **kw):
        var = self._model.supported_variables[self.pvname]
        if hasattr(var, "options") and isinstance(value, int):
            value = var.options[value]           # enum puts arrive as an index, e.g. Magnet.trim()
        self._model.set({self.pvname: value})
        return 1

    def get_ctrlvars(self, timeout=None, **kw):
        var = self._model.supported_variables[self.pvname]
        return {"enum_strs": list(var.options)} if hasattr(var, "options") else {}

def lume_device(device, model):
    """Replace a device's PVs with ModelPVs for every PV the model serves."""
    pvs = device.controls_information.PVs
    swapped = {
        name: ModelPV(pv.pvname, model)
        for name, pv in pvs
        if pv is not None and pv.pvname in model.supported_variables
    }
    # PVSet and ControlInformation are frozen pydantic models, so rebuild the PVSet
    object.__setattr__(device.controls_information, "PVs", pvs.model_copy(update=swapped))
    return device