from typing import Self

import dask
import xarray as xr

from ..utils.data_types import DataArray


class DataContainer(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._allow_compute = {k: True for k in self.keys()}

    def add(self, data: DataArray, name: str, allow_compute: bool = True) -> None:
        data.name = name
        super().__setitem__(name, data)
        self._allow_compute[name] = bool(allow_compute)

    def __setitem__(self, key: str, value: DataArray, /) -> None:
        super().__setitem__(key, value)
        if not hasattr(self, "_allow_compute"):
            self._allow_compute = {}
        self._allow_compute[key] = self._allow_compute.get(key, True)

    def __getitem__(self, key: str, /) -> DataArray:
        try:
            return super().__getitem__(key)
        except KeyError:
            raise KeyError(
                f"Cannot find data '{key}'. Please fit the model first by calling .fit()."
            )

    def serialize(self) -> xr.DataTree:
        dt = xr.DataTree(name="data")
        for key, data in self.items():
            if not data.name:
                data.name = key
            dt[key] = xr.DataTree(data.to_dataset())
            dt[key].attrs = {key: "_is_node", "allow_compute": self._allow_compute[key]}

        return dt

    @classmethod
    def deserialize(cls, dt: xr.DataTree) -> Self:
        container = cls()
        for key, node in dt.items():
            container[key] = node[key]
            container._allow_compute[key] = node.attrs["allow_compute"]
        return container

    def compute(self, **kwargs):
        computed_data = {k: v for k, v in self.items() if self._allow_compute[k]}
        (computed_data,) = dask.compute(computed_data, **kwargs)
        for k, v in computed_data.items():
            self[k] = v

    def _validate_attrs_values(self, value):
        """Convert any boolean and None values to strings"""
        if isinstance(value, bool):
            return str(value)
        elif value is None:
            return "None"
        else:
            return value

    def _validate_attrs(self, attrs: dict) -> dict:
        """Convert any boolean and None values to strings"""
        for key, value in attrs.items():
            if isinstance(value, bool):
                attrs[key] = str(value)
            elif value is None:
                attrs[key] = "None"
            elif isinstance(value, list):
                attrs[key] = [self._validate_attrs_values(v) for v in value]

        return attrs

    def set_attrs(self, attrs: dict):
        attrs = self._validate_attrs(attrs)
        for key in self.keys():
            self[key].attrs = attrs
