import hashlib
import pandas as pd

class ReferenceDataset:

    def __init__(self, data, target='Diabetes_binary', name='reference'):
        self._data = data.copy(deep=True).reset_index(drop=True)
        self.target, self.name = (target, name)
        if self._data.empty or not self._data.columns.is_unique or self._data.isna().any().any():
            raise ValueError('Reference must be complete with unique columns')
        if set(self._data[target].unique()) != {0, 1}:
            raise ValueError('Binary target required')
        self._fingerprint = self.fingerprint()

    @classmethod
    def from_uci(cls, dataset_id=891, target='Diabetes_binary'):
        from ucimlrepo import fetch_ucirepo
        d = fetch_ucirepo(id=dataset_id).data
        if not d.features.index.equals(d.targets.index):
            raise ValueError('Misaligned UCI data')
        return cls(pd.concat([d.features, d.targets], axis=1), target, f'UCI {dataset_id}')

    @property
    def data(self):
        return self._data.copy(deep=True)

    @property
    def n(self):
        return len(self._data)

    @property
    def columns(self):
        return tuple(self._data.columns)

    @property
    def prevalence(self):
        return float(self._data[self.target].mean())

    def fingerprint(self):
        h = hashlib.sha256(str(list(zip(self._data.columns, self._data.dtypes.astype(str)))).encode())
        h.update(pd.util.hash_pandas_object(self._data, index=True).values.tobytes())
        return h.hexdigest()

    def verify_integrity(self):
        if self.fingerprint() != self._fingerprint:
            raise RuntimeError('Reference changed')

    def sample(self, n, seed):
        if not 0 < n <= self.n:
            raise ValueError('Invalid empirical sample size')
        return self._data.sample(n=n, random_state=seed).reset_index(drop=True) if n != self.n else self.data

    def audit(self):
        return pd.DataFrame({'Variable': self.columns, 'dtype': self._data.dtypes.astype(str).values, 'Missing': self._data.isna().sum().values, 'Levels': self._data.nunique().values})

    def summary(self):
        return {'name': self.name, 'n': self.n, 'columns': self.columns, 'prevalence': self.prevalence, 'fingerprint': self._fingerprint}
