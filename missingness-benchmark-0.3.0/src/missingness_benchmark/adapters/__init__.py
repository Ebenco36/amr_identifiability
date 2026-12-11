from .base import AnalysisInput, SoftwareAdapter, SoftwareResult
from .python import BaselineAdapter, MGraphAdapter, MohanPearlAdapter, AnankeAdapter, MGraphDiagnosticAdapter, shadow_rank
from .r import RExecutor, FlexMissingAdapter, DoSearchAdapter, MIDOCAdapter, MICEAdapter, MissForestAdapter, EMAdapter

class AdapterRegistry(dict):

    def register(self, key, adapter):
        if key in self:
            raise ValueError(key)
        self[key] = adapter

def build_adapters(config, executor=None):
    r = executor or RExecutor(config.execution_timeout)
    return AdapterRegistry(mgraph=MGraphAdapter(config), mohan_pearl=MohanPearlAdapter(config), ananke=AnankeAdapter(config), flexmissing=FlexMissingAdapter(config, r), dosearch=DoSearchAdapter(config, r), midoc=MIDOCAdapter(config, r), mice=MICEAdapter(config, r), missforest=MissForestAdapter(config, r), em=EMAdapter(config, r), baseline=BaselineAdapter(config))
