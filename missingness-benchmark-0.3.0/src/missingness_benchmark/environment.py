from dataclasses import dataclass, asdict
from importlib import import_module
from importlib.metadata import version
import platform
import subprocess
import pandas as pd
from .adapters import RExecutor

@dataclass(frozen=True)
class SoftwareSpec:
    name: str
    language: str
    package: str
    module: str = ''

class SoftwareRegistry:

    def __init__(self):
        self.specs = [SoftwareSpec('mGraph Explorer', 'Python', 'amr-identifiability', 'amr_identifiability'), SoftwareSpec('Ananke', 'Python', 'pyananke', 'ananke'), SoftwareSpec('FlexMissing', 'R', 'flexMissing'), SoftwareSpec('do-search', 'R', 'dosearch'), SoftwareSpec('MIDOC', 'R', 'midoc'), SoftwareSpec('MICE', 'R', 'mice'), SoftwareSpec('MissForest', 'R', 'missForest'), SoftwareSpec('Normal-model EM', 'R', 'norm'), SoftwareSpec('Conventional estimators', 'Python', 'scikit-learn', 'sklearn')]

    def __iter__(self):
        return iter(self.specs)

    def table(self):
        return pd.DataFrame([asdict(s) for s in self])

class EnvironmentValidator:

    def __init__(self, registry=None):
        self.registry = registry or SoftwareRegistry()
        self.results = pd.DataFrame()

    def validate(self):
        r = RExecutor()
        rows = []
        for s in self.registry:
            v = None
            message = ''
            try:
                if s.language == 'Python':
                    import_module(s.module)
                    v = version(s.package)
                else:
                    if not r.available(s.package):
                        raise ImportError(s.package)
                    v = subprocess.check_output([r.rscript, '--vanilla', '-e', f'cat(as.character(packageVersion("{s.package}")))'], text=True, timeout=60).strip()
            except Exception as e:
                message = str(e)
            rows.append({**asdict(s), 'Version': v, 'Available': v is not None, 'Message': message})
        self.results = pd.DataFrame(rows)
        return self.results.copy()

    def report(self):
        print(self.validate().to_string(index=False))

    def ready(self):
        return not self.results.empty and bool(self.results.Available.all())

    def system_info(self):
        return {'python': platform.python_version(), 'platform': platform.platform()}

class APIValidator:

    def validate(self):
        rows = []
        for module, names in {'amr_identifiability.model': ['MissingDataModel'], 'amr_identifiability.engine': ['recover', 'full_law', 'layers'], 'ananke.identification.missing_id': ['MissingFullID']}.items():
            for name in names:
                try:
                    ok = callable(getattr(import_module(module), name))
                    message = ''
                except Exception as e:
                    ok = False
                    message = str(e)
                rows.append({'Module': module, 'API': name, 'Available': ok, 'Message': message})
        r = RExecutor()
        for package, names in {'flexMissing': ['make.graph', 'f.ID_algorithm', 'f.propensity', 'find_clique', 'f.Mestimation'], 'midoc': ['checkCRA', 'checkMI', 'doMImice'], 'dosearch': ['dosearch'], 'mice': ['mice'], 'missForest': ['missForest'], 'norm': ['em.norm']}.items():
            for name in names:
                try:
                    if not r.rscript:
                        raise ImportError('Rscript unavailable')
                    p = subprocess.run([r.rscript, '--vanilla', '-e', f'stopifnot(is.function(getExportedValue("{package}","{name}")))'], capture_output=True, text=True, timeout=60)
                    ok = p.returncode == 0
                    message = p.stderr
                except Exception as e:
                    ok = False
                    message = str(e)
                rows.append({'Module': package, 'API': name, 'Available': ok, 'Message': message})
        return pd.DataFrame(rows)
