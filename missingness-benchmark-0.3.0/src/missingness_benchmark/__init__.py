from .config import BenchmarkConfig, ExecutionProfile, SimulationSpec, ExperimentPlanner
from .data import ReferenceDataset
from .graphs import GraphRegistry, GraphScenario, GraphCompiler, ScientificQuery, IdentificationReference, AssumptionRegistry
from .scenarios import default_registry
from .simulation import MissingnessGenerator, SimulatedDataset, MissingnessCalibrator, PopulationGenerator, QueryEvaluator
from .environment import EnvironmentValidator, SoftwareRegistry, APIValidator
from .engine import BenchmarkFactory, BenchmarkEngine, BenchmarkResults, ResultStore, CompletenessAuditor
from .adapters import build_adapters
from .metrics import StatisticalEvaluator, SoftwareCoverage
from .reporting import GraphViewer, BenchmarkExporter, StatisticalPerformanceReport
from .validation import SimulationAuditor, AdapterSmokeTest, ValidationAcceptance

from .native_shadow import repair_shadow
__version__ = "0.3.0"
