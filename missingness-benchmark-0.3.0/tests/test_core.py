from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from missingness_benchmark import *
from missingness_benchmark.adapters import BaselineAdapter,AdapterRegistry,AnalysisInput,shadow_rank
from missingness_benchmark.metrics import EstimationMetrics,MethodCoverage,PairedEstimatorComparison

@pytest.fixture
def setup():
    r=np.random.default_rng(42); x=r.binomial(1,.4,2000); y=r.binomial(1,.1+.3*x); w=r.binomial(1,.3,2000)
    d=ReferenceDataset(pd.DataFrame({'Diabetes_binary':y,'HighBP':x,'HighChol':w,'Age':r.integers(1,13,2000)})); g=default_registry(); return d,g,MissingnessGenerator(d,g)

def test_all_graphs(setup):
    d,g,gen=setup; assert len(g)==38
    a=SimulationAuditor(gen).run(1000); assert a.Passed.all(),a.to_string()

def test_calibration():
    for q in [.05,.3,.85]:
        _,p=MissingnessCalibrator.calibrate(np.array([0,2,4]),q); assert p.mean()==pytest.approx(q)

def test_no_leakage(setup):
    d,g,gen=setup; c=gen.generate(SimulationSpec('G05',1000,.3,2)); x=c.estimator_input(True)
    assert 'aux__Diabetes_binary' not in x and 'aux__HighBP' not in x and 'aux__Age' in x
    assert c.clinical_observed.Diabetes_binary.isna().equals(c.observed.Y.isna())

def test_shadow_rank(setup):
    _,_,gen=setup; c=gen.generate(SimulationSpec('G27',1000,.3,2)); assert not shadow_rank(c.observed,'Y',['Z'])

def test_baseline_does_not_mutate(setup):
    _,_,gen=setup; i=AnalysisInput.from_case(gen.generate(SimulationSpec('G03',1000,.3,2))); d=i.data.copy(); rows=BaselineAdapter(BenchmarkConfig()).execute(i); pd.testing.assert_frame_equal(d,i.data); assert any(r.status=='ESTIMATED' for r in rows)

def test_resume_and_metrics(setup,tmp_path):
    d,g,gen=setup; cfg=BenchmarkConfig(output_dir=str(tmp_path)); env=EnvironmentValidator(); env.results=pd.DataFrame([{'Package':'test','Available':True}]); f=BenchmarkFactory(cfg,d,g,gen,env); profile=ExecutionProfile(sample_sizes=(1000,),missingness_rates=(.3,),repetitions=2,require_validation=False); e=f.create(profile,adapters=AdapterRegistry(baseline=BaselineAdapter(cfg)))
    assert e.execute(['G03'],verbose=False)['Completed_cases']==2
    assert e.execute(['G03'],verbose=False)['Completed_cases']==0
    b=BenchmarkResults(e); m=EstimationMetrics(MethodCoverage(b).build()).summarize(); assert len(m)==5; assert m.Successful.min()==2; assert np.allclose(m.MSE_pp2,m.Bias_pp**2+m.Error_variance)
    assert not PairedEstimatorComparison(MethodCoverage(b).build()).compare(('baseline','IPW'),('baseline','Available-case')).empty
    assert BenchmarkExporter(b,tmp_path/'export').export().exists()

def test_gate(setup,tmp_path):
    d,g,gen=setup; cfg=BenchmarkConfig(output_dir=str(tmp_path)); env=EnvironmentValidator(); env.results=pd.DataFrame([{'Available':True}]); e=BenchmarkFactory(cfg,d,g,gen,env).create(ExecutionProfile(),adapters=AdapterRegistry(baseline=BaselineAdapter(cfg)))
    with pytest.raises(RuntimeError,match='validation gate'): e.execute(max_cases=1)

def test_native_shadow_optional():
    shadow=pytest.importorskip('amr_identifiability.shadow'); y=np.array([0,1,np.nan,0,1,np.nan]); z=np.repeat([0,1],3); c=np.zeros(6,int)
    with pytest.raises(np.linalg.LinAlgError): shadow._fit(y,z,c,2,1,2,np.ones(6))


def test_native_shadow_informative_optional():
    shadow = pytest.importorskip('amr_identifiability.shadow')
    y = np.array([0,0,0,1,0,1,1,1,np.nan,np.nan])
    z = np.repeat([0,1],5)  # construct explicit informative recorded table below
    z = np.array([0,0,0,0,1,1,1,1,0,1])
    p, *_ = shadow._fit(y,z,np.zeros(len(y),int),2,1,2,np.ones(len(y)))
    assert np.isfinite(p).all() and np.isclose(p.sum(),1)


def test_shadow_repair_is_explicit_and_idempotent(tmp_path):
    from missingness_benchmark.native_shadow import OLD, NEW, repair_shadow
    path = tmp_path / 'shadow.py'
    original = 'def f():\n    if True:\n' + OLD + '\n'
    path.write_text(original)
    assert repair_shadow(path)['status'] == 'patch_available'
    assert path.read_text() == original
    report = repair_shadow(path, apply=True)
    assert NEW in path.read_text()
    assert Path(report['backup']).read_text() == original
    assert repair_shadow(path, apply=True)['status'] == 'already_patched'


def test_shadow_repair_unknown_source(tmp_path):
    from missingness_benchmark.native_shadow import repair_shadow
    path = tmp_path / 'shadow.py'
    path.write_text('# different upstream version\n')
    with pytest.raises(RuntimeError, match='Unknown source'):
        repair_shadow(path, apply=True)
    assert path.read_text() == '# different upstream version\n'


def test_gate_rejects_nonboolean(setup,tmp_path):
    d,g,gen=setup
    cfg=BenchmarkConfig(output_dir=str(tmp_path))
    env=EnvironmentValidator(); env.results=pd.DataFrame([{'Available':True}])
    f=BenchmarkFactory(cfg,d,g,gen,env)
    for value in ['False', None, np.nan, 1]:
        e=f.create(ExecutionProfile(), validation=pd.DataFrame({'Passed':[value]}),adapters=AdapterRegistry(baseline=BaselineAdapter(cfg)))
        with pytest.raises(RuntimeError,match='validation gate'):
            e.validate_readiness()
