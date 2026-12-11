import argparse
from pathlib import Path
from . import *

def main():
    p = argparse.ArgumentParser(description='Missingness benchmark integration runner')
    p.add_argument('command', choices=['doctor', 'pilot', 'shadow-check', 'shadow-repair'])
    p.add_argument('--output', default='benchmark_output')
    p.add_argument('--max-cases', type=int, default=10)
    p.add_argument('--scenarios', nargs='+', default=['G01', 'G03', 'G05', 'G19', 'G24'])
    p.add_argument('--csv')
    a = p.parse_args()
    if a.command in {'shadow-check', 'shadow-repair'}:
        print(repair_shadow(apply=a.command == 'shadow-repair'))
        return
    env = EnvironmentValidator()
    print(env.validate().to_string(index=False))
    if a.command == 'doctor':
        return
    config = BenchmarkConfig(output_dir=a.output)
    if a.csv:
        import pandas as pd
        data = ReferenceDataset(pd.read_csv(a.csv), config.target)
    else:
        data = ReferenceDataset.from_uci(config.dataset_id, config.target)
    registry = default_registry(config.target)
    gen = MissingnessGenerator(data, registry)
    profile = ExecutionProfile(name='exploratory_pilot', require_validation=False)
    engine = BenchmarkFactory(config, data, registry, gen, env).create(profile)
    print(engine.execute(a.scenarios, max_cases=a.max_cases))
    results = BenchmarkResults(engine)
    print(SoftwareCoverage(results).table().to_string(index=False))
    print(BenchmarkExporter(results, Path(a.output) / engine.run_id).export())
if __name__ == '__main__':
    main()
