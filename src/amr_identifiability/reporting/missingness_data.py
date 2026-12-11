"""Site-specific missingness counts from the recovery CSV. No imputation or complete-case filtering."""

from itertools import combinations
from pathlib import Path

import duckdb
import pandas as pd

KEY = ["hospital", "patient_id", "encounter_id", "culture_order_id"]
CONTEXT = ["culture_year", "specimen", "age_band"]


def rate_table(frame, groups):
    """The caller supplies the risk set and a binary 'unknown' indicator."""
    result = frame.groupby(groups, dropna=False, observed=True)["unknown"].agg(
        denominator="size", missing="sum").reset_index()
    result["observed"] = result.denominator - result.missing
    result["fraction_missing"] = result.missing / result.denominator
    return result


class MissingnessData:
    def __init__(self, source, drugs=None, target=None, dictionary=None):
        self.source = Path(source)
        self.dictionary = Path(dictionary) if dictionary else None
        header = pd.read_csv(self.source, nrows=0).columns
        available = [c.removeprefix("eligible_") for c in header if c.startswith("eligible_")]
        self.drugs = list(available if drugs is None else drugs)
        if not self.drugs or len(set(self.drugs)) != len(self.drugs) or set(self.drugs) - set(available):
            raise ValueError(f"Choose distinct antibiotics from {available}")
        self.target = target or ("meropenem" if "meropenem" in self.drugs else self.drugs[-1])
        if self.target not in self.drugs:
            raise ValueError("The target must be one of the selected antibiotics")
        self.dx = [c for c in header if c.startswith("dx_prior_")]
        self.covariates = [c[2:] for c in header if c.startswith("R_") and c[2:] not in available]
        measures = [c for v in self.covariates for c in (v, "R_"+v)]
        for drug in self.drugs:
            measures.extend([drug, "eligible_"+drug, "R_"+drug])
        columns = KEY + CONTEXT + measures
        self.frame = pd.read_csv(self.source, usecols=columns, dtype=str, keep_default_na=False, na_values=[""])
        self._validate()

    def _validate(self):
        f = self.frame
        if f.empty or f[KEY].isna().any().any() or f.duplicated(KEY).any():
            raise ValueError("A nonempty cohort with complete, unique episode keys is required")
        for v in self.covariates:
            r = f["R_"+v]
            if not (r.isin(["0","1"]) & (r.eq("1") == f[v].isna())).all():
                raise ValueError(f"Indicator and recorded value disagree for {v}")
        for drug in self.drugs:
            e, r, y = f["eligible_"+drug], f["R_"+drug], f[drug]
            valid = ((e.eq("0") & r.isna() & y.isna()) |
                     (e.eq("1") & r.eq("1") & y.isna()) |
                     (e.eq("1") & r.eq("0") & y.isin(["S", "I", "R"])))
            if not valid.all():
                raise ValueError(f"Invalid eligibility, missingness indicator or interpretation for {drug}")

    def _diagnoses(self):
        names = {}
        if self.dictionary:
            mapping = pd.read_csv(self.dictionary, dtype=str, keep_default_na=False)
            if mapping.recovery_column.duplicated().any() or set(mapping.recovery_column) != set(self.dx):
                raise ValueError("Diagnosis dictionary and CSV headers differ")
            names = dict(zip(mapping.recovery_column, mapping.source_diagnosis))
        rows = []
        # Column projection bounds memory for the hundreds of diagnosis indicators.
        with duckdb.connect() as db:
            db.read_csv(str(self.source), all_varchar=True).create_view("episodes")
            for start in range(0, len(self.dx), 32):
                batch = self.dx[start:start+32]
                terms = []
                for col in batch:
                    safe = '"' + col.replace('"','""') + '"'
                    terms.extend([f"count(*) filter(where {safe}='1')", f"count(*) filter(where {safe}='0')",
                                  f"count(*) filter(where {safe} is null)"])
                for site, n, *counts in db.sql(f"select hospital,count(*),{','.join(terms)} from episodes group by 1").fetchall():
                    for i,col in enumerate(batch):
                        yes,no,unknown = counts[i*3:i*3+3]
                        if yes + no + unknown != n:
                            raise ValueError(f"Diagnosis must be 0, 1 or blank: {col}")
                        rows.append((site,col,names.get(col,col.removeprefix("dx_prior_").replace("_"," ")),
                                     n,yes,no,unknown,unknown/n))
        return pd.DataFrame(rows, columns=["hospital","column","diagnosis","denominator","documented_prior",
                                           "no_documented_prior","missing","fraction_missing"])

    def summarize(self):
        f = self.frame
        hospital = f["hospital"]
        scope = f.groupby("hospital").agg(episodes=("patient_id","size"), patients=("patient_id","nunique")).reset_index()
        joint = f[["eligible_"+d for d in self.drugs]].eq("1").all(axis=1)
        scope["jointly_eligible"] = scope.hospital.map(joint.groupby(hospital).sum())
        missing = f[["R_"+d for d in self.drugs]].eq("1")
        scope["complete_drug_panel"] = scope.hospital.map((joint & ~missing.any(axis=1)).groupby(hospital).sum())
        cov_complete = f[CONTEXT + self.covariates].notna().all(axis=1)
        scope["complete_covariates"] = scope.hospital.map(cov_complete.groupby(hospital).sum())
        scope["complete_panel_and_covariates"] = scope.hospital.map((joint & ~missing.any(axis=1) & cov_complete).groupby(hospital).sum())
        cov = [rate_table(pd.DataFrame({"hospital":hospital,"unknown":f[c].isna()}), ["hospital"]).assign(variable=c)
               for c in CONTEXT + self.covariates]
        coverage, annual, strata, cascades, pairs = [], [], [], [], []
        for drug in self.drugs:
            eligible = f["eligible_"+drug].eq("1")
            sub = f.loc[eligible, ["hospital","culture_year","specimen"] + (["care_setting"] if "care_setting" in f else [])].copy()
            sub["unknown"] = f.loc[eligible,"R_"+drug].eq("1")
            counts = scope[["hospital","episodes"]].merge(rate_table(sub, ["hospital"]), on="hospital", how="left")
            for col in ["denominator","observed","missing"]:
                counts[col] = counts[col].fillna(0).astype(int)
            counts["ineligible"] = counts.episodes - counts.denominator
            coverage.append(counts.assign(antibiotic=drug))
            annual.append(rate_table(sub, ["hospital","culture_year"]).assign(antibiotic=drug))
            for var in ["specimen","care_setting"]:
                if var in sub:
                    sub[var] = sub[var].fillna("(unknown)")
                    strata.append(rate_table(sub, ["hospital",var]).rename(columns={var:"level"}).assign(variable=var,antibiotic=drug))
            if drug != self.target:
                both = eligible & f["eligible_"+self.target].eq("1")
                panel = pd.DataFrame({"hospital":hospital[both],"upstream_result":f.loc[both,drug].fillna("Missing"),
                                      "unknown":f.loc[both,"R_"+self.target].eq("1")})
                cascades.append(rate_table(panel, ["hospital","upstream_result"]).assign(upstream=drug,target=self.target))
        for a,b in combinations(self.drugs,2):
            both = f["eligible_"+a].eq("1") & f["eligible_"+b].eq("1")
            simultaneous = f.loc[both,"R_"+a].eq("1") & f.loc[both,"R_"+b].eq("1")
            pairs.append(rate_table(pd.DataFrame({"hospital":hospital[both],"unknown":simultaneous}),
                                    ["hospital"]).assign(first=a,second=b))
        # The bit string follows the selected drug order, so different missing subsets remain distinguishable.
        pattern = pd.Series("", index=f.index[joint], dtype=str)
        for drug in self.drugs:
            pattern += f.loc[joint,"R_"+drug]
        patterns = pd.DataFrame({"hospital":hospital[joint],"pattern":pattern}).groupby(
            ["hospital","pattern"]).size().rename("episodes").reset_index()
        patterns["missing_drugs"] = patterns.pattern.map(lambda p: ", ".join(d for d,b in zip(self.drugs,p) if b=="1") or "None")
        patterns["denominator"] = patterns.hospital.map(scope.set_index("hospital").jointly_eligible)
        patterns["fraction"] = patterns.episodes / patterns.denominator
        tables = {"cohort":scope,"antibiotics":pd.concat(coverage),"covariates":pd.concat(cov),
                  "annual":pd.concat(annual),"strata":pd.concat(strata),"patterns":patterns,
                  "diagnoses":self._diagnoses()}
        if pairs:
            tables["pairs"] = pd.concat(pairs).rename(columns={"observed":"at_least_one_observed"})
            tables["cascade"] = pd.concat(cascades)
        return tables
