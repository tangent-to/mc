// Type-checked by tests/docs.test.js against types/, through the package's
// own name, as a TypeScript user would import it.
import {
  HamiltonianMC, MetropolisHastings, Model, NUTS, Normal, diagnostics, distributions, ess,
  gelmanRubin, getRng, help, plot, rhat, samplers, sampleChains, setRandomSeed, summarize, summary,
  traceToCSV, traceToJSON, version,
} from '@tangent.to/mc';
import {
  exportTraceForBrowser, importTraceFromJSON, loadModelState, loadTrace, saveModelConfig,
  saveModelState, saveTrace, saveTraceCSV,
} from '@tangent.to/mc/persistence';

const model = new Model('normal');
const prior = model.addVariable('mu', new Normal(0, 2));
model.observe('y', (v: any) => new Normal(v.mu, 1), [1.2, 0.8]);
const lp: number = model.logProb({ mu: 0 });
const joint: { logProb: number; gradients: Object } = model.logProbAndGradient({ mu: 0 });
const gradients: Object = model.gradientsOnly({ mu: 0 });

const nuts = new NUTS({ stepSize: 0.01, maxTreeDepth: 10 });
const fit = await nuts.sample(model, { mu: 0 }, { chains: 2, nSamples: 100, nWarmup: 50 }) as {
  trace: Object; byChain: Object; parallel: boolean;
};
const pooled: Object = fit.trace;
const fitByChain: Object = fit.byChain;
const fitParallel: boolean = fit.parallel;

const hmc = new HamiltonianMC({ stepSize: 0.1, nSteps: 5 });
const hmcTrace: Object = hmc.sample(model, { mu: 0 }, { nSamples: 10, burnIn: 5 });
const mh = new MetropolisHastings({ proposalStd: 0.5 });
const mhTrace: Object = mh.sample(model, { mu: 0 }, 10, 5);

setRandomSeed(42);
const rng: Object = getRng();
const normal = new Normal({ mean: 0, sd: 1 });
const params: Object = normal.getParams();
const density: number | number[] = normal.logProb(0.5);
const draws: number | number[] = normal.sample(3);

const rows = summary([[1, 2, 3], [2, 3, 4]]);
const row: Object = rows[0];
const r: number = rhat([[1, 2, 3, 4], [2, 3, 4, 5]]);
const e: number = ess([[1, 2, 3, 4], [2, 3, 4, 5]], { kind: 'tail' });
const g: number = gelmanRubin([[1, 2, 3], [2, 3, 4]]);
const stats = summarize([1, 2, 3]);
const mean: number = stats.mean;
const json: string = traceToJSON({ mu: [1, 2, 3] });
const csv: string = traceToCSV([1, 2, 3]);

const chains = await sampleChains((data: Object, mc: Object) => new Model('x'), {
  data: {}, chains: 2, inits: { mu: 0 }, nSamples: 10, nWarmup: 5, parallel: false,
});
const byChain: Object = chains.byChain;
const parallel: boolean = chains.parallel;

saveTrace(pooled, 'trace.json');
const loaded: Object = loadTrace('trace.json');
saveModelConfig(model, 'model.json');
saveModelState(model, pooled, 'state.json');
const state: Object = loadModelState('state.json');
saveTraceCSV(pooled, 'trace.csv');
const exported: string = exportTraceForBrowser(pooled);
const imported: Object = importTraceFromJSON(exported);

const namespaces: Object[] = [distributions, samplers, diagnostics, plot];
const text: Promise<string> = help('Model');
const s: string = version;
// @ts-expect-error: sample needs the initial values
nuts.sample(model);
export {
  prior, lp, joint, gradients, pooled, fitByChain, fitParallel, hmcTrace, mhTrace, rng, params,
  density, draws, row, r, e, g, mean, json, csv, byChain, parallel, loaded, state, imported,
  namespaces, text, s,
};
