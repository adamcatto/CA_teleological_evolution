// The pages in method/. Each marks what it shows with data attributes; the drawing itself is in grid.js.
for (const name of ['circuits', 'pixels', 'reinforce_rules']) if (DATA[name]) DATA[name + 'Film'] = DATA[name].film;
document.querySelectorAll('.watch').forEach(root => {
  if ('painter' in root.dataset) painterButtons(root);
  player(root, 'net' in root.dataset);
});
document.querySelectorAll('[data-gallery]').forEach(gallery);
document.querySelectorAll('[data-way]').forEach(painterWay);

// curves of the three oldest methods: the best grid so far (evolution), or the average reward (REINFORCE)
const fitness = name => {
  const d = DATA[name], best = d.best;
  return {points: [...best, {...best.at(-1), e: d.evals}].map(p => ({...p, fit: p.f})), series: [{key: 'fit'}], step: true,
    x: Array.from({length: Math.floor(d.evals / 50000) + 1}, (_, i) => 50000 * i), y: [0, .5, 1, 1.5, 2], xlabel: 'Grids evaluated', label: 'Best fitness',
    text: p => [`After ${count(p.e)} evaluations`, `Best grid: ${p.c} of 4 cases right`, `Fitness: ${p.f.toFixed(2)}`]};
};
const reward = name => {
  const {curve: points, stages} = DATA[name], step = points.at(-1).e > 10000 ? 4000 : 1000;
  const low = Math.min(...points.map(p => p.r)), size = low < -100 ? 50 : 10, y = [];
  for (let v = Math.floor(low / size) * size; v <= 0; v += size) y.push(v);
  return {points, series: [{key: 'r'}], x: Array.from({length: Math.floor(points.at(-1).e / step) + 1}, (_, i) => step * i), y,
    marks: stages.slice(0, -1), xlabel: 'Episodes', label: 'Average score',
    text: p => [`After ${count(p.e)} episodes`, `Stage ${stages.findIndex(e => p.e <= e) + 1} of 7`, `Average score: ${p.r.toFixed(1)}`]};
};
const CURVES = {circuits: r => curve(r, fitness('circuits')), pixels: r => curve(r, fitness('pixels')), blank: learningCurve,
  reinforce: r => curve(r, reward('reinforce')), reinforce_rules: r => curve(r, reward('reinforce_rules'))};
document.querySelectorAll('[data-curve]').forEach(r => CURVES[r.dataset.curve](r));

const paintedByReinforce = r => {
  DATA.reinforce.first.forEach(d => stage(r, `Episode ${d.e}`, 'before learning', d.g));
  DATA.reinforce.ends.forEach((d, i) => stage(r, `Stage ${i + 1}`, `episode ${thousands(d.e)}`, d.g));
};
const STAGES = {blank: learningStages, strict: r => perceptronStages(r, 'strict'), relaxed: r => perceptronStages(r, 'relaxed'), painter: painterStages,
  reinforce: paintedByReinforce};
document.querySelectorAll('[data-stages]').forEach(r => STAGES[r.dataset.stages](r));
