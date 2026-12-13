const $ = id => document.getElementById(id);
const lessons = [
  {
    title: $("question").textContent, text: $("explanation").textContent,
    try: "Include 5 in the training set. Why does the same value now look less unusual?",
    imports: "preprocessing::StandardScaler",
    rust: `let scaler = StandardScaler::fit(&array![[1.], [3.]])?;
let test = scaler.transform(&array![[5.]])?;
println!("{test:?}"); // [[3.0]]`,
    python: `from sklearn_rust import StandardScaler

scaler = StandardScaler().fit([[1], [3]])
print(scaler.transform([[5]]))  # [[3.]]`
  },
  {
    title: "How far can a line take you?",
    text: "Training pairs follow y = 2x + 1. Least squares finds the line with the smallest sum of squared residuals. Set aside x = 4 to check an extrapolation against the known answer, 9.",
    try: "Change the last target to 20. Compare the prediction with the original and inspect why squared error amplifies outliers.",
    imports: "linear_model::LinearRegression",
    rust: `let x = array![[0.], [1.], [2.], [3.]];
let y = array![1., 3., 5., 7.];
let fit = LinearRegression.fit(&x, &y)?;
println!("{:?}", fit.predict(&array![[4.]])?);`,
    python: `from sklearn_rust import LinearRegression

x = [[0], [1], [2], [3]]
fit = LinearRegression().fit(x, [1, 3, 5, 7])
print(fit.predict([[4]]))  # [9.]`
  },
  {
    title: "Which class fits this measurement?",
    text: "Gaussian naive Bayes models each feature separately within each class. The first group sits near 1.5 and the second near 4.5. Inspect probabilities for a measurement near the boundary.",
    try: "Move 2.9 to 3.0. With equal class counts and spreads, the two posterior probabilities should tie.",
    imports: "naive_bayes::GaussianNB",
    rust: `let x = array![[1.], [2.], [4.], [5.]];
let fit = GaussianNB::fit(&x, &array![0, 0, 1, 1])?;
let p = fit.predict_proba(&array![[2.9]])?;
println!("{p:?}");`,
    python: `from sklearn_rust import GaussianNB

x = [[1], [2], [4], [5]]
fit = GaussianNB().fit(x, [0, 0, 1, 1])
print(fit.predict_proba([[2.9]]))`
  },
  {
    title: "What counts as a cluster?",
    text: "K-means assigns each row to its nearest center and updates each center to the group mean. Here the two centers should land at 1 and 9. The numeric IDs can swap between runs or libraries.",
    try: "Set k to 3. Inertia falls, but does another group make the result more useful? Check stability across seeds.",
    imports: "cluster::KMeans",
    rust: `let x = array![[0.], [2.], [8.], [10.]];
let fit = KMeans::new(2).fit(&x)?;
println!("{:?}", fit.centers);
println!("Inertia: {}", fit.inertia);`,
    python: `from sklearn_rust import KMeans

x = [[0], [2], [8], [10]]
fit = KMeans(2, random_state=0).fit(x)
print(fit.cluster_centers_)
print("Inertia:", fit.inertia_)`
  },
  {
    title: "Where is the data sparse?",
    text: "Kernel density estimation places a smooth bump over each observation. Score a point near a group and one between groups. A smaller log density indicates a less typical location under this model.",
    try: "Raise the bandwidth from 0.5 to 4. Compare the gap between scores. What detail did smoothing remove?",
    imports: "neighbors::KernelDensity",
    rust: `let x = array![[0.], [1.], [7.], [8.]];
let fit = KernelDensity::fit(&x, 0.5)?;
let log_p = fit.score_samples(&array![[0.5], [4.]])?;
println!("{log_p:?}");`,
    python: `from sklearn_rust import KernelDensity

x = [[0], [1], [7], [8]]
fit = KernelDensity(bandwidth=0.5).fit(x)
print(fit.score_samples([[0.5], [4]]))`
  },
  {
    title: "What if the rows do not fit in RAM?",
    text: "Ridge needs the means and centered cross-products. Merge these across batches instead of retaining every row. The state grows with the square of the feature count. This works best for tall, narrow tables.",
    try: "Compare with a single batch. Then run the million-row example in the repository and vary the batch size.",
    imports: "linear_model::RidgeStats",
    rust: `let mut stats = RidgeStats::from_batch(
    &array![[0.], [1.]], &array![1., 3.],
)?;
stats.partial_fit(&array![[2.], [3.]], &array![5., 7.])?;
let fit = stats.solve(1.0)?;
println!("{:?}", fit.predict(&array![[4.]])?); // 8.17`,
    python: `from sklearn_rust import Ridge

fit = Ridge(alpha=1.0)
fit.partial_fit([[0], [1]], [1, 3])
fit.partial_fit([[2], [3]], [5, 7])
print(fit.predict([[4]]))  # [8.16666667]`
  },
  {
    title: "Can one close point beat two votes?",
    text: "The nearest three points to 1 are 0, 5 and 6. Two vote for class 1. Inverse-distance weighting gives class 0 a weight of 1, more than the other two combined (¼ + ⅕). For regression the same weights average the target values.",
    try: "Switch to uniform weighting. Then query 5 exactly with distance weighting: only exact matches get a vote. For multiple inputs, scale the training features before measuring distances.",
    imports: "neighbors::{KNeighborsClassifier, Weights}",
    rust: `let x = array![[0.], [5.], [6.]];
let fit = KNeighborsClassifier::new()
    .with_n_neighbors(3)
    .with_weights(Weights::Distance)
    .fit(&x, &array![0, 1, 1])?;
println!("{:?}", fit.predict(&array![[1.]])?); // [0]`,
    python: `from sklearn_rust import KNeighborsClassifier

x = [[0], [5], [6]]
fit = KNeighborsClassifier(3, weights="distance")
fit.fit(x, [0, 1, 1])
print(fit.predict([[1]]))  # [0]`
  }
];

let current = 0, language = "rust";
const steps = [...document.querySelectorAll(".lessons button")];
function showLesson() {
  const lesson = lessons[current];
  const sample = language === "python" ? lesson.python :
    `use sklearn_rust::{array, ${lesson.imports}};\n\nfn main() -> sklearn_rust::Result<()> {\n    ${lesson.rust.replaceAll("\n", "\n    ")}\n    Ok(())\n}`;
  $("question").textContent = lesson.title;
  $("explanation").textContent = lesson.text;
  $("challenge").textContent = lesson.try;
  $("next").textContent = current === lessons.length - 1 ? "Open ridge lab ↓" : "Next lesson →";
  steps.forEach((button,i) => button.setAttribute("aria-pressed", i === current));
  for (const lang of ["rust","python"]) $(lang).setAttribute("aria-pressed", lang === language);
  const code = $("sample");
  code.textContent = sample;
  const tokens = /(?:\/\/|#).*$|\b(?:use|fn|let|mut|import|from|print|println)\b|\b[A-Z]\w*/gm;
  code.innerHTML = code.innerHTML.replace(tokens, token => {
    const cls = /^[A-Z]/.test(token) ? "type" : /^[a-z]/.test(token) ? "kw" : "comment";
    return `<span class="${cls}">${token}</span>`;
  });
  $("copy").textContent = "Copy code";
}
steps.forEach((button,i) => button.onclick = () => { current = i; showLesson(); });
for (const lang of ["rust","python"]) $(lang).onclick = () => { language = lang; showLesson(); };
$("next").onclick = () => {
  if (current === lessons.length - 1) { location.hash = "lab"; return; }
  current++;
  showLesson();
  $("lesson").scrollIntoView({block:"start"});
};
$("copy").onclick = async () => {
  try {
    await navigator.clipboard.writeText($("sample").textContent);
    $("copy").textContent = "Copied ✓";
  } catch {
    const range = document.createRange();
    range.selectNodeContents($("sample"));
    getSelection().removeAllRanges();
    getSelection().addRange(range);
    $("copy").textContent = "Selected";
  }
};
showLesson();

const y = [1,4,3,7,6,10];
const meanX = (y.length - 1)/2;
const meanY = y.reduce((a,b) => a+b) / y.length;
const xy = y.reduce((s,v,i) => s + (i-meanX)*(v-meanY),0);
const xx = y.reduce((s,_,i) => s + (i-meanX)**2,0);
const ordinate = value => 220 - 17*value;
y.forEach((v,i) => {
  const point = document.createElementNS("http://www.w3.org/2000/svg","circle");
  point.setAttribute("cx",35 + i*60);
  point.setAttribute("cy",ordinate(v));
  point.setAttribute("r",6);
  $("points").append(point);
});
function draw() {
  const alpha = Number($("alpha").value);
  const slope = xy / (xx + alpha);
  const intercept = meanY - slope*meanX;
  $("penalty").value = alpha;
  $("fit").setAttribute("y1",ordinate(intercept));
  $("fit").setAttribute("y2",ordinate(intercept + 6*slope));
  $("equation").value = `ŷ = ${slope.toFixed(3)}x + ${intercept.toFixed(3)}`;
}
$("alpha").oninput = draw;
draw();

const names = {core:"Rust core", composed:"Composed", ferrolearn:"FerroLearn"};
let inventory = [], page = 0;
const pageSize = 8;
const inGroup = (row, source) => !source || (source === "python" ? row.python : row.source === source);
function display() {
  const query = $("search").value.trim().toLowerCase();
  const source = $("source").value;
  const matches = inventory.filter(r =>
    `${r.module}::${r.name}`.toLowerCase().includes(query) &&
    inGroup(r, source)
  );
  const first = page*pageSize;
  $("matches").textContent = matches.length ?
    `${first+1}–${Math.min(first+pageSize,matches.length)} of ${matches.length} estimators` :
    "No matches. Try a different name or filter.";
  $("results").replaceChildren();
  matches.slice(first,first+pageSize).forEach(r => {
    const link = document.createElement("a");
    const kind = r.name === "GenericUnivariateSelect" ? "enum" : "struct";
    link.href = `api/sklearn_rust/${r.module}/${kind}.${r.name}.html`;
    for (const [tag,label] of [["strong",r.name],["span",r.module],["small",`${names[r.source]} ↗`]]) {
      const part = document.createElement(tag);
      part.textContent = label;
      link.append(part);
    }
    $("results").append(link);
  });
  $("prevPage").disabled = page === 0;
  $("nextPage").disabled = first+pageSize >= matches.length;
}
$("prevPage").onclick = () => { page--; display(); };
$("nextPage").onclick = () => { page++; display(); };
$("search").oninput = $("source").onchange = () => { page = 0; display(); };
$("showPython").onclick = () => {
  $("search").value = "";
  $("source").value = "python";
  $("source").onchange();
};
display();
fetch("estimators.json").then(response => response.json()).then(rows => {
  inventory = rows;
  for (const option of $("source").options) {
    const count = rows.filter(r => inGroup(r, option.value)).length;
    option.textContent += ` · ${count}`;
    if (option.value === "python") $("boundCount").textContent = String(count).padStart(2, "0");
  }
  display();
}).catch(() => { $("matches").textContent = "Unable to load the index. Use the Rust API link above."; });
