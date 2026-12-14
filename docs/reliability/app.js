const $ = id => document.getElementById(id);
const sitePath = path => {
  if (path.startsWith("docs/reliability/")) {
    return path.slice("docs/reliability/".length).split("/").map(encodeURIComponent).join("/");
  }
  if (path.startsWith("docs/")) {
    return `../${path.slice("docs/".length).split("/").map(encodeURIComponent).join("/")}`;
  }
  return `https://github.com/dmoliveira/scikit-learn-in-rust/blob/main/${path.split("/").map(encodeURIComponent).join("/")}`;
};
const link = (path, label) => {
  const a = document.createElement("a");
  a.href = sitePath(path);
  if (a.host !== location.host) {
    a.rel = "noreferrer";
  }
  a.textContent = label;
  return a;
};
const text = (tag, value, className) => {
  const node = document.createElement(tag);
  node.textContent = value;
  if (className) node.className = className;
  return node;
};
const number = value => Number(value).toPrecision(6).replace(/\.?0+e/, "e");

function qualityTable(item) {
  const table = document.createElement("table");
  table.className = "quality";
  const caption = document.createElement("caption");
  caption.textContent = "Held-out primary quality and output comparison from the raw report";
  table.append(caption);
  const head = document.createElement("thead");
  const header = document.createElement("tr");
  for (const label of ["Metric / workload", "Rust", "Upstream scikit-learn", "Dummy", "Output gap"]) {
    const th = text("th", label);
    th.scope = "col";
    header.append(th);
  }
  head.append(header);
  table.append(head);
  const body = document.createElement("tbody");
  const row = document.createElement("tr");
  const workload = text(
    "th",
    `${item.primary_metric} · ${item.train.toLocaleString()} train / ${item.test.toLocaleString()} test`,
  );
  workload.scope = "row";
  row.append(
    workload,
    text("td", number(item.rust_score)),
    text("td", number(item.upstream_score)),
    text("td", item.dummy_score == null ? "Not reported" : number(item.dummy_score)),
    text("td", `${item.output_gap_name}: ${number(item.output_gap)}`),
  );
  body.append(row);
  table.append(body);
  return table;
}

function render(row) {
  const card = text("article", "", "card");
  const head = text("div", "", "card-head");
  const identity = document.createElement("div");
  identity.append(text("h3", row.name), text("div", row.module, "path"));
  head.append(identity, text("span", row.status, `badge ${row.status}`));
  card.append(head);
  const refs = text("div", "", "refs");
  row.source.forEach(path => refs.append(link(path, "Source")));
  row.tests.forEach(path => refs.append(link(path, "Test file")));
  row.theorems.forEach(item => refs.append(link(item.path, `Lean · ${item.name}`)));
  row.checks.forEach(item => refs.append(link(item.report, `Check report · ${item.status}`)));
  row.benchmarks.forEach(item => refs.append(link(item.report, `Measured · ${item.case}`)));
  if (!refs.childElementCount) refs.append(text("span", "No imported references"));
  card.append(refs);

  for (const item of row.benchmarks) {
    const details = document.createElement("details");
    details.append(text("summary", `${item.dataset} · measured ${item.date}`));
    const tableRegion = text("div", "", "table-wrap");
    tableRegion.append(qualityTable(item));
    details.append(tableRegion);
    const data = [
      ["Model / report", `${item.model} · ${item.report}`],
      ["Workload", `${item.train.toLocaleString()} train × ${item.test.toLocaleString()} test · ${item.features} features`],
      ["Sampling", `${item.repeats} repeats · seed ${item.seed} · ${item.threads} thread(s)`],
      ["Job options", [
        item.train_prefix == null ? null : `train_prefix=${item.train_prefix}`,
        item.batch_rows == null ? null : `batch_rows=${item.batch_rows}`,
        item.average == null ? null : `average=${item.average}`,
      ].filter(Boolean).join(", ") || "No extra job options recorded"],
      ["Options", item.options],
      ["Implementing runtime", item.system],
      ["Reference runtime", item.reference],
      ["Reproduce", item.command],
    ];
    for (const [label, value] of data) {
      const line = text("p", "", "detail");
      line.append(text("strong", `${label}: `), text(label === "Reproduce" ? "code" : "span", value,
        label === "Reproduce" ? "command" : ""));
      details.append(line);
    }
    const raw = link(item.report, "Raw report JSON");
    raw.className = "detail";
    details.append(raw);
    card.append(details);
  }

  for (const item of row.checks) {
    const details = document.createElement("details");
    details.append(text("summary", `Check ${item.status} · ${item.date}`));
    for (const [label, value] of [
      ["Version", item.version], ["Samples", String(item.samples)],
      ["Options", item.options], ["Command", item.command],
    ]) details.append(text("p", `${label}: ${value}`, "detail"));
    details.append(link(item.report, "Raw check report"));
    card.append(details);
  }
  return card;
}

fetch("evidence.json").then(response => {
  if (!response.ok) throw new Error(`Could not load evidence (${response.status})`);
  return response.json();
}).then(data => {
  for (const key of ["inventory_count", "imported_count", "unknown_count",
    "untested_count", "passed_count", "failed_count"]) {
    const id = key.replace("_count", "");
    $(id).textContent = data[key].toLocaleString();
  }
  const modules = [...new Set(data.estimators.map(row => row.module))].sort();
  for (const module of modules) {
    const option = document.createElement("option");
    option.value = module;
    option.textContent = module;
    $("module").append(option);
  }
  const update = () => {
    const query = $("search").value.trim().toLowerCase();
    const status = $("status").value;
    const module = $("module").value;
    const rows = data.estimators.filter(row =>
      (!query || `${row.module}.${row.name}`.toLowerCase().includes(query))
      && (!status || row.status === status)
      && (!module || row.module === module));
    $("cards").replaceChildren(...rows.map(render));
    $("matches").textContent = `${rows.length} of ${data.inventory_count} paths`;
  };
  ["search", "status", "module"].forEach(id => $(id).addEventListener("input", update));
  update();
}).catch(error => {
  $("matches").textContent = error.message;
});
