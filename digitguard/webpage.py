"""HTML, CSS and JavaScript of the local review interface."""

PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DigitGuard review</title>
<style>
  :root { --ink: #1f2937; --line: #d1d5db; --teal: #0f766e; --red: #b91c1c; }
  body { font: 15px/1.5 system-ui, sans-serif; color: var(--ink); margin: 0; }
  header { padding: 1rem 1.5rem; border-bottom: 1px solid var(--line); }
  h1 { font-size: 1.3rem; margin: 0; }
  main { padding: 1rem 1.5rem; }
  button { font: inherit; padding: .3rem .7rem; border: 1px solid var(--line);
           border-radius: 5px; background: #fff; cursor: pointer; }
  button.main { background: var(--teal); border-color: var(--teal); color: #fff; }
  button:disabled { opacity: .5; cursor: default; }
  #stats { display: flex; flex-wrap: wrap; gap: 1.5rem; margin: 1rem 0; }
  #stats b { display: block; font-size: 1.4rem; }
  #grid { display: grid; gap: .8rem;
          grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); }
  .card { border: 2px solid var(--line); border-radius: 7px; padding: .6rem;
          text-align: center; font-size: 13px; }
  .card.relabel { border-color: var(--teal); }
  .card.drop { border-color: var(--red); }
  .card img { width: 96px; height: 96px; image-rendering: pixelated; }
  .card button { font-size: 12px; padding: .15rem .4rem; }
  .card select { font-size: 12px; }
</style>
</head>
<body>
<header><h1>DigitGuard review</h1></header>
<main>
  <button class="main" id="run">Run audit</button>
  <button id="export" disabled>Export repaired dataset</button>
  <span id="status" role="status"></span>
  <div id="stats"></div>
  <p id="pager" hidden>
    <button id="prev">Previous</button> <span id="where"></span>
    <button id="next">Next</button>
  </p>
  <div id="grid"></div>
</main>
<script>
const token = new URLSearchParams(location.search).get("token");
const $ = id => document.getElementById(id);
let page = 0, pages = 0;

async function call(path, body) {
  const options = { headers: { "X-Token": token } };
  if (body) { options.method = "POST"; options.body = JSON.stringify(body); }
  const answer = await fetch(path, options);
  const data = await answer.json();
  if (!answer.ok) throw new Error(data.error);
  return data;
}

function showStats(s) {
  const items = { "Samples": s.samples, "Flagged": s.flagged,
    "To relabel": s.relabel, "To drop": s.drop,
    "Reviewed": s.reviewed + " / " + s.to_review };
  $("stats").replaceChildren(...Object.entries(items).map(([name, value]) => {
    const box = document.createElement("div");
    const strong = document.createElement("b");
    strong.textContent = value;
    box.append(strong, name);
    return box;
  }));
}

function card(item) {
  const box = document.createElement("div");
  const image = new Image();
  image.src = item.image;
  image.alt = "training sample " + item.index;
  const text = document.createElement("div");
  const pick = document.createElement("select");
  pick.setAttribute("aria-label", "new label for sample " + item.index);
  for (let d = 0; d < 10; d++) pick.add(new Option(d, d, false, d === item.suggested));
  const paint = () => {
    box.className = "card " + item.action;
    text.textContent = "#" + item.index + " · label " + item.given + " · " +
      (item.action === "relabel" ? "→ " + pick.value : item.action);
  };
  const decide = async action => {
    try {
      showStats(await call("/api/decide",
        { index: item.index, action, label: Number(pick.value) }));
      item.action = action;
      paint();
    } catch (error) { $("status").textContent = error.message; }
  };
  const buttons = document.createElement("div");
  for (const action of ["keep", "relabel", "drop"]) {
    const button = document.createElement("button");
    button.textContent = action;
    button.onclick = () => decide(action);
    buttons.append(button, " ");
  }
  paint();
  box.append(image, text, pick, buttons);
  return box;
}

async function show(number) {
  const data = await call("/api/samples?page=" + number);
  page = data.page; pages = data.pages;
  $("pager").hidden = pages < 2;
  $("where").textContent = "page " + (page + 1) + " of " + pages;
  $("prev").disabled = page === 0;
  $("next").disabled = page + 1 >= pages;
  $("grid").replaceChildren(...data.items.map(card));
}

$("prev").onclick = () => show(page - 1);
$("next").onclick = () => show(page + 1);
$("run").onclick = async () => {
  $("run").disabled = true;
  $("status").textContent = "Auditing…";
  try {
    showStats(await call("/api/audit", {}));
    await show(0);
    $("status").textContent = "";
    $("export").disabled = false;
  } catch (error) { $("status").textContent = error.message; }
  $("run").disabled = false;
};
$("export").onclick = () => {
  location.href = "/api/export?token=" + encodeURIComponent(token);
};
</script>
</body>
</html>
"""
