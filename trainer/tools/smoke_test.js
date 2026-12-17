#!/usr/bin/env node
/* Drive a built trainer in a headless DOM and check that it really works.

   Usage: node smoke_test.js <course_dir>
   Needs jsdom:  npm install --prefix <some scratch dir> jsdom
                 NODE_PATH=<that dir>/node_modules node smoke_test.js <course_dir>

   Checks: every topic drill shows each question with its options and scores a correct answer
   as correct (single and multi-answer); a wrong multi-answer is marked wrong; the mock exam
   (if the course has one) scores 100% when all answers are right and 0% when all are wrong,
   and never includes optional topics; every lesson opens; no script errors. Exit code 1 on failure. */
const fs = require("fs"), path = require("path");
let JSDOM;
try { ({ JSDOM } = require("jsdom")); }
catch (e) { console.error("jsdom is not installed. Run: npm install --prefix <dir> jsdom, then set NODE_PATH=<dir>/node_modules"); process.exit(2); }

const dir = path.resolve(process.argv[2] || ".");
const C = JSON.parse(fs.readFileSync(path.join(dir, "course.json"), "utf8"));
const R = C.questions, L = fs.existsSync(path.join(dir, "lessons/index.json")) ? JSON.parse(fs.readFileSync(path.join(dir, "lessons/index.json"), "utf8")) : [];
let marked = null; try { marked = fs.readFileSync(require.resolve("marked/marked.min.js"), "utf8"); } catch (e) {}
const html = fs.readFileSync(path.join(dir, "index.html"), "utf8")
  .replace(/<link[^>]*fonts[^>]*>/g, "").replace(/<script src=[^>]*><\/script>/, "");
const sleep = ms => new Promise(r => setTimeout(r, ms));
const fails = [];
const fail = m => { fails.push(m); console.log("  FAIL", m); };

function mk(hash) {
  const errs = [];
  const dom = new JSDOM(html, {
    runScripts: "dangerously", pretendToBeVisual: true, url: "http://localhost/index.html#" + hash,
    beforeParse(w) {
      w.scrollTo = () => {};
      w.fetch = async u => {
        const p = path.join(dir, decodeURIComponent(new URL(u, "http://localhost/").pathname));
        if (!p.startsWith(dir) || !fs.existsSync(p)) return { ok: false, status: 404 };
        const t = fs.readFileSync(p, "utf8");
        return { ok: true, status: 200, text: async () => t, json: async () => JSON.parse(t) };
      };
      if (marked) w.eval(marked);
      w.addEventListener("error", e => errs.push(e.message));
    }
  });
  return { dom, errs };
}
const norm = s => s.replace(/```/g, "").replace(/\s+/g, "");
const find = d => {
  const t = [...d.querySelectorAll("#card .qtext,#card .qcode")].map(x => x.textContent);
  return t.length ? R.find(r => norm(r[1]).startsWith(norm(t[0]))) : null;
};

(async () => {
  const { dom, errs } = mk("practice"); const w = dom.window, d = w.document, $ = s => d.querySelector(s);
  await sleep(300);
  const key = k => d.dispatchEvent(new w.KeyboardEvent("keydown", { key: k, bubbles: true }));
  const opts = () => [...d.querySelectorAll("#card .opt")];
  const correctOf = (r, os) => os.filter(o => r[2].slice(0, r[4] || 1).includes(o.querySelector("span").textContent));

  // 1. Drill every topic, answering correctly (and one multi-answer question wrongly)
  let seen = new Set(), ok = 0, multiWrongTested = false;
  for (const tp of Object.keys(C.topics)) for (let round = 0; round < 3; round++) {
    w.eval(`start(${JSON.stringify(tp)})`);
    for (let i = 0; i < 30 && !$("#bAgain"); i++) {
      const r = find(d);
      if (!r) { fail(`topic ${tp}: shown question not found in course.json`); break; }
      seen.add(r[1]);
      if (r[0] !== tp) fail(`topic ${tp} drill showed a '${r[0]}' question`);
      const k = r[4] || 1, os = opts(), corr = correctOf(r, os);
      if (os.length !== r[2].length) fail(`option count differs: ${r[1].slice(0, 60)}`);
      if (corr.length !== k) { fail(`correct options not found on screen: ${r[1].slice(0, 60)}`); break; }
      if (r[1].includes("```") && !$(".qcode")) fail(`code block not rendered: ${r[1].slice(0, 60)}`);
      if (k > 1 && !multiWrongTested) {
        multiWrongTested = true;
        const wr = os.find(o => !corr.includes(o));
        for (const o of corr.slice(0, k - 1)) d.querySelector(`#card .opt[data-k="${o.dataset.k}"]`).click();
        d.querySelector(`#card .opt[data-k="${wr.dataset.k}"]`).click();
        $("#bCheck").click();
        if ($(".fb b").textContent.startsWith("Correct")) fail("a wrong multi-answer was scored as correct");
        $("#bNext").click(); continue;
      }
      if (k > 1) { for (const o of corr) d.querySelector(`#card .opt[data-k="${o.dataset.k}"]`).click(); $("#bCheck").click(); }
      else key(String(+corr[0].dataset.k + 1));
      if ($(".fb b").textContent.startsWith("Correct")) ok++; else fail(`correct answer scored wrong: ${r[1].slice(0, 60)}`);
      $("#bNext").click();
    }
  }
  console.log(`drills: ${Object.keys(C.topics).length} topics, ${seen.size} distinct questions shown, ${ok} correct answers scored correct`);

  // 2. Mock exam
  const hasTab = !!d.querySelector('.tabs a[data-v="exam"]');
  if (C.exam) {
    if (!hasTab) fail("course has an exam but the Mock exam tab is missing");
    const optional = new Set(Object.keys(C.topics).filter(t => C.topics[t].optional));
    for (const mode of ["right", "right", "wrong"]) {
      w.location.hash = "practice"; await sleep(30); w.location.hash = "exam"; await sleep(60);
      if (!$("#bGo")) { fail("exam intro did not render"); break; }
      $("#bGo").click();
      let n = 0, opt = 0;
      while (!$(".big") && n < C.exam.questions + 5) {
        const r = find(d); if (!r) { fail("exam question not found"); break; }
        if (optional.has(r[0])) opt++;
        const k = r[4] || 1, os = opts(), corr = correctOf(r, os), wrong = os.filter(o => !corr.includes(o));
        const pick = mode === "right" ? corr : wrong.slice(0, k);
        if (k > 1) { for (const o of pick) d.querySelector(`#card .opt[data-k="${o.dataset.k}"]`).click(); $("#bCheck").click(); }
        else pick[0].click();
        n++;
      }
      const score = $(".big") && $(".big").textContent;
      console.log(`exam (${mode} answers): ${n} questions, score ${score}, optional-topic questions ${opt}`);
      if (mode === "right" && score !== "100%") fail("all-correct exam did not score 100%");
      if (mode === "wrong" && score !== "0%") fail("all-wrong exam did not score 0%");
      if (opt) fail("exam included optional topics");
    }
  } else if (hasTab) fail("course has no exam but the Mock exam tab is shown");

  // 3. Lessons
  w.location.hash = "learn"; await sleep(150);
  const rows = d.querySelectorAll(".lrow").length;
  if (rows !== L.length) fail(`Learn list shows ${rows} lessons, index.json has ${L.length}`);
  for (const l of L) {
    w.location.hash = "learn-" + l.id; await sleep(40);
    const body = $("#lessonBody").textContent;
    if (/couldn't load|not found/i.test(body) || body.length < 200) fail(`lesson ${l.id} did not render`);
  }
  console.log(`lessons: ${L.length} opened${marked ? "" : " (marked not installed: rendered as plain text)"}`);

  if (errs.length) fail("script errors: " + errs.join(" | "));
  console.log(fails.length ? `${fails.length} problems` : "All checks passed.");
  process.exit(fails.length ? 1 : 0);
})();
