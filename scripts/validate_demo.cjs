// Compare exported weights and the same JS kernels used by the offline demo.
// Only read numeric model data from HTML. Do not execute a supplied HTML file.
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const {createHash} = require("node:crypto");
const {unpackWeights, inferDigit} = require("../qml_mnist/web/inference.js");

const read = name => fs.readFileSync(path.join(process.argv[2], name));
const html = read("demo.html").toString("utf8");
const marker = '<script id="payload" type="application/json">';
const info = JSON.parse(html.split(marker)[1].split("</script>")[0]);
const logits = JSON.parse(read("logits.json"));
const pixels = read("pixels.u8"), labels = read("labels.u8");
const n = info.protocol.test_size;
if (pixels.length !== n * 784 || labels.length !== n) throw Error("Invalid image count");
const report = {node: process.version, seed: info.seed, test_count: n, models: {}};
for (const [name, packed] of Object.entries(info.weights)) {
  const weights = unpackWeights(packed), predictions = Buffer.alloc(n);
  let hits = 0, worst = 0, differences = 0;
  for (let i = 0; i < n; i++) {
    const inputs = Float64Array.from(pixels.subarray(i*784,(i+1)*784),
      x => (x/255 - info.mean) / info.std);
    const result = inferDigit(inputs, weights, name);
    const target = logits[name][i];
    predictions[i] = result.digit;
    hits += Number(result.digit === labels[i]);
    differences += Number(result.digit !== target.indexOf(Math.max(...target)));
    for (let j = 0; j < 10; j++) {
      worst = Math.max(worst, Math.abs(result.logits[j] - target[j]));
    }
  }
  if (!Number.isFinite(worst)) throw Error("Non-finite logit");
  report.models[name] = {
    correct: hits,
    prediction_sha256_uint8: createHash("sha256").update(predictions).digest("hex"),
    disagreements_with_torch: differences,
    max_abs_logit_error: worst
  };
}
process.stdout.write(JSON.stringify(report) + "\n");
