/* Neural inference for a single normalized 28 x 28 image, with no network calls. */
"use strict";

function unpackWeights(packed) {
  const weights = {};
  for (const [name, value] of Object.entries(packed)) {
    const bytes = Uint8Array.from(atob(value), c => c.charCodeAt(0));
    const data = new DataView(bytes.buffer);
    const floats = new Float32Array(bytes.byteLength / 4);
    for (let i = 0; i < floats.length; i++) floats[i] = data.getFloat32(i * 4, true);
    weights[name] = floats;
  }
  return weights;
}

function linear(x, params, layer) {
  const w = params[layer + ".weight"];
  const b = params[layer + ".bias"];
  const output = new Float64Array(w.length / x.length);
  for (let i = 0; i < output.length; i++) {
    let sum = b ? b[i] : 0;
    for (let j = 0; j < x.length; j++) sum += w[i * x.length + j] * x[j];
    output[i] = sum;
  }
  return output;
}

function convReluPool(input, params, layer, side, channels) {
  const w = params[layer + ".weight"], b = params[layer + ".bias"];
  const size = (side - 4) / 2;
  const y = new Float64Array(b.length * size * size);
  for (let o = 0; o < b.length; o++) {
    for (let i = 0; i < side - 4; i++) {
      for (let j = 0; j < side - 4; j++) {
        let sum = b[o];
        for (let c = 0; c < channels; c++) {
          for (let r = 0; r < 5; r++) {
            const inputStart = (c * side + i + r) * side + j;
            const weightStart = ((o * channels + c) * 5 + r) * 5;
            for (let k = 0; k < 5; k++) sum += input[inputStart + k] * w[weightStart + k];
          }
        }
        // A zero-initialized maximum folds ReLU and max pooling into one pass.
        const pos = (o * size + (i >> 1)) * size + (j >> 1);
        y[pos] = Math.max(y[pos], sum);
      }
    }
  }
  return y;
}

function expectations(angles, weights) {
  const re = new Float64Array(16), im = new Float64Array(16);
  for (let j = 0; j < 16; j++) {
    re[j] = 1;
    for (let q = 0; q < 4; q++) {
      const a = angles[q] / 2;
      re[j] *= (j & (8 >> q)) ? Math.sin(a) : Math.cos(a);
    }
  }
  // Apply U3 and controlled U3 directly to pairs of basis amplitudes.
  for (let gate = 0; gate < 24; gate++) {
    const q = gate % 4, controlled = (gate % 8) >= 4;
    const ctrl = controlled ? (8 >> q) : 0;
    const mask = 8 >> (controlled ? (q + 1) % 4 : q);
    const theta = weights[3 * gate], phi = weights[3 * gate + 1], lam = weights[3 * gate + 2];
    const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
    const br = -s * Math.cos(lam), bi = -s * Math.sin(lam);
    const cr = s * Math.cos(phi), ci = s * Math.sin(phi);
    const dr = c * Math.cos(phi + lam), di = c * Math.sin(phi + lam);
    for (let i = 0; i < 16; i++) {
      if ((i & mask) || (ctrl && !(i & ctrl))) continue;
      const j = i | mask, r0 = re[i], i0 = im[i], r1 = re[j], i1 = im[j];
      re[i] = c*r0 + br*r1 - bi*i1;
      im[i] = c*i0 + br*i1 + bi*r1;
      re[j] = cr*r0 - ci*i0 + dr*r1 - di*i1;
      im[j] = cr*i0 + ci*r0 + dr*i1 + di*r1;
    }
  }
  const z = new Float64Array(4);
  for (let i = 0; i < 16; i++) {
    const p = re[i] * re[i] + im[i] * im[i];
    for (let q = 0; q < 4; q++) z[q] += (i & (8 >> q)) ? -p : p;
  }
  return z;
}

function inferDigit(input, params, kind) {
  const features = convReluPool(input, params, "conv1", 28, 1);
  let angles, z, scales;
  if (kind !== "cnn") {
    const means = new Float64Array(6);
    for (let i = 0; i < features.length; i++) means[Math.floor(i / 144)] += features[i] / 144;
    angles = linear(means, params, "encoder").map(x => Math.PI * Math.tanh(x));
    if (kind === "mlp") {
      const a = linear(angles, params, "transform.0").map(Math.tanh);
      z = linear(a, params, "transform.2").map(Math.tanh);
    } else if (kind === "mlp57") {
      const a = linear(angles, params, "transform.first").map(Math.tanh);
      const raw = linear(a, params, "transform.last");
      z = raw.map((v,i) => Math.tanh(v + params["transform.gain"][0] * angles[i]));
    } else {
      z = expectations(angles, params["transform.weights"]);
    }
    scales = linear(z, params, "readout").map(x => 1 + 0.5 * Math.tanh(x));
    for (let i = 0; i < features.length; i++) features[i] *= scales[Math.floor(i / 144)];
  }
  const second = convReluPool(features, params, "conv2", 12, 6);
  const hidden = linear(second, params, "fc1").map(x => Math.max(0, x));
  const logits = linear(hidden, params, "fc2");
  const max = Math.max(...logits);
  const exp = logits.map(x => Math.exp(x - max));
  const total = exp.reduce((a,b) => a + b, 0);
  const probabilities = exp.map(x => x / total);
  return {digit: logits.indexOf(max), probabilities, logits, angles, z, scales};
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {unpackWeights, inferDigit, expectations};
}
